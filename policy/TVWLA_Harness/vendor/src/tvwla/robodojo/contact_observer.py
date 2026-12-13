"""Zero-parameter ContactObserver constructing a canonical 16D contact proxy from RoboDojo allowed signals.

RoboDojo's standard observation interface (e.g. bimanual ARX X5 @ 25 Hz) does not expose tactile arrays
or direct contact force sensors, and official `obs["state"]["{arm}_ee_joint_state"]` mirrors `prev_control`
(normalized [0, 1] gripper command) rather than a finger stall encoder.

ContactObserver therefore derives the EXACT canonical 16D contact descriptor (`CANONICAL_TACTILE_CHANNELS`,
matching `TactileDescriptorExtractor` channel-for-channel in physical units) strictly from official allowed
proprioceptive signals:
  1. Real joint target vs actual state deviation (`||q_target - q||` and wrist joints)
  2. Real world end-effector pose tracking error (`||p_target - p_tcp||`)
  3. Motion impediment / resistance (unrealized commanded TCP displacement)
  4. Gripper command state (and real gripper deviation + closing velocity change when an encoder exists)

Missing control channels (such as independent direct grip force) are explicitly masked out via
`channel_mask` so Residual PPO never receives credit on unactuated channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from tvwla.schemas.robot import ContactMode, TactileDescriptor
from tvwla.tactile.descriptor import build_canonical_tactile_vector


@dataclass(frozen=True)
class ContactObservation:
    """Output of ContactObserver for one arm at one control tick."""

    descriptor: TactileDescriptor  # Canonical 16D proxy c_t + deterministic ContactMode
    channel_mask: np.ndarray  # (8,) float32 residual action mask (e.g. dforce=0 when absent)
    dt_s: float
    grip_deviation: float
    joint_deviation: float
    ee_tracking_err_m: float
    grip_vel_change: float
    motion_impediment: float


class ContactObserver:
    """Zero-training, frequency-agnostic proprioceptive contact proxy for RoboDojo / sensorless arms."""

    # [dp_x, dp_y, dp_z, domega_x, domega_y, domega_z, dgrip, dforce]
    DEFAULT_MASK_NO_FORCE = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    DEFAULT_MASK_FULL = np.ones(8, dtype=np.float32)

    def __init__(
        self,
        gripper_open_m: float = 0.044,
        has_force_control: bool = False,
        gripper_normalized: bool = False,
        gripper_is_command_only: bool = False,
        filter_tau_s: float = 0.04,
        free_force_thresh: float = 0.35,
        stable_force_thresh: float = 1.0,
        slip_hf_thresh: float = 0.45,
    ) -> None:
        self.gripper_open_m = max(float(gripper_open_m), 1e-4)
        self.has_force_control = bool(has_force_control)
        self.gripper_normalized = bool(gripper_normalized)
        self.gripper_is_command_only = bool(gripper_is_command_only)
        self.filter_tau_s = max(float(filter_tau_s), 1e-3)
        self.free_force_thresh = float(free_force_thresh)
        self.stable_force_thresh = float(stable_force_thresh)
        self.slip_hf_thresh = float(slip_hf_thresh)
        self.channel_mask = (self.DEFAULT_MASK_FULL if has_force_control else self.DEFAULT_MASK_NO_FORCE).copy()
        self.reset()

    def reset(self) -> None:
        self._prev_t: Optional[float] = None
        self._prev_p_tcp: Optional[np.ndarray] = None
        self._prev_p_target: Optional[np.ndarray] = None
        self._prev_grip_pos: Optional[float] = None
        self._prev_grip_vel: float = 0.0
        self._prev_fn: float = 0.0
        self._prev_ee_err: float = 0.0
        self._filt_hf: float = 0.0
        self._filt_impediment: float = 0.0

    def _to_norm_grip(self, val: float) -> float:
        if self.gripper_normalized:
            return float(np.clip(val, 0.0, 1.0))
        return float(np.clip(val / self.gripper_open_m, 0.0, 1.0))

    def observe(
        self,
        q: np.ndarray,
        q_target: np.ndarray,
        grip_pos: float,
        grip_target: float,
        p_tcp: np.ndarray,
        p_target: np.ndarray,
        timestamp_s: Optional[float] = None,
        dt_s: Optional[float] = None,
        grip_vel: Optional[float] = None,
    ) -> ContactObservation:
        """Compute canonical 16D contact proxy descriptor from official proprioception at any sampling rate."""
        q = np.asarray(q, dtype=np.float64)
        q_target = np.asarray(q_target, dtype=np.float64)
        p_tcp = np.asarray(p_tcp, dtype=np.float64).reshape(3)
        p_target = np.asarray(p_target, dtype=np.float64).reshape(3)

        # 1. Frequency-invariant timestep dt_s (supports 25 Hz, 50 Hz, 200 Hz, 500 Hz consistently)
        if dt_s is not None:
            dt = float(dt_s)
        elif timestamp_s is not None and self._prev_t is not None:
            dt = float(timestamp_s - self._prev_t)
        else:
            dt = 1.0 / 25.0
        dt = float(np.clip(dt, 1e-3, 0.25))
        if timestamp_s is not None:
            self._prev_t = float(timestamp_s)

        # 2. Gripper opening state (handles both [0,1] RoboDojo prev_control and physical meter encoders)
        grip_norm = self._to_norm_grip(grip_pos)
        grip_tgt_norm = self._to_norm_grip(grip_target)
        closing = grip_tgt_norm < 0.65 and (self.gripper_is_command_only or grip_tgt_norm < grip_norm + 0.08)
        grip_dev = 0.0 if self.gripper_is_command_only else (max(0.0, grip_norm - grip_tgt_norm) if closing else 0.0)

        # 3. Gripper closing velocity & velocity change (dt-normalized; zeroed if command-only)
        if self.gripper_is_command_only:
            g_vel_norm = 0.0
            g_accel_norm = 0.0
        else:
            if grip_vel is not None:
                g_vel_norm = float(grip_vel) if self.gripper_normalized else float(grip_vel) / self.gripper_open_m
            elif self._prev_grip_pos is not None:
                g_vel_norm = (grip_norm - self._prev_grip_pos) / dt
            else:
                g_vel_norm = 0.0
            g_accel_norm = (g_vel_norm - self._prev_grip_vel) / dt if self._prev_grip_pos is not None else 0.0
        self._prev_grip_pos = grip_norm
        self._prev_grip_vel = g_vel_norm

        # 4. Real joint target vs actual state deviation (always from real joint sensors in RoboDojo!)
        q_err = q_target - q
        joint_dev = float(np.linalg.norm(q_err))
        wrist_slice = q_err[-3:] if q_err.size >= 3 else q_err
        wrist_dev = float(np.linalg.norm(wrist_slice))

        # 5. Real end-effector motion tracking error
        ee_err_vec = p_target - p_tcp
        ee_err_m = float(np.linalg.norm(ee_err_vec))
        dee_dt = (ee_err_m - self._prev_ee_err) / dt if self._prev_p_tcp is not None else 0.0
        self._prev_ee_err = ee_err_m

        # 6. Motion impediment: ratio of unrealized motion when a meaningful displacement was commanded
        raw_impediment = 0.0
        if self._prev_p_tcp is not None and self._prev_p_target is not None:
            cmd_dp = p_target - self._prev_p_target
            act_dp = p_tcp - self._prev_p_tcp
            cmd_mag = float(np.linalg.norm(cmd_dp))
            if cmd_mag > 1e-4:
                proj = float(np.dot(act_dp, cmd_dp) / cmd_mag)
                raw_impediment = float(np.clip(1.0 - proj / cmd_mag, 0.0, 1.0))
        self._prev_p_tcp = p_tcp.copy()
        self._prev_p_target = p_target.copy()

        # First-order frequency-invariant smoothing (alpha = dt / (tau + dt))
        alpha = dt / (self.filter_tau_s + dt)
        self._filt_impediment = (1.0 - alpha) * self._filt_impediment + alpha * raw_impediment

        # 7. Physical contact force proxies (N) — calibrated so severe obstruction/collision CAN reach >= 18..25 N
        #    and genuinely trigger GateMode.ABORT (threshold 17 N with soft=12, hard=22).
        #    Gate collision impediment by meaningful tracking error so benign mm-scale clamping never spikes!
        obstruction_gate = float(np.clip(max((ee_err_m - 0.012) / 0.025, (joint_dev - 0.08) / 0.15), 0.0, 1.0))
        collision_load = (
            18.0 * self._filt_impediment * obstruction_gate
            + 90.0 * max(0.0, ee_err_m - 0.020)
            + 16.0 * max(0.0, joint_dev - 0.12)
        )
        if self.gripper_is_command_only:
            clamp_load = (1.2 + 12.0 * joint_dev + 45.0 * ee_err_m) if closing else 0.0
            fn_proxy = float(np.clip(clamp_load + collision_load, 0.0, 26.0))
        else:
            clamp_load = 12.0 * grip_dev + 4.0 * self._filt_impediment * float(closing)
            fn_proxy = float(np.clip(clamp_load + collision_load, 0.0, 26.0))

        fs_proxy = float(np.clip(6.0 * wrist_dev + 25.0 * ee_err_m, 0.0, 14.0))
        dfn_dt = (fn_proxy - self._prev_fn) / dt
        self._prev_fn = fn_proxy

        # Slip proxy: sudden re-closing (when encoder present), sudden tracking drop, or abrupt load release
        slip_burst = 0.0
        if not self.gripper_is_command_only and closing and g_vel_norm < -0.35:
            slip_burst += min(1.5, abs(g_vel_norm) * 0.6)
        if dfn_dt < -6.0:
            slip_burst += min(1.5, abs(dfn_dt) * 0.08)
        if closing and abs(dee_dt) > 0.25:
            slip_burst += min(1.2, abs(dee_dt) * 1.5)
        raw_hf = float(np.clip(slip_burst + 0.02 * abs(g_accel_norm), 0.0, 3.0))
        self._filt_hf = (1.0 - alpha) * self._filt_hf + alpha * raw_hf

        mode = self._classify_mode(closing, fn_proxy, fs_proxy, self._filt_hf, g_vel_norm, dfn_dt)

        ee_xy_norm = float(np.hypot(ee_err_vec[0], ee_err_vec[1]))
        sin_th = float(ee_err_vec[1] / ee_xy_norm) if ee_xy_norm > 1e-5 else 0.0
        cos_th = float(ee_err_vec[0] / ee_xy_norm) if ee_xy_norm > 1e-5 else 1.0
        contact_area = float(np.clip(fn_proxy / 6.0 if self.gripper_is_command_only else grip_dev * 2.5, 0.0, 1.0))
        cop_x = float(np.clip(ee_err_vec[0] * 0.25, -0.015, 0.015))
        cop_y = float(np.clip(ee_err_vec[1] * 0.25, -0.015, 0.015))

        # Canonical 16D tactile vector matching TactileDescriptorExtractor channel-for-channel!
        vec = build_canonical_tactile_vector(
            fn_total=fn_proxy,
            area_norm=contact_area,
            cop_xy=(cop_x, cop_y),
            ft_total=fs_proxy,
            sin_theta=sin_th,
            cos_theta=cos_th,
            e_hf_total=self._filt_hf,
        )
        desc = TactileDescriptor(
            vector=vec,
            mode=mode,
            normal_force_total=fn_proxy,
            shear_force_total=fs_proxy,
            hf_energy_total=self._filt_hf,
        )
        return ContactObservation(
            descriptor=desc,
            channel_mask=self.channel_mask.copy(),
            dt_s=dt,
            grip_deviation=grip_dev,
            joint_deviation=joint_dev,
            ee_tracking_err_m=ee_err_m,
            grip_vel_change=g_accel_norm,
            motion_impediment=self._filt_impediment,
        )

    def _classify_mode(
        self,
        closing: bool,
        fn_proxy: float,
        fs_proxy: float,
        hf: float,
        g_vel_norm: float,
        dfn_dt: float,
    ) -> ContactMode:
        if fn_proxy < self.free_force_thresh:
            return ContactMode.FREE
        if hf > self.slip_hf_thresh or (not self.gripper_is_command_only and closing and g_vel_norm < -0.5 and dfn_dt < -4.0):
            return ContactMode.SLIP_TRANSITION
        if fn_proxy < self.stable_force_thresh:
            return ContactMode.APPROACH
        if fs_proxy / max(fn_proxy, 0.2) > 1.25:
            return ContactMode.SLIP_TRANSITION
        return ContactMode.STABLE_CONTACT
