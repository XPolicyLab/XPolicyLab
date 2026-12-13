"""RoboDojo / XPolicyLab observation & action adapter (aligned with official dual_x5 nested schema).

Official RoboDojo / XPolicyLab observation structure:
    obs["instruction"]                            -> str (instance instruction)
    obs["extra_info"]["detailed_instruction"]     -> str (optional official task description + scoring)
    obs["vision"]["cam_head"]["color"]            -> HxWx3 uint8 RGB numpy array (decoded by server)
    obs["vision"]["cam_left_wrist"]["color"]      -> HxWx3 uint8 RGB numpy array
    obs["vision"]["cam_right_wrist"]["color"]     -> HxWx3 uint8 RGB numpy array
    obs["state"]["left_arm_joint_state"]          -> (6,) float joint angles (rad)
    obs["state"]["right_arm_joint_state"]         -> (6,) float joint angles (rad)
    obs["state"]["left_ee_joint_state"]           -> (1,) normalized [0, 1] gripper command (prev_control)
    obs["state"]["right_ee_joint_state"]          -> (1,) normalized [0, 1] gripper command (prev_control)
    obs["state"]["left_ee_pose"]                  -> (7,) [x, y, z, qw, qx, qy, qz] world-relative EE pose
    obs["state"]["right_ee_pose"]                 -> (7,) [x, y, z, qw, qx, qy, qz] world-relative EE pose

Official XPolicyLab action chunk structure (`validate_action_chunk` in XPolicyLab/utils/action_chunks.py):
    Returns `list[dict[str, np.ndarray]]` of length `action_chunk`, where each dict contains ONLY the exact
    schema keys:
      action_type == "joint":
        {"left_arm_joint_state": (6,), "left_ee_joint_state": (1,),
         "right_arm_joint_state": (6,), "right_ee_joint_state": (1,)}
      action_type == "ee":
        {"left_ee_pose": (7,), "left_ee_joint_state": (1,),
         "right_ee_pose": (7,), "right_ee_joint_state": (1,)}
    with every gripper value normalized in [0.0, 1.0] (1D float32 array of shape (1,)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tvwla.config import RoboDojoConfig
from tvwla.embodiment.harness_base import HarnessBase
from tvwla.robodojo.contact_observer import ContactObservation, ContactObserver


def _quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).ravel()[:4]]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


@dataclass
class ArmProprio:
    """Normalized single-arm state and proprioceptive contact proxy."""

    arm: str
    q: np.ndarray  # (arm_dof,)
    dq: np.ndarray  # (arm_dof,)
    q_target: np.ndarray  # (arm_dof,)
    grip_pos: float  # normalized [0, 1] when cfg.gripper_normalized else meters
    grip_target: float  # normalized [0, 1] when cfg.gripper_normalized else meters
    p_tcp: np.ndarray  # (3,) world frame
    R_tcp: np.ndarray  # (3, 3) world frame
    contact: ContactObservation
    ee_pose_from_env: bool = False


@dataclass
class NormalizedRoboDojoObs:
    """Internal observation decoded from raw RoboDojo / XPolicyLab payload (RGB-only by default)."""

    timestamp_s: float
    instruction: str
    detailed_instruction: str
    rgb_views: Dict[str, np.ndarray]
    arms: Dict[str, ArmProprio]
    has_depth: bool = False
    camera_intrinsics: Dict[str, np.ndarray] = field(default_factory=dict)
    camera_extrinsics: Dict[str, np.ndarray] = field(default_factory=dict)
    raw_extras: Dict[str, Any] = field(default_factory=dict)


class RoboDojoAdapter:
    """Translates official RoboDojo/XPolicyLab dicts <-> internal harness state & compliant action chunks."""

    _CAM_ALIASES: Dict[str, Tuple[str, ...]] = {
        "cam_head": ("cam_head", "head_rgb", "head", "images.head"),
        "cam_left_wrist": ("cam_left_wrist", "left_wrist_rgb", "left_wrist", "images.left_wrist"),
        "cam_right_wrist": ("cam_right_wrist", "right_wrist_rgb", "right_wrist", "images.right_wrist"),
    }

    def __init__(
        self,
        cfg: RoboDojoConfig,
        arm_harnesses: Dict[str, HarnessBase],
        has_force_control: bool = False,
    ) -> None:
        self.cfg = cfg
        self.arm_harnesses = dict(arm_harnesses)
        self.has_force_control = bool(has_force_control)
        self._dt_default = 1.0 / max(float(cfg.control_hz), 1.0)

    def make_observers(self) -> Dict[str, ContactObserver]:
        """Create a fresh per-episode set of zero-parameter ContactObservers (one per arm)."""
        return {
            arm: ContactObserver(
                gripper_open_m=self.cfg.gripper_open_m,
                has_force_control=self.has_force_control,
                gripper_normalized=self.cfg.gripper_normalized,
                gripper_is_command_only=self.cfg.gripper_is_command_only,
            )
            for arm in self.cfg.arms
        }

    def _extract_rgb_views(
        self, raw_obs: Dict[str, Any]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], bool]:
        rgb_views: Dict[str, np.ndarray] = {}
        intrinsics: Dict[str, np.ndarray] = {}
        extrinsics: Dict[str, np.ndarray] = {}
        has_depth = any("depth" in k.lower() for k in raw_obs.keys())

        vision = raw_obs.get("vision") if isinstance(raw_obs.get("vision"), dict) else {}
        images_dict = raw_obs.get("images") if isinstance(raw_obs.get("images"), dict) else {}

        # First scan official nested obs["vision"][cam_name]
        for cam_name, cam_val in vision.items():
            if isinstance(cam_val, dict):
                if "depth" in cam_val or "approximate_depth" in cam_val:
                    has_depth = True
                for img_key in ("color", "colors", "rgb", "image"):
                    if img_key in cam_val and cam_val[img_key] is not None:
                        rgb_views[cam_name] = np.asarray(cam_val[img_key])
                        break
                if cam_val.get("intrinsic_matrix") is not None:
                    intrinsics[cam_name] = np.asarray(cam_val["intrinsic_matrix"], dtype=np.float64)
                if cam_val.get("extrinsic_matrix") is not None:
                    extrinsics[cam_name] = np.asarray(cam_val["extrinsic_matrix"], dtype=np.float64)
            elif cam_val is not None:
                rgb_views[cam_name] = np.asarray(cam_val)

        # Fallback to configured rgb_keys and flat legacy keys
        for key in self.cfg.rgb_keys:
            if key in rgb_views:
                continue
            aliases = self._CAM_ALIASES.get(key, (key,))
            for alias in aliases:
                if alias in vision and isinstance(vision[alias], dict):
                    for ik in ("color", "rgb", "image"):
                        if vision[alias].get(ik) is not None:
                            rgb_views[key] = np.asarray(vision[alias][ik])
                            break
                elif alias in raw_obs and raw_obs[alias] is not None:
                    rgb_views[key] = np.asarray(raw_obs[alias])
                elif alias in images_dict and images_dict[alias] is not None:
                    rgb_views[key] = np.asarray(images_dict[alias])
                if key in rgb_views:
                    break
        return rgb_views, intrinsics, extrinsics, has_depth

    def decode_observation(
        self,
        raw_obs: Dict[str, Any],
        observers: Dict[str, ContactObserver],
        last_targets: Dict[str, Tuple[np.ndarray, float]],
        prev_q: Dict[str, np.ndarray],
        step_index: int,
        default_instruction: str = "",
    ) -> NormalizedRoboDojoObs:
        """Parse official nested RoboDojo observation (or flat fallback) and compute canonical 16D proxy."""
        add_info = raw_obs.get("additional_info") if isinstance(raw_obs.get("additional_info"), dict) else {}
        freq = float(add_info.get("frequency", self.cfg.control_hz) or self.cfg.control_hz)
        dt_eff = 1.0 / max(freq, 1.0)
        ts = float(raw_obs.get("timestamp_s", raw_obs.get("timestamp", step_index * dt_eff)))

        extra_info = raw_obs.get("extra_info") if isinstance(raw_obs.get("extra_info"), dict) else {}
        detailed_instruction = str(extra_info.get("detailed_instruction", "") or "")
        inst_raw = raw_obs.get("instruction", raw_obs.get("task", ""))
        instruction = str(inst_raw) if inst_raw else (default_instruction or detailed_instruction)

        rgb_views, cam_K, cam_E, has_depth = self._extract_rgb_views(raw_obs)

        # Official obs["state"] is a dict; only treat non-dict state/observation.state/qpos as flat arrays!
        state_obj = raw_obs.get("state")
        state_dict: Dict[str, Any] = state_obj if isinstance(state_obj, dict) else {}
        action_dict: Dict[str, Any] = raw_obs.get("action") if isinstance(raw_obs.get("action"), dict) else {}

        flat_arr: Optional[np.ndarray] = None
        if not state_dict:
            flat_cand = raw_obs.get("observation.state")
            if flat_cand is None and state_obj is not None and not isinstance(state_obj, dict):
                flat_cand = state_obj
            if flat_cand is None:
                flat_cand = raw_obs.get("qpos")
            if flat_cand is not None and not isinstance(flat_cand, dict):
                flat_arr = np.asarray(flat_cand, dtype=np.float64).ravel()
        arm_stride = self.cfg.arm_dof + 1

        arms_out: Dict[str, ArmProprio] = {}
        for idx, arm in enumerate(self.cfg.arms):
            harness = self.arm_harnesses[arm]
            dof = harness.dof
            q_key_cfg = self.cfg.joint_pos_key.format(arm=arm)
            g_key_cfg = self.cfg.gripper_pos_key.format(arm=arm)
            ee_key_cfg = self.cfg.ee_pose_key.format(arm=arm)

            # 1. Joint angles: prefer official obs["state"]["{arm}_arm_joint_state"], then legacy keys
            q_val = None
            for k in (q_key_cfg, f"{arm}_arm_joint_state", f"{arm}_joint_pos"):
                if k in state_dict and state_dict[k] is not None:
                    q_val = state_dict[k]
                    break
                if k in raw_obs and raw_obs[k] is not None:
                    q_val = raw_obs[k]
                    break
            if q_val is not None:
                q = np.asarray(q_val, dtype=np.float64).ravel()[:dof]
            elif flat_arr is not None and flat_arr.size >= (idx + 1) * arm_stride:
                q = flat_arr[idx * arm_stride : idx * arm_stride + dof].copy()
            else:
                q = harness.home_q.copy()

            # 2. Gripper state (normalized [0, 1] in official RoboDojo)
            g_val = None
            for k in (g_key_cfg, f"{arm}_ee_joint_state", f"{arm}_gripper_pos"):
                if k in state_dict and state_dict[k] is not None:
                    g_val = state_dict[k]
                    break
                if k in raw_obs and raw_obs[k] is not None:
                    g_val = raw_obs[k]
                    break
            if g_val is not None:
                raw_g = float(np.asarray(g_val, dtype=np.float64).ravel()[0])
                # Convert meter inputs cleanly when normalized mode is active and legacy meter key was used
                if self.cfg.gripper_normalized and (f"{arm}_gripper_pos" in raw_obs) and (f"{arm}_ee_joint_state" not in state_dict):
                    grip_pos = float(np.clip(raw_g / max(self.cfg.gripper_open_m, 1e-4), 0.0, 1.0)) if raw_g <= self.cfg.gripper_open_m + 0.01 else float(np.clip(raw_g, 0.0, 1.0))
                else:
                    grip_pos = float(np.clip(raw_g, 0.0, 1.0)) if self.cfg.gripper_normalized else raw_g
            elif flat_arr is not None and flat_arr.size >= (idx + 1) * arm_stride:
                raw_g = float(flat_arr[idx * arm_stride + dof])
                grip_pos = float(np.clip(raw_g / max(self.cfg.gripper_open_m, 1e-4), 0.0, 1.0)) if (self.cfg.gripper_normalized and raw_g <= self.cfg.gripper_open_m + 0.01) else raw_g
            else:
                grip_pos = 1.0 if self.cfg.gripper_normalized else float(self.cfg.gripper_open_m)

            prev_qt, prev_gt = last_targets.get(arm, (q.copy(), grip_pos))
            qt_raw = raw_obs.get(f"{arm}_joint_target")
            if qt_raw is None and f"{arm}_arm_joint_state" in action_dict and arm not in last_targets:
                qt_raw = action_dict[f"{arm}_arm_joint_state"]
            q_target = np.asarray(qt_raw, dtype=np.float64).ravel()[:dof] if qt_raw is not None else prev_qt

            gt_raw = raw_obs.get(f"{arm}_gripper_target")
            if gt_raw is not None:
                grip_target = float(np.asarray(gt_raw, dtype=np.float64).ravel()[0])
            else:
                grip_target = prev_gt

            vel_raw = state_dict.get(f"{arm}_arm_joint_vel", raw_obs.get(f"{arm}_joint_vel"))
            if vel_raw is not None:
                dq = np.asarray(vel_raw, dtype=np.float64).ravel()[:dof]
            elif arm in prev_q:
                dq = (q - prev_q[arm]) / dt_eff
            else:
                dq = np.zeros(dof, dtype=np.float64)

            # 3. Real world EE pose from obs["state"]["{arm}_ee_pose"] when present, else URDF FK
            p_tcp, R_tcp = harness.fk(q)
            ee_from_env = False
            ee_raw = state_dict.get(ee_key_cfg, state_dict.get(f"{arm}_ee_pose"))
            if ee_raw is not None:
                ee_arr = np.asarray(ee_raw, dtype=np.float64).ravel()
                if ee_arr.size >= 7 and np.all(np.isfinite(ee_arr[:7])):
                    p_tcp = ee_arr[:3].copy()
                    R_tcp = _quat_wxyz_to_rot(ee_arr[3:7])
                    ee_from_env = True
            p_target, _ = harness.fk(q_target)

            obs_contact = observers[arm].observe(
                q=q,
                q_target=q_target,
                grip_pos=grip_pos,
                grip_target=grip_target,
                p_tcp=p_tcp,
                p_target=p_target,
                timestamp_s=ts,
            )
            arms_out[arm] = ArmProprio(
                arm=arm,
                q=q,
                dq=dq,
                q_target=q_target,
                grip_pos=grip_pos,
                grip_target=grip_target,
                p_tcp=p_tcp,
                R_tcp=R_tcp,
                contact=obs_contact,
                ee_pose_from_env=ee_from_env,
            )

        return NormalizedRoboDojoObs(
            timestamp_s=ts,
            instruction=instruction,
            detailed_instruction=detailed_instruction,
            rgb_views=rgb_views,
            arms=arms_out,
            has_depth=has_depth,
            camera_intrinsics=cam_K,
            camera_extrinsics=cam_E,
            raw_extras={
                k: v for k, v in raw_obs.items()
                if k in ("demo", "objects", "wrist_detections", "extra_info", "additional_info")
            },
        )

    def pack_single_step(
        self,
        joint_targets: Dict[str, np.ndarray],
        gripper_targets_norm: Dict[str, float],
        ee_poses: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Dict[str, np.ndarray]:
        """Pack one single control tick strictly matching XPolicyLab's `get_robot_state_schema`.

        Contains ONLY official schema keys (no extra diagnostic keys!) and normalized [0, 1] gripper arrays.
        """
        step: Dict[str, np.ndarray] = {}
        for arm in self.cfg.arms:
            g_norm = float(np.clip(gripper_targets_norm[arm], 0.0, 1.0))
            if self.cfg.action_type == "ee":
                if ee_poses is not None and arm in ee_poses:
                    p, R = ee_poses[arm]
                else:
                    p, R = self.arm_harnesses[arm].fk(np.asarray(joint_targets[arm], dtype=np.float64))
                quat = _rot_to_quat_wxyz(R)
                step[f"{arm}_ee_pose"] = np.concatenate([np.asarray(p, dtype=np.float64).ravel()[:3], quat]).astype(np.float32)
            else:
                q_des = np.asarray(joint_targets[arm], dtype=np.float32).ravel()[: self.cfg.arm_dof]
                step[f"{arm}_arm_joint_state"] = q_des
            step[f"{arm}_ee_joint_state"] = np.array([g_norm], dtype=np.float32)
        return step

    def pack_action(
        self,
        joint_targets: Dict[str, np.ndarray],
        gripper_targets_norm: Dict[str, float],
        chunk: Optional[int] = None,
        ee_poses: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> List[Dict[str, np.ndarray]]:
        """Pack an official XPolicyLab action chunk: `list[dict[str, np.ndarray]]` of length `chunk`."""
        n_chunk = max(1, int(chunk or self.cfg.action_chunk))
        base = self.pack_single_step(joint_targets, gripper_targets_norm, ee_poses=ee_poses)
        return [{k: v.copy() for k, v in base.items()} for _ in range(n_chunk)]
