"""Analytical safety gate and guarded short-horizon executor for 4D-WAM proposals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import threading
from typing import Any

import numpy as np

from e5prit_rua.core.link.wam_client import SerializedWamWorker, WamActionProvider
from e5prit_rua.core.robot.arx_kinematics import (
    ARMS,
    LOWER_LIMITS,
    UPPER_LIMITS,
    bimanual_clearance,
)
from e5prit_rua.core.robot.schema import ArmCommand, Observation

_MAX_HORIZON = 24
_SAMPLE_STEP_RAD = 0.05
_LIMIT_EPS = 1e-4
_JAW_MIN_RAW = -0.05
_JAW_MAX_RAW = 1.05
_RELEASE_TOL = 0.01
_STALL_DELTA_RAD = 1e-4
_CONTACT_EXEMPT_RADIUS_M = 0.052
_ARM_SLICES: dict[str, slice] = {"left": slice(0, 6), "right": slice(7, 13)}
_JAW_INDEX: dict[str, int] = {"left": 6, "right": 13}
_CAM_ORDER = ("head", "left_wrist", "right_wrist")
_ERROR_STATUSES = frozenset({"timeout", "offline", "budget_exhausted", "closed", "busy"})


def _as_finite_array(raw: Any, size: int) -> np.ndarray | None:
    if isinstance(raw, (str, bytes, bool, np.bool_)):
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.shape[0] != size:
        return None
    if not bool(np.all(np.isfinite(arr))):
        return None
    return arr


def _extract_ee_scalar(raw: Any) -> float | None:
    if isinstance(raw, (str, bytes, bool, np.bool_)):
        return None
    if isinstance(raw, (list, tuple, np.ndarray)):
        arr = _as_finite_array(raw, 1)
        return None if arr is None else float(arr[0])
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _parse_action_14d(raw_item: Any) -> np.ndarray | None:
    if isinstance(raw_item, Mapping):
        parts: list[float] = []
        for side in ARMS:
            arm_q = _as_finite_array(raw_item.get(f"{side}_arm_joint_state"), 6)
            ee_v = _extract_ee_scalar(raw_item.get(f"{side}_ee_joint_state"))
            if arm_q is None or ee_v is None:
                return None
            parts.extend(float(v) for v in arm_q)
            parts.append(ee_v)
        return np.asarray(parts, dtype=np.float64)
    return _as_finite_array(raw_item, 14)


def _live_q14(obs: Observation) -> np.ndarray | None:
    values: list[float] = []
    for side in ARMS:
        if side not in obs.arms:
            return None
        arm_st = obs.arms[side]
        arm_q = _as_finite_array(arm_st.joints, 6)
        jaw = _extract_ee_scalar(arm_st.gripper_opening)
        if arm_q is None or jaw is None:
            return None
        values.extend(float(v) for v in arm_q)
        values.append(jaw)
    return np.asarray(values, dtype=np.float64)


def _normalize_active_arms(arms: Sequence[str] | str | None) -> tuple[str, ...]:
    if arms is None:
        return ARMS
    items = (arms,) if isinstance(arms, str) else tuple(arms)
    if not items:
        raise ValueError("arms must not be empty")
    chosen: list[str] = []
    for raw in items:
        side = str(raw).strip()
        if side not in ARMS:
            raise ValueError(f"unsupported arm identifier {side!r}")
        if side not in chosen:
            chosen.append(side)
    return tuple(chosen)


def _parse_contact_xy(contact_target_xyz: Sequence[float] | None) -> np.ndarray | None:
    if contact_target_xyz is None:
        return None
    vec = _as_finite_array(contact_target_xyz, 3)
    if vec is None:
        raise ValueError("contact_target_xyz must be a finite 3-element coordinate")
    return vec[:2].copy()


def _build_provider_obs(obs: Observation, q14: np.ndarray) -> dict[str, Any]:
    rgb_map = {
        name: obs.cameras[name].rgb
        for name in _CAM_ORDER
        if name in obs.cameras
    }
    return {
        "rgb": rgb_map,
        "q0": [float(v) for v in q14],
        "step": int(obs.tick),
    }


def _arm_grasp_xyz(engine: Any, side: str, joints: np.ndarray) -> np.ndarray:
    kin = engine.planner.model
    return kin.grasp_pose_from_flange(kin.fk(side, joints)).position.copy()


class GuardedWamController:
    """Screens every 4D-WAM joint step through kinematics, clearance, and drop guards."""

    def __init__(
        self,
        engine: Any,
        provider: WamActionProvider | None = None,
        *,
        enabled: bool = False,
        timeout_s: float = 8.0,
        budget_s: float = 45.0,
        max_joint_delta_rad: float = 0.5,
        min_clearance_m: float = 0.002,
        stall_frames: int = 3,
    ) -> None:
        self._engine = engine
        self._provider = provider
        self.enabled = bool(enabled)
        self.timeout_s = max(0.01, float(timeout_s))
        self.budget_s = max(0.0, float(budget_s))
        self.max_joint_delta_rad = max(0.01, float(max_joint_delta_rad))
        self.min_clearance_m = float(min_clearance_m)
        self.stall_frames = max(1, int(stall_frames))
        self._lock = threading.Lock()
        self._closed = False
        self._worker: SerializedWamWorker | None = None
        self._calls = 0
        self._steps_total = 0
        self._vetoes = 0

    def _ensure_worker(self) -> tuple[SerializedWamWorker | None, str | None]:
        with self._lock:
            if self._closed:
                return None, "closed"
            if not self.enabled:
                return None, "disabled"
            if self._provider is None:
                return None, "offline"
            if self._worker is None:
                self._worker = SerializedWamWorker(
                    self._provider.predict,
                    timeout_s=self.timeout_s,
                    budget_s=self.budget_s,
                )
            return self._worker, None

    def _fetch_actions(
        self,
        obs: Observation,
        q14: np.ndarray,
        instruction: str,
    ) -> tuple[list[Any] | None, str | None]:
        worker, err = self._ensure_worker()
        if err is not None or worker is None:
            return None, err or "offline"
        raw_resp = worker.predict(_build_provider_obs(obs, q14), str(instruction or ""))
        if isinstance(raw_resp, Mapping):
            status = raw_resp.get("status")
            if isinstance(status, str) and status in _ERROR_STATUSES:
                return None, status
            raw_actions = raw_resp.get("actions")
        else:
            raw_actions = raw_resp
        if not isinstance(raw_actions, (list, tuple)) or not raw_actions:
            return None, "invalid_action"
        return list(raw_actions), None

    def _screen_action(
        self,
        raw_item: Any,
        live_obs: Observation,
        live_q14: np.ndarray | None,
        *,
        active_arms: tuple[str, ...],
        hold_joints: Mapping[str, np.ndarray],
        opening_limits: Mapping[str, float],
        anchor_xyz: Mapping[str, np.ndarray],
        funnel_radius_m: float | None,
        max_lift_m: float | None,
        contact_xy: np.ndarray | None,
    ) -> tuple[dict[str, ArmCommand] | None, np.ndarray | None, str | None]:
        if live_q14 is None or live_q14.shape != (14,) or not bool(np.all(np.isfinite(live_q14))):
            return None, None, "invalid_measurement"
        parsed = _parse_action_14d(raw_item)
        if parsed is None:
            return None, None, "invalid_action"

        active_set = set(active_arms)
        live_q = {side: live_q14[_ARM_SLICES[side]].copy() for side in ARMS}
        cmd_q: dict[str, np.ndarray] = {}
        cmd_jaw: dict[str, float] = {}

        for side in ARMS:
            if side not in active_set:
                cmd_q[side] = np.asarray(hold_joints[side], dtype=np.float64).copy()
                cmd_jaw[side] = float(np.clip(float(live_obs.arms[side].gripper_command), 0.0, 1.0))
                continue

            raw_jaw = float(parsed[_JAW_INDEX[side]])
            if raw_jaw < _JAW_MIN_RAW or raw_jaw > _JAW_MAX_RAW:
                return None, None, "opening_range"
            cmd_jaw[side] = float(np.clip(raw_jaw, 0.0, 1.0))

            q_prop = parsed[_ARM_SLICES[side]].copy()
            if bool(np.any(q_prop < LOWER_LIMITS - _LIMIT_EPS)) or bool(np.any(q_prop > UPPER_LIMITS + _LIMIT_EPS)):
                return None, None, "joint_limits"
            q_clamped = np.clip(q_prop, LOWER_LIMITS, UPPER_LIMITS)
            if float(np.max(np.abs(q_clamped - live_q[side]))) > self.max_joint_delta_rad:
                return None, None, "joint_jump"
            if side in opening_limits and cmd_jaw[side] > float(opening_limits[side]) + _RELEASE_TOL:
                return None, None, "unexpected_open"
            cmd_q[side] = q_clamped

        max_delta = max(float(np.max(np.abs(cmd_q[side] - live_q[side]))) for side in ARMS)
        segments = max(1, int(math.ceil(max_delta / _SAMPLE_STEP_RAD)))
        kin = self._engine.planner.model
        support_z = self._engine.support_z
        swept_pts: dict[str, list[np.ndarray]] = {
            side: [_arm_grasp_xyz(self._engine, side, live_q[side])]
            for side in active_arms
        }

        for idx in range(1, segments + 1):
            frac = idx / segments
            q_interp = {side: live_q[side] + frac * (cmd_q[side] - live_q[side]) for side in ARMS}
            clr = bimanual_clearance(kin, q_interp["left"], q_interp["right"])
            if bool(clr["colliding"]) or float(clr["clearance_m"]) < self.min_clearance_m:
                return None, None, "self_collision"
            for side in active_arms:
                surf_ok, _ = kin.surface_clearance_ok(side, q_interp[side], support_z=support_z)
                if not surf_ok:
                    return None, None, "table_collision"
                pt_xyz = _arm_grasp_xyz(self._engine, side, q_interp[side])
                if funnel_radius_m is not None:
                    if float(np.linalg.norm(pt_xyz - anchor_xyz[side])) > float(funnel_radius_m):
                        return None, None, "spatial_funnel_exceeded"
                if max_lift_m is not None:
                    if float(pt_xyz[2] - anchor_xyz[side][2]) > float(max_lift_m):
                        return None, None, "max_lift_exceeded"
                swept_pts[side].append(pt_xyz)

        for side in active_arms:
            hang_m, radius_m = self._engine.motion.held_envelope(side)
            chk = self._engine.world4d.check_swept_path(
                swept_pts[side],
                held_hang_m=hang_m,
                held_radius_m=radius_m,
                exempt_endpoints_m=0.0,
            )
            if not chk.get("clear", True):
                conflicts = chk.get("conflicts") or []
                if contact_xy is not None:
                    non_target = [
                        row for row in conflicts
                        if float(np.hypot(row["xy"][0] - contact_xy[0], row["xy"][1] - contact_xy[1])) >= _CONTACT_EXEMPT_RADIUS_M
                    ]
                else:
                    non_target = list(conflicts)
                if non_target or not conflicts:
                    return None, None, "obstacle_collision"

        cmds = {
            side: ArmCommand(ee_pose=None, gripper=float(cmd_jaw[side]), joints=cmd_q[side].copy())
            for side in ARMS
        }
        next_q14 = np.zeros(14, dtype=np.float64)
        for side in ARMS:
            next_q14[_ARM_SLICES[side]] = cmd_q[side]
            next_q14[_JAW_INDEX[side]] = cmd_jaw[side]
        return cmds, next_q14, None

    def propose(
        self,
        instruction: str = "",
        *,
        arms: Sequence[str] | str | None = None,
        max_steps: int = 8,
        funnel_radius_m: float | None = None,
        max_lift_m: float | None = None,
        contact_target_xyz: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Dry-run screen up to ``max_steps`` predicted actions without advancing ticks."""
        active = _normalize_active_arms(arms)
        contact_xy = _parse_contact_xy(contact_target_xyz)
        horizon = min(max(1, int(max_steps)), _MAX_HORIZON)
        obs = self._engine.obs
        start_q14 = _live_q14(obs)
        zero_disp = {side: 0.0 for side in active}
        if start_q14 is None:
            return {
                "ok": False,
                "status": "invalid_measurement",
                "valid_steps": 0,
                "total_predicted": 0,
                "active_arms": list(active),
                "pred_arm_disp_mm": zero_disp,
                "vetoed": True,
                "veto_reason": "invalid_measurement",
            }

        actions, err = self._fetch_actions(obs, start_q14, instruction)
        if err is not None or actions is None:
            return {
                "ok": False,
                "status": str(err or "offline"),
                "valid_steps": 0,
                "total_predicted": 0,
                "active_arms": list(active),
                "pred_arm_disp_mm": zero_disp,
                "vetoed": True,
                "veto_reason": str(err or "offline"),
            }

        anchor_xyz = {side: _arm_grasp_xyz(self._engine, side, start_q14[_ARM_SLICES[side]]) for side in active}
        hold_joints = {side: self._engine.executor.hold_joints(side) for side in ARMS}
        opening_limits = {
            side: float(obs.arms[side].gripper_opening)
            for side in active
            if self._engine.motion.is_carrying(side)
            or self._engine.motion.holding_state(side).get("holding") == "yes"
        }

        sim_q = start_q14.copy()
        valid_steps = 0
        veto_reason: str | None = None
        for raw_item in actions[:horizon]:
            _, next_q, reason = self._screen_action(
                raw_item,
                obs,
                sim_q,
                active_arms=active,
                hold_joints=hold_joints,
                opening_limits=opening_limits,
                anchor_xyz=anchor_xyz,
                funnel_radius_m=funnel_radius_m,
                max_lift_m=max_lift_m,
                contact_xy=contact_xy,
            )
            if reason is not None or next_q is None:
                veto_reason = reason or "invalid_action"
                break
            sim_q = next_q
            valid_steps += 1

        disp_mm = {
            side: round(
                float(np.linalg.norm(_arm_grasp_xyz(self._engine, side, sim_q[_ARM_SLICES[side]]) - anchor_xyz[side])) * 1000.0,
                2,
            )
            for side in active
        }
        vetoed = veto_reason is not None
        ok = valid_steps > 0 and not vetoed
        return {
            "ok": ok,
            "status": "ok" if ok else "vetoed",
            "valid_steps": valid_steps,
            "total_predicted": len(actions),
            "active_arms": list(active),
            "pred_arm_disp_mm": disp_mm,
            "vetoed": vetoed,
            "veto_reason": veto_reason,
        }

    def act(
        self,
        instruction: str = "",
        *,
        arms: Sequence[str] | str | None = None,
        max_steps: int = 8,
        allow_release: bool = False,
        funnel_radius_m: float | None = None,
        max_lift_m: float | None = None,
        contact_target_xyz: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Fetch one proposal and step each action after live re-screening, aborting on risk."""
        active = _normalize_active_arms(arms)
        contact_xy = _parse_contact_xy(contact_target_xyz)
        horizon = min(max(1, int(max_steps)), _MAX_HORIZON)
        self._calls += 1
        start_obs = self._engine.obs
        start_q14 = _live_q14(start_obs)
        holding_now = {side: self._engine.motion.holding_state(side).get("holding") for side in active}
        zero_disp = {side: 0.0 for side in active}
        if start_q14 is None:
            self._vetoes += 1
            return {
                "ok": False,
                "status": "invalid_measurement",
                "steps_executed": 0,
                "arm_disp_mm": zero_disp,
                "active_arms": list(active),
                "veto_reason": "invalid_measurement",
                "holding": holding_now,
                "tick": int(self._engine.tick),
            }

        actions, err = self._fetch_actions(start_obs, start_q14, instruction)
        if err is not None or actions is None:
            self._vetoes += 1
            return {
                "ok": False,
                "status": str(err or "offline"),
                "steps_executed": 0,
                "arm_disp_mm": zero_disp,
                "active_arms": list(active),
                "veto_reason": str(err or "offline"),
                "holding": holding_now,
                "tick": int(self._engine.tick),
            }

        anchor_xyz = {side: _arm_grasp_xyz(self._engine, side, start_q14[_ARM_SLICES[side]]) for side in active}
        hold_joints = {side: self._engine.executor.hold_joints(side) for side in ARMS}
        last_valid_q = {side: start_q14[_ARM_SLICES[side]].copy() for side in ARMS}
        was_holding = {side: holding_now[side] == "yes" for side in active}
        opening_limits: dict[str, float] = {}
        if not allow_release:
            for side in active:
                if self._engine.motion.is_carrying(side) or was_holding[side]:
                    opening_limits[side] = float(start_obs.arms[side].gripper_opening)

        steps_run = 0
        status = "ok"
        veto_reason: str | None = None
        drop_streaks = {side: 0 for side in active}
        dropped_arms: set[str] = set()
        arm_stall_counts = {side: 0 for side in active}

        try:
            for raw_item in actions[:horizon]:
                cur_obs = self._engine.obs
                cur_q14 = _live_q14(cur_obs)
                cmds, _, reason = self._screen_action(
                    raw_item,
                    cur_obs,
                    cur_q14,
                    active_arms=active,
                    hold_joints=hold_joints,
                    opening_limits=opening_limits,
                    anchor_xyz=anchor_xyz,
                    funnel_radius_m=funnel_radius_m,
                    max_lift_m=max_lift_m,
                    contact_xy=contact_xy,
                )
                if reason is not None or cmds is None:
                    veto_reason = reason or "invalid_action"
                    self._vetoes += 1
                    status = "vetoed" if steps_run == 0 else "partial_vetoed"
                    break

                assert cur_q14 is not None
                next_obs = self._engine.executor.step(cmds)
                steps_run += 1

                next_q14 = _live_q14(next_obs)
                if next_q14 is None:
                    status = "invalid_measurement"
                    veto_reason = "invalid_measurement"
                    break
                for side in ARMS:
                    last_valid_q[side] = next_q14[_ARM_SLICES[side]].copy()

                drift_reason: str | None = None
                for side in active:
                    meas_xyz = _arm_grasp_xyz(self._engine, side, last_valid_q[side])
                    if funnel_radius_m is not None and float(np.linalg.norm(meas_xyz - anchor_xyz[side])) > float(funnel_radius_m):
                        drift_reason = "spatial_funnel_exceeded"
                        break
                    if max_lift_m is not None and float(meas_xyz[2] - anchor_xyz[side][2]) > float(max_lift_m):
                        drift_reason = "max_lift_exceeded"
                        break
                if drift_reason is not None:
                    status = "drift_aborted"
                    veto_reason = drift_reason
                    break

                if not allow_release:
                    for side in active:
                        if side in opening_limits or was_holding[side] or self._engine.motion.is_carrying(side):
                            lost, drop_streaks[side] = self._engine.motion.check_payload_loss(
                                side, next_obs, drop_streaks[side]
                            )
                            if was_holding[side] and self._engine.motion.holding_state(side).get("holding") == "no":
                                lost = True
                            if lost:
                                dropped_arms.add(side)
                    if dropped_arms:
                        status = "dropped"
                        veto_reason = "payload_dropped"
                        break

                for side in active:
                    if side in dropped_arms:
                        continue
                    st_side = next_obs.arms[side]
                    jaw_cmd = float(st_side.gripper_command)
                    jaw_open = float(st_side.gripper_opening)
                    margin = max(0.0, jaw_open - jaw_cmd)
                    hold_verdict = self._engine.motion.holding_state(side).get("holding")
                    if jaw_cmd < 0.80 and (hold_verdict == "yes" or margin >= 0.015):
                        self._engine.motion.enroll_external_hold(side, jaw_cmd, jaw_open)
                        was_holding[side] = True
                        if not allow_release:
                            prev_lim = opening_limits.get(side)
                            opening_limits[side] = jaw_open if prev_lim is None else min(prev_lim, jaw_open)
                    elif not allow_release and side in opening_limits:
                        opening_limits[side] = min(opening_limits[side], jaw_open)

                arm_moved: dict[str, float] = {}
                arm_cmd_delta: dict[str, float] = {}
                for side in active:
                    sl = _ARM_SLICES[side]
                    ji = _JAW_INDEX[side]
                    q_d = float(np.max(np.abs(next_q14[sl] - cur_q14[sl])))
                    j_d = abs(float(next_q14[ji] - cur_q14[ji]))
                    arm_moved[side] = max(q_d, j_d)
                    cmd_q_d = float(np.max(np.abs(np.asarray(cmds[side].joints, dtype=np.float64) - cur_q14[sl])))
                    cmd_j_d = abs(float(cmds[side].gripper - cur_q14[ji]))
                    arm_cmd_delta[side] = max(cmd_q_d, cmd_j_d)
                all_idle_moved = all(arm_moved[s] < _STALL_DELTA_RAD for s in active)
                stalled_hit = False
                for side in active:
                    if arm_moved[side] < _STALL_DELTA_RAD and (arm_cmd_delta[side] >= _STALL_DELTA_RAD or all_idle_moved):
                        arm_stall_counts[side] += 1
                        if arm_stall_counts[side] >= self.stall_frames:
                            stalled_hit = True
                    else:
                        arm_stall_counts[side] = 0
                if stalled_hit:
                    status = "stalled"
                    break
        finally:
            if steps_run > 0:
                latest = self._engine.obs
                latest_q14 = _live_q14(latest)
                for side in ARMS:
                    anchor_q = (
                        latest_q14[_ARM_SLICES[side]].copy()
                        if latest_q14 is not None
                        else last_valid_q[side].copy()
                    )
                    self._engine.executor.sync_hold_joints(side, anchor_q)
                    if side in dropped_arms:
                        self._engine.motion.clear_payload(side)
                    elif (
                        allow_release
                        and side in active
                        and float(latest.arms[side].gripper_command) >= 0.80
                        and self._engine.motion.holding_state(side).get("holding") == "no"
                    ):
                        self._engine.motion.clear_payload(side)
                self._engine.note_motion(int(latest.tick))

        self._steps_total += steps_run
        end_obs = self._engine.obs
        end_q14 = _live_q14(end_obs)
        if end_q14 is not None:
            arm_disp_mm = {
                side: round(
                    float(np.linalg.norm(_arm_grasp_xyz(self._engine, side, end_q14[_ARM_SLICES[side]]) - anchor_xyz[side])) * 1000.0,
                    2,
                )
                for side in active
            }
        else:
            arm_disp_mm = zero_disp
        final_holding = {side: self._engine.motion.holding_state(side).get("holding") for side in active}
        return {
            "ok": steps_run > 0 and status == "ok",
            "status": status,
            "steps_executed": steps_run,
            "arm_disp_mm": arm_disp_mm,
            "active_arms": list(active),
            "veto_reason": veto_reason,
            "holding": final_holding,
            "tick": int(self._engine.tick),
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            worker = self._worker
        used_s = worker.used_s if worker is not None else 0.0
        return {
            "enabled": self.enabled,
            "calls": int(self._calls),
            "steps_total": int(self._steps_total),
            "vetoes": int(self._vetoes),
            "used_s": round(float(used_s), 3),
        }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            worker = self._worker
            self._worker = None
            provider = self._provider
        if worker is not None:
            worker.close()
        if provider is not None:
            reset_fn = getattr(provider, "reset", None)
            if callable(reset_fn):
                try:
                    reset_fn()
                except Exception:  # noqa: BLE001
                    pass
