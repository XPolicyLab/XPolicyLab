"""Tick-level command runner and closed-loop joint/Cartesian servo controller."""

from __future__ import annotations

import dataclasses as dc
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from e5prit_rua.core.robot.arx_kinematics import ARMS
from e5prit_rua.core.robot.schema import ArmCommand, EnvInterface, Observation
from e5prit_rua.core.robot.transforms import Pose, rot_x


@dc.dataclass(frozen=True)
class _ServoConfig:
    pos_tol_m: float = 0.0035
    rot_tol_rad: float = 0.025
    fine_pos_tol_m: float = 0.0025
    fine_rot_tol_rad: float = 0.020
    node_reach_rad: float = 0.14
    min_progress_rad: float = 0.015
    stall_ticks: int = 4
    node_tick_cap: int = 10
    default_settle: int = 12
    tail_window: int = 4
    tail_pos_delta_m: float = 0.0012
    tail_rot_delta_rad: float = 0.010


@dc.dataclass(frozen=True)
class _GripConfig:
    empty_margin_floor: float = 0.004
    thick_baseline_floor: float = 0.040
    drop_margin_cap: float = 0.012
    drop_streak_limit: int = 2
    sheet_tip_gap_m: float = 0.008


_SERVO = _ServoConfig()
_GRIP = _GripConfig()
_OPEN_WORDS = frozenset({"open", "opened", "release"})
_CLOSE_WORDS = frozenset({"close", "closed", "grasp", "pinch"})


def _summarize_lag(delta_m: np.ndarray) -> tuple[float, list[float], str]:
    """Convert a 3D tracking error vector into scalar mm, vector mm, and blocking axis."""
    err = np.asarray(delta_m, dtype=np.float64).reshape(3)
    norm_m = float(np.linalg.norm(err))
    mm_vec = [round(float(comp) * 1000.0, 2) for comp in err]
    mm_mag = round(norm_m * 1000.0, 2)
    if norm_m < 0.006:
        return mm_mag, mm_vec, "none"
    z_ratio = float(err[2]) / norm_m
    if z_ratio <= -0.50:
        return mm_mag, mm_vec, "z_from_below"
    if z_ratio >= 0.50:
        return mm_mag, mm_vec, "z_from_above"
    return mm_mag, mm_vec, "lateral"


def _parse_jaw_target(raw: Any) -> float:
    if isinstance(raw, str):
        word = raw.strip().lower()
        if word in _OPEN_WORDS:
            return 1.0
        if word in _CLOSE_WORDS:
            return 0.0
        raw = float(word)
    return float(np.clip(float(raw), 0.0, 1.0))


def _is_valid_arm(side: str) -> None:
    if side not in ARMS:
        raise ValueError(f"unrecognized arm {side!r}")


class SessionTerminated(RuntimeError):
    """Raised when the environment backend ends the active rollout."""

    def __init__(self, reason: str = "episode_ended") -> None:
        self.reason = reason
        super().__init__(f"session terminated ({reason})")


class TrajectoryServo:
    """Executes guarded single-arm, synchronized dual-arm, and jaw-actuation motions."""

    def __init__(self, coordinator: Any) -> None:
        self._coord = coordinator
        self._baseline_margin: dict[str, float | None] = {side: None for side in ARMS}
        self._carrying: dict[str, bool] = {side: False for side in ARMS}
        self._payload_hang_m: dict[str, float] = {side: 0.0 for side in ARMS}
        self._payload_radius_m: dict[str, float] = {side: 0.0 for side in ARMS}

    def held_envelope(self, arm: str) -> tuple[float, float]:
        """Return ``(hang_m, radius_m)`` for the payload believed held by ``arm``."""
        if not self._carrying.get(arm, False):
            return 0.0, 0.0
        hang = float(self._payload_hang_m.get(arm, 0.0))
        rad = float(self._payload_radius_m.get(arm, 0.0))
        return hang, rad

    def _reset_payload(self, side: str) -> None:
        self._carrying[side] = False
        self._payload_hang_m[side] = 0.0
        self._payload_radius_m[side] = 0.0

    def _near_support_evidence(
        self,
        side: str,
        width: float,
        cmd_val: float,
        margin: float,
    ) -> dict[str, Any] | None:
        if cmd_val >= 0.15 or not math.isfinite(width) or margin >= _GRIP.empty_margin_floor:
            return None
        table_z = self._coord.support_z
        if table_z is None or not math.isfinite(float(table_z)):
            return None
        tip_z = float(self._coord.fingertip_point(side)[2])
        clearance = tip_z - float(table_z)
        if not (math.isfinite(clearance) and -0.005 <= clearance <= _GRIP.sheet_tip_gap_m):
            return None
        return {
            "state": "near_support_unverified",
            "tip_height_above_support_m": round(clearance, 4),
            "support_z": round(float(table_z), 4),
            "note": (
                "Small jaw margin near the support plane cannot rule out a flat item; "
                "confirm visually or lift gently when clear."
            ),
        }

    def holding_state(self, arm: str) -> dict[str, Any]:
        arm_st = self._coord.obs.arms[arm]
        width = float(arm_st.gripper_opening)
        cmd_val = float(arm_st.gripper_command)
        margin = max(0.0, width - cmd_val)
        base = self._baseline_margin.get(arm)
        if cmd_val >= 0.80 or margin < _GRIP.empty_margin_floor:
            verdict = "no"
        elif margin >= 0.015:
            verdict = "yes"
        elif (
            self._carrying.get(arm, False)
            and base is not None
            and _GRIP.empty_margin_floor <= base < _GRIP.thick_baseline_floor
        ):
            verdict = "thin_uncertain"
        else:
            verdict = "thin_uncertain"
        snapshot: dict[str, Any] = {
            "arm": arm,
            "commanded": round(cmd_val, 4),
            "opening": round(width, 4),
            "grip_margin": round(margin, 4),
            "holding": verdict,
            "grasp_baseline": None if base is None else round(float(base), 4),
        }
        # Surface ambiguous near-plane pinches without mutating internal carrying state.
        evidence = self._near_support_evidence(arm, width, cmd_val, margin)
        if evidence is not None:
            snapshot["holding_evidence"] = evidence
        return snapshot

    def is_carrying(self, arm: str) -> bool:
        """Return whether ``arm`` is currently marked as carrying a payload."""
        return bool(self._carrying.get(arm, False))

    def check_payload_loss(
        self,
        arm: str,
        latest_obs: Observation,
        streak: int,
    ) -> tuple[bool, int]:
        """Public wrapper for consecutive jaw-collapse drop detection."""
        return self._detect_payload_loss(arm, latest_obs, streak)

    def clear_payload(self, arm: str) -> None:
        """Clear carrying state and grasp baseline after a confirmed release or drop."""
        self._baseline_margin[arm] = None
        self._reset_payload(arm)

    def enroll_external_hold(
        self,
        arm: str,
        command: float,
        opening: float,
    ) -> dict[str, Any]:
        """Enroll a newly acquired hold or tighten the baseline without re-evicting obstacles."""
        cmd_val = float(command)
        width = float(opening)
        if not self._carrying.get(arm, False):
            return self._commit_jaw_outcome(arm, cmd_val, width)
        margin = max(0.0, width - cmd_val)
        if cmd_val < 0.80 and margin >= _GRIP.empty_margin_floor:
            prev_base = self._baseline_margin.get(arm)
            self._baseline_margin[arm] = margin if prev_base is None else max(float(prev_base), margin)
        return self.holding_state(arm)

    def sync_external_gripper_state(
        self,
        arm: str,
        command: float,
        opening: float,
    ) -> dict[str, Any]:
        """Re-anchor carrying state and baselines after an external motion loop."""
        return self._commit_jaw_outcome(arm, float(command), float(opening))

    def _detect_payload_loss(
        self,
        side: str,
        latest_obs: Observation,
        streak: int,
    ) -> tuple[bool, int]:
        if not self._carrying.get(side, False):
            return False, 0
        baseline = self._baseline_margin.get(side)
        if baseline is None or baseline < _GRIP.thick_baseline_floor:
            return False, 0
        arm_st = latest_obs.arms[side]
        margin = max(0.0, float(arm_st.gripper_opening) - float(arm_st.gripper_command))
        if margin < _GRIP.drop_margin_cap and margin < 0.35 * baseline:
            updated = streak + 1
            return updated >= _GRIP.drop_streak_limit, updated
        return False, 0

    def _commit_jaw_outcome(self, side: str, target_cmd: float, width: float) -> dict[str, Any]:
        margin = max(0.0, width - target_cmd)
        if target_cmd >= 0.80:
            self._baseline_margin[side] = None
            self._reset_payload(side)
        elif margin < _GRIP.empty_margin_floor:
            self._baseline_margin[side] = None
            self._reset_payload(side)
        else:
            self._carrying[side] = True
            self._baseline_margin[side] = margin
            gp_xyz = self._coord.grasp_point(side)
            match = self._coord.world4d.nearest_entry(gp_xyz, radius_m=0.065)
            if match is None:
                self._payload_hang_m[side] = 0.035
                self._payload_radius_m[side] = 0.020
            else:
                hang_est = float(gp_xyz[2]) - float(match.min_z)
                rad_est = max(float(match.half_extents[0]), float(match.half_extents[1]))
                self._payload_hang_m[side] = float(np.clip(hang_est, 0.015, 0.14))
                self._payload_radius_m[side] = float(np.clip(rad_est, 0.012, 0.08))
            self._coord.world4d.remove_near(gp_xyz, radius_m=0.055)
        state = self.holding_state(side)
        summary: dict[str, Any] = {
            "commanded": round(target_cmd, 4),
            "width": round(width, 4),
            "opening": round(width, 4),
            "grip_margin": round(margin, 4),
            "holding": state["holding"],
        }
        if "holding_evidence" in state:
            summary["holding_evidence"] = state["holding_evidence"]
        return summary

    def _drive_jaws(
        self,
        goal_cmds: Mapping[str, float],
        *,
        settle_steps: int,
        tag: str,
    ) -> tuple[dict[str, dict[str, Any]], int, str]:
        if not goal_cmds:
            raise ValueError("missing gripper targets")
        for side in goal_cmds:
            _is_valid_arm(side)
        floor_cycles = max(2, min(int(settle_steps), 3))
        cap_cycles = max(int(settle_steps), 8)
        cur_obs = self._coord.obs
        latched = {side: self._coord.executor.hold_joints(side) for side in ARMS}
        last_open = {side: float(cur_obs.arms[side].gripper_opening) for side in goal_cmds}
        calm_count = {side: 0 for side in goal_cmds}
        elapsed = 0
        while elapsed < cap_cycles:
            frame_cmds = {
                side: ArmCommand(
                    ee_pose=None,
                    gripper=goal_cmds[side] if side in goal_cmds else cur_obs.arms[side].gripper_command,
                    joints=latched[side],
                )
                for side in ARMS
            }
            cur_obs = self._coord.executor.step(frame_cmds)
            elapsed += 1
            for side in goal_cmds:
                cur_open = float(cur_obs.arms[side].gripper_opening)
                calm_count[side] = calm_count[side] + 1 if abs(cur_open - last_open[side]) < 0.002 else 0
                last_open[side] = cur_open
            if elapsed >= floor_cycles and all(cnt >= 2 for cnt in calm_count.values()):
                break
        self._coord.note_motion(cur_obs.tick)
        outcomes = {
            side: self._commit_jaw_outcome(side, goal_cmds[side], float(cur_obs.arms[side].gripper_opening))
            for side in goal_cmds
        }
        tid = self._coord.executor.next_track_id()
        self._coord.executor.record_track(
            {"track": tid, "label": tag, "arms": list(goal_cmds), "ticks": elapsed}
        )
        return outcomes, elapsed, tid

    def set_grippers(
        self,
        values: Mapping[str, float | str],
        *,
        settle_steps: int = 4,
        label: str = "grippers",
    ) -> dict[str, Any]:
        """Command one or both grippers simultaneously until openings stabilize."""
        parsed = {str(side): _parse_jaw_target(raw) for side, raw in values.items()}
        outcomes, elapsed, tid = self._drive_jaws(parsed, settle_steps=settle_steps, tag=label)
        return {"status": "command_sent", "arms": outcomes, "ticks": elapsed, "track": tid}

    def set_gripper(
        self,
        arm: str,
        value: float | str,
        *,
        settle_steps: int = 4,
        label: str = "gripper",
    ) -> dict[str, Any]:
        """Command a single gripper until jaw displacement settles."""
        _is_valid_arm(arm)
        val = _parse_jaw_target(value)
        outcomes, elapsed, tid = self._drive_jaws({arm: val}, settle_steps=settle_steps, tag=label)
        merged = {"status": "command_sent", "arm": arm, "ticks": elapsed, "track": tid}
        merged.update(outcomes[arm])
        return merged

    @staticmethod
    def _select_motion_tuning(
        *,
        has_payload: bool,
        step_m: float | None,
        precision: bool,
        slow_mode: bool,
        allow_contact: bool,
        min_clearance_m: float | None,
    ) -> tuple[float, bool, float, float, dict[str, float]]:
        fast_flag = False
        if step_m is not None:
            stride = float(np.clip(float(step_m), 0.004, 0.080))
            fast_flag = stride >= 0.032
        elif slow_mode:
            stride = 0.010
        elif precision:
            stride = 0.014
        elif has_payload:
            stride = 0.016
        else:
            stride = 0.028
        fine = precision or slow_mode
        tol_p = _SERVO.fine_pos_tol_m if fine else _SERVO.pos_tol_m
        tol_r = _SERVO.fine_rot_tol_rad if fine else _SERVO.rot_tol_rad
        if min_clearance_m is not None:
            clearance_opt = {"min_clearance_m": float(min_clearance_m)}
        elif allow_contact and slow_mode:
            # Match tight contact clearance used by slow bimanual transfers.
            clearance_opt = {"min_clearance_m": 0.002}
        else:
            clearance_opt = {}
        return stride, fast_flag, tol_p, tol_r, clearance_opt

    def _choose_wrist_orientation(
        self,
        arm: str,
        goal: Pose,
        q_start: np.ndarray,
        *,
        carrying: bool,
        final: bool,
        allow_yaw_flip: bool,
    ) -> Pose:
        if not allow_yaw_flip or carrying or final:
            return goal
        rot_mat = goal.rotation()
        if float(rot_mat[2, 0]) > -0.90:
            return goal
        ik_runner = self._coord.planner.solve_ik
        q_base, _, _ = ik_runner(arm, goal, seed=q_start)
        mirrored = Pose.from_rot_pos(rot_mat @ rot_x(180.0), goal.position)
        q_alt, _, _ = ik_runner(arm, mirrored, seed=q_start)
        if q_alt is None:
            return goal
        if q_base is None:
            return mirrored
        alt_cost = float(np.linalg.norm(q_alt - q_start)) + 0.35
        base_cost = float(np.linalg.norm(q_base - q_start))
        return mirrored if alt_cost < base_cost else goal

    def _try_arch_bypass(
        self,
        arm: str,
        q_start: np.ndarray,
        q_idle: np.ndarray,
        cur_flange: Pose,
        goal_flange: Pose,
        *,
        stride: float,
        hang_m: float,
        radius_m: float,
        clearance_opt: dict[str, float],
    ) -> list[np.ndarray] | None:
        planner = self._coord.planner
        cur_tcp = self._coord.grasp_point(arm)
        dst_tcp = planner.model.grasp_pose_from_flange(goal_flange).position
        safe_z = self._coord.world4d.required_transit_z(
            cur_tcp, dst_tcp, held_hang_m=hang_m, held_radius_m=radius_m
        )
        if safe_z is None:
            return None
        lift_z = max(0.0, safe_z - min(float(cur_tcp[2]), float(dst_tcp[2])))
        apex_z = float(cur_flange.position[2]) + lift_z
        wp_lift = Pose(
            np.array([cur_flange.position[0], cur_flange.position[1], apex_z]),
            cur_flange.quaternion,
        )
        wp_hover = Pose(
            np.array([goal_flange.position[0], goal_flange.position[1], max(float(goal_flange.position[2]), apex_z)]),
            goal_flange.quaternion,
        )
        combined: list[np.ndarray] = []
        seed = q_start
        for seg_goal in (wp_lift, wp_hover, goal_flange):
            leg = planner.plan(
                arm, seed, seg_goal, path="auto", other_joints=q_idle, step_m=stride, **clearance_opt
            )
            if not leg.ok or not leg.waypoints:
                return None
            combined.extend(leg.waypoints)
            seed = leg.waypoints[-1]
        return combined

    def _try_decel_segments(
        self,
        arm: str,
        q_start: np.ndarray,
        q_idle: np.ndarray,
        cur_flange: Pose,
        goal_flange: Pose,
        *,
        mode: str,
        carrying: bool,
        clearance_opt: dict[str, float],
    ) -> list[np.ndarray] | None:
        span = float(np.linalg.norm(goal_flange.position - cur_flange.position))
        if span <= 0.085 or mode not in ("auto", "line"):
            return None
        planner = self._coord.planner
        split_t = max(0.0, 1.0 - 0.055 / span)
        knee = cur_flange.interpolate(goal_flange, split_t)
        fast_stride = 0.016 if carrying else 0.028
        first = planner.plan(arm, q_start, knee, path=mode, other_joints=q_idle, step_m=fast_stride, **clearance_opt)
        if not first.ok or not first.waypoints:
            return None
        tail = planner.plan(
            arm, first.waypoints[-1], goal_flange, path="line", other_joints=q_idle, step_m=0.010, **clearance_opt
        )
        if not tail.ok or not tail.waypoints:
            return None
        return list(first.waypoints) + list(tail.waypoints)

    def _construct_single_plan(
        self,
        arm: str,
        q_start: np.ndarray,
        q_idle: np.ndarray,
        cur_flange: Pose,
        goal_flange: Pose,
        *,
        mode: str,
        stride: float,
        carrying: bool,
        slow_mode: bool,
        explicit_step: bool,
        avoid_obstacles: bool,
        hang_m: float,
        radius_m: float,
        clearance_opt: dict[str, float],
    ) -> tuple[bool, list[np.ndarray], str, dict[str, Any]]:
        if avoid_obstacles and mode != "line":
            arch = self._try_arch_bypass(
                arm,
                q_start,
                q_idle,
                cur_flange,
                goal_flange,
                stride=stride,
                hang_m=hang_m,
                radius_m=radius_m,
                clearance_opt=clearance_opt,
            )
            if arch is not None:
                return True, arch, "arch_clear", {}
        if slow_mode and not explicit_step:
            decel = self._try_decel_segments(
                arm,
                q_start,
                q_idle,
                cur_flange,
                goal_flange,
                mode=mode,
                carrying=carrying,
                clearance_opt=clearance_opt,
            )
            if decel is not None:
                return True, decel, f"{mode}_decel", {}
        direct = self._coord.planner.plan(
            arm, q_start, goal_flange, path=mode, other_joints=q_idle, step_m=stride, **clearance_opt
        )
        if not direct.ok:
            failure = {
                "status": "path_blocked",
                "arm": arm,
                "reason": direct.reason,
                "reachable": direct.reachable,
                "requested_pose": goal_flange.as_list(),
                "ticks": 0,
            }
            return False, [], mode, failure
        return True, list(direct.waypoints), direct.path_kind, {}

    def _run_single_loop(
        self,
        arm: str,
        nodes: list[np.ndarray],
        q_idle: np.ndarray,
        goal_flange: Pose,
        start_tcp: np.ndarray,
        *,
        tol_p: float,
        tol_r: float,
        settle_cap: int,
        fast_flag: bool,
        allow_contact: bool,
        guard_drop: bool,
    ) -> tuple[Observation, int, str, float]:
        cur_obs = self._coord.obs
        if not nodes:
            return cur_obs, 0, "tracking_reached", 0.0
        final_idx = len(nodes) - 1
        budget = max(len(nodes) * 2 + settle_cap + 8, 24)
        stall_cap = _SERVO.stall_ticks + (2 if allow_contact else 0)
        cursor = 0
        node_age = 0
        stalls = 0
        drop_count = 0
        last_lag: float | None = None
        tail_errs: list[tuple[float, float]] = []
        last_tcp = start_tcp.copy()
        max_disp_m = 0.0
        verdict = "tracking_reached"
        ticks = 0
        settle_goal = (
            max(1, settle_cap)
            if fast_flag
            else (max(settle_cap, 8) if allow_contact else max(1, settle_cap))
        )

        while ticks < budget:
            cmd_q = nodes[cursor]
            batch = {
                side: ArmCommand(
                    ee_pose=None,
                    gripper=cur_obs.arms[side].gripper_command,
                    joints=cmd_q if side == arm else q_idle,
                )
                for side in ARMS
            }
            cur_obs = self._coord.executor.step(batch)
            ticks += 1
            self._coord.note_motion(cur_obs.tick)
            tcp_now = self._coord.grasp_point(arm)
            max_disp_m = max(max_disp_m, float(np.linalg.norm(tcp_now - last_tcp)))
            last_tcp = tcp_now

            if guard_drop:
                lost, drop_count = self._detect_payload_loss(arm, cur_obs, drop_count)
                if lost:
                    self._reset_payload(arm)
                    verdict = "dropped"
                    break

            pos_err, rot_err = cur_obs.arms[arm].ee_pose.errors_to(goal_flange)
            joint_lag = float(np.max(np.abs(cur_obs.arms[arm].joints - cmd_q)))
            if cursor < final_idx:
                skip_ahead = (
                    joint_lag <= _SERVO.node_reach_rad
                    or (fast_flag and allow_contact)
                    or (allow_contact and node_age >= 1)
                )
                if skip_ahead:
                    cursor += 1
                    node_age = 0
                    stalls = 0
                    last_lag = None
                else:
                    node_age += 1
                    made_gain = last_lag is not None and (last_lag - joint_lag) >= _SERVO.min_progress_rad
                    stalls = 0 if (made_gain and node_age <= _SERVO.node_tick_cap) else stalls + 1
                    if stalls >= stall_cap:
                        verdict = "blocked"
                        break
                    last_lag = joint_lag
                continue

            tail_errs.append((pos_err, rot_err))
            if pos_err <= tol_p and rot_err <= tol_r:
                verdict = "tracking_reached"
                break
            if len(tail_errs) >= settle_goal:
                if allow_contact and (pos_err > 0.015 or rot_err > 0.15):
                    verdict = "contact_stopped"
                break
            if len(tail_errs) > _SERVO.tail_window:
                ref_p, ref_r = tail_errs[-_SERVO.tail_window - 1]
                stalled_tail = (
                    (ref_p - pos_err) < _SERVO.tail_pos_delta_m
                    and (ref_r - rot_err) < _SERVO.tail_rot_delta_rad
                )
                if stalled_tail:
                    if pos_err > 0.015 or rot_err > 0.15:
                        verdict = "contact_stopped" if allow_contact else "blocked"
                    else:
                        verdict = "tracking_reached"
                    break

        return cur_obs, ticks, verdict, max_disp_m

    def _format_single_outcome(
        self,
        *,
        arm: str,
        idle_arm: str,
        idle_origin: np.ndarray,
        start_tcp: np.ndarray,
        goal_flange: Pose,
        end_obs: Observation,
        verdict: str,
        path_kind: str,
        n_nodes: int,
        ticks: int,
        max_disp_m: float,
        allow_contact: bool,
        sweep_report: dict[str, Any],
        label: str,
    ) -> dict[str, Any]:
        err_p, err_r = end_obs.arms[arm].ee_pose.errors_to(goal_flange)
        if verdict == "tracking_reached" and (err_p > 0.025 or err_r > 0.25):
            verdict = "contact_stopped" if allow_contact else "blocked"
        if verdict == "blocked":
            self._coord.executor.sync_hold_joints(arm, end_obs.arms[arm].joints)

        tcp_end = self._coord.grasp_point(arm)
        tcp_goal = self._coord.planner.model.grasp_pose_from_flange(goal_flange).position
        lag_vec = tcp_goal - tcp_end
        lag_mag_mm, lag_xyz_mm, axis_label = _summarize_lag(lag_vec)
        stroke_vec = tcp_goal - start_tcp
        stroke_len = float(np.linalg.norm(stroke_vec))
        perp_mm = 0.0
        if stroke_len > 1e-4:
            dir_u = stroke_vec / stroke_len
            off_axis = lag_vec - float(np.dot(lag_vec, dir_u)) * dir_u
            perp_mm = round(float(np.linalg.norm(off_axis)) * 1000.0, 2)
        idle_drift_mm = round(
            float(np.linalg.norm(end_obs.arms[idle_arm].ee_pose.position - idle_origin)) * 1000.0, 2
        )
        tid = self._coord.executor.next_track_id()
        self._coord.executor.record_track(
            {"track": tid, "label": label, "arms": [arm], "ticks": ticks, "status": verdict}
        )
        rate_hz = float(getattr(self._coord.profile, "control_hz", 25.0))
        payload: dict[str, Any] = {
            "status": verdict,
            "arm": arm,
            "path": path_kind,
            "ticks": ticks,
            "planned_actions": n_nodes,
            "position_error_mm": round(err_p * 1000.0, 2),
            "rotation_error_deg": round(math.degrees(err_r), 2),
            "lag_mm": lag_mag_mm,
            "lag_vector_mm": lag_xyz_mm,
            "resistance_axis": axis_label,
            "reached_xyz": [round(float(v), 4) for v in end_obs.arms[arm].ee_pose.position],
            "grasp_xyz": [round(float(v), 4) for v in tcp_end],
            "peak_speed_mps": round(max_disp_m * rate_hz, 3),
            "track": tid,
        }
        if verdict in ("contact_stopped", "blocked"):
            payload["travel_mm"] = round(float(np.linalg.norm(tcp_end - start_tcp)) * 1000.0, 2)
            payload["commanded_distance_mm"] = round(stroke_len * 1000.0, 2)
            payload["lateral_deflection_mm"] = perp_mm
        if idle_drift_mm >= 8.0:
            payload["other_arm_disturbed_mm"] = idle_drift_mm
        if not sweep_report["clear"]:
            payload["obstacle_warnings"] = sweep_report["conflicts"]
        return payload

    def move_to(
        self,
        arm: str,
        target_flange: Pose,
        *,
        path: str = "auto",
        final: bool = False,
        guard_drop: bool = True,
        avoid_obstacles: bool = True,
        label: str = "move_to",
        step_m: float | None = None,
        settle_ticks: int = _SERVO.default_settle,
        precision: bool = False,
        slow_mode: bool = False,
        allow_contact: bool = False,
        allow_yaw_flip: bool = True,
        min_clearance_m: float | None = None,
    ) -> dict[str, Any]:
        """Plan and execute a guarded single-arm motion toward ``target_flange``."""
        _is_valid_arm(arm)
        _ = final
        req_mode = str(path).lower()
        mode = "line" if req_mode == "linear" else req_mode
        idle_arm = "right" if arm == "left" else "left"
        start_obs = self._coord.obs
        q_start = start_obs.arms[arm].joints.copy()
        start_tcp = self._coord.grasp_point(arm).copy()
        q_idle = self._coord.executor.hold_joints(idle_arm)
        idle_origin = start_obs.arms[idle_arm].ee_pose.position.copy()

        carrying = float(start_obs.arms[arm].gripper_command) < 0.50 and self._carrying.get(arm, False)
        hang_m, rad_m = self.held_envelope(arm)
        stride, fast_flag, tol_p, tol_r, clearance_opt = self._select_motion_tuning(
            has_payload=carrying,
            step_m=step_m,
            precision=precision,
            slow_mode=slow_mode,
            allow_contact=allow_contact,
            min_clearance_m=min_clearance_m,
        )
        goal_flange = self._choose_wrist_orientation(
            arm,
            target_flange,
            q_start,
            carrying=carrying,
            final=final,
            allow_yaw_flip=allow_yaw_flip,
        )
        ok, nodes, kind_used, err_payload = self._construct_single_plan(
            arm,
            q_start,
            q_idle,
            start_obs.arms[arm].ee_pose,
            goal_flange,
            mode=mode,
            stride=stride,
            carrying=carrying,
            slow_mode=slow_mode,
            explicit_step=(step_m is not None),
            avoid_obstacles=avoid_obstacles,
            hang_m=hang_m,
            radius_m=rad_m,
            clearance_opt=clearance_opt,
        )
        if not ok:
            return err_payload

        planner = self._coord.planner
        swept_pts = [planner.model.grasp_pose_from_flange(planner.fk(arm, cfg)).position for cfg in nodes]
        sweep_report = self._coord.world4d.check_swept_path(
            swept_pts, held_hang_m=hang_m, held_radius_m=rad_m
        )
        end_obs, ticks, verdict, max_disp_m = self._run_single_loop(
            arm,
            nodes,
            q_idle,
            goal_flange,
            start_tcp,
            tol_p=tol_p,
            tol_r=tol_r,
            settle_cap=max(0, int(settle_ticks)),
            fast_flag=fast_flag,
            allow_contact=allow_contact,
            guard_drop=guard_drop,
        )
        return self._format_single_outcome(
            arm=arm,
            idle_arm=idle_arm,
            idle_origin=idle_origin,
            start_tcp=start_tcp,
            goal_flange=goal_flange,
            end_obs=end_obs,
            verdict=verdict,
            path_kind=kind_used,
            n_nodes=len(nodes),
            ticks=ticks,
            max_disp_m=max_disp_m,
            allow_contact=allow_contact,
            sweep_report=sweep_report,
            label=label,
        )

    def _run_dual_loop(
        self,
        synced: Mapping[str, list[np.ndarray]],
        targets: Mapping[str, Pose],
        *,
        allow_contact: bool,
        settle_cap: int,
        guard_drop: bool = True,
    ) -> tuple[Observation, int, str, set[str]]:
        cur_obs = self._coord.obs
        n_nodes = len(synced["left"])
        if n_nodes == 0:
            return cur_obs, 0, "tracking_reached", set()
        budget = max(n_nodes * 2 + settle_cap + 8, 24)
        final_idx = n_nodes - 1
        cursor = 0
        node_age = 0
        stalls = 0
        drop_counts = {side: 0 for side in ARMS}
        dropped_arms: set[str] = set()
        last_lag: float | None = None
        tail_count = 0
        ticks = 0
        verdict = "tracking_reached"

        while ticks < budget:
            batch = {
                side: ArmCommand(ee_pose=None, gripper=cur_obs.arms[side].gripper_command, joints=synced[side][cursor])
                for side in ARMS
            }
            cur_obs = self._coord.executor.step(batch)
            ticks += 1
            self._coord.note_motion(cur_obs.tick)
            if guard_drop:
                for side in targets:
                    lost, drop_counts[side] = self._detect_payload_loss(side, cur_obs, drop_counts[side])
                    if lost:
                        self.clear_payload(side)
                        dropped_arms.add(side)
                if dropped_arms:
                    for side in ARMS:
                        self._coord.executor.sync_hold_joints(side, cur_obs.arms[side].joints)
                    verdict = "dropped"
                    break
            joint_lag = max(float(np.max(np.abs(cur_obs.arms[side].joints - synced[side][cursor]))) for side in ARMS)
            if cursor < final_idx:
                if joint_lag <= _SERVO.node_reach_rad or (allow_contact and node_age >= 1):
                    cursor += 1
                    node_age = 0
                    stalls = 0
                    last_lag = None
                else:
                    node_age += 1
                    made_gain = last_lag is not None and (last_lag - joint_lag) >= _SERVO.min_progress_rad
                    stalls = 0 if (made_gain and node_age <= _SERVO.node_tick_cap) else stalls + 1
                    if stalls >= _SERVO.stall_ticks:
                        verdict = "contact_stopped" if allow_contact else "blocked"
                        break
                    last_lag = joint_lag
                continue
            tail_count += 1
            all_settled = all(
                (errs := cur_obs.arms[side].ee_pose.errors_to(goal))[0] <= _SERVO.pos_tol_m
                and errs[1] <= _SERVO.rot_tol_rad
                for side, goal in targets.items()
            )
            if all_settled or tail_count >= max(1, settle_cap):
                break
        return cur_obs, ticks, verdict, dropped_arms

    def _format_dual_outcome(
        self,
        end_obs: Observation,
        targets: Mapping[str, Pose],
        *,
        initial_status: str,
        allow_contact: bool,
        ticks: int,
        label: str,
        dropped_arms: set[str] | None = None,
    ) -> dict[str, Any]:
        overall = initial_status
        dropped = dropped_arms or set()
        arm_reports: dict[str, Any] = {}
        to_tcp = self._coord.planner.model.grasp_pose_from_flange
        for side, goal in targets.items():
            cur_pose = end_obs.arms[side].ee_pose
            err_p, err_r = cur_pose.errors_to(goal)
            actual_tcp = to_tcp(cur_pose).position
            goal_tcp = to_tcp(goal).position
            lag_mm, lag_xyz_mm, axis_label = _summarize_lag(goal_tcp - actual_tcp)
            if side in dropped or initial_status == "dropped":
                side_status = "dropped" if side in dropped else "aborted"
                overall = "dropped"
            elif err_p <= 0.025 and err_r <= 0.25:
                side_status = "tracking_reached"
            else:
                side_status = "contact_stopped" if allow_contact else "blocked"
                overall = side_status
                if side_status == "blocked":
                    self._coord.executor.sync_hold_joints(side, end_obs.arms[side].joints)
            arm_reports[side] = {
                "status": side_status,
                "position_error_mm": round(err_p * 1000.0, 2),
                "rotation_error_deg": round(math.degrees(err_r), 2),
                "reached_xyz": [round(float(v), 4) for v in cur_pose.position],
                "grasp_xyz": [round(float(v), 4) for v in actual_tcp],
                "lag_mm": lag_mm,
                "lag_vector_mm": lag_xyz_mm,
                "resistance_axis": axis_label,
            }
        tid = self._coord.executor.next_track_id()
        self._coord.executor.record_track(
            {"track": tid, "label": label, "arms": list(targets), "ticks": ticks, "status": overall}
        )
        return {"status": overall, "ticks": ticks, "arms": arm_reports, "track": tid}

    def move_dual_arms(
        self,
        targets: Mapping[str, Pose],
        *,
        paths: Mapping[str, str] | None = None,
        step_m: Mapping[str, float] | None = None,
        final: bool = False,
        allow_contact: bool = False,
        guard_drop: bool = True,
        label: str = "move_dual_arms",
        settle_ticks: int = _SERVO.default_settle,
    ) -> dict[str, Any]:
        """Plan collision-checked coordinated dual-arm motion and execute until settled."""
        _ = final
        start_obs = self._coord.obs
        q_init = {side: start_obs.arms[side].joints.copy() for side in ARMS}
        requested = step_m or {}
        per_arm_step = {
            side: (
                float(np.clip(float(requested[side]), 0.004, 0.080))
                if requested.get(side) is not None
                else 0.028
            )
            for side in targets
        }
        ok, synced, why, clearance = self._coord.planner.plan_bimanual(
            q_init, targets, paths=paths, step_m=per_arm_step
        )
        if not ok:
            return {
                "status": "path_blocked",
                "reason": why,
                "min_clearance_m": None if not math.isfinite(clearance) else round(clearance, 4),
                "ticks": 0,
            }
        end_obs, ticks, verdict, dropped_arms = self._run_dual_loop(
            synced,
            targets,
            allow_contact=allow_contact,
            settle_cap=max(0, int(settle_ticks)),
            guard_drop=guard_drop,
        )
        return self._format_dual_outcome(
            end_obs,
            targets,
            initial_status=verdict,
            allow_contact=allow_contact,
            ticks=ticks,
            label=label,
            dropped_arms=dropped_arms,
        )


class Executor:
    """Dispatches single-tick joint commands while latching arm targets against sag."""

    def __init__(self, backend: EnvInterface) -> None:
        self.backend = backend
        self.episode_over: bool = False
        self.end_reason: str | None = None
        self.tracks: list[dict[str, Any]] = []
        self._seq: int = 0
        self._latched: dict[str, np.ndarray] = {
            side: np.asarray(arm_st.joints, dtype=np.float64).copy()
            for side, arm_st in backend.observe().arms.items()
        }

    @property
    def obs(self) -> Observation:
        return self.backend.observe()

    def hold_joints(self, arm: str) -> np.ndarray:
        """Return a detached copy of the current latched joint setpoint for ``arm``."""
        saved = self._latched.get(arm)
        if saved is None:
            saved = np.asarray(self.obs.arms[arm].joints, dtype=np.float64).copy()
            self._latched[arm] = saved
        return saved.copy()

    def sync_hold_joints(self, arm: str, joints: np.ndarray | None = None) -> None:
        """Overwrite the latched joint target after contact or an external halt."""
        raw = self.obs.arms[arm].joints if joints is None else joints
        self._latched[arm] = np.asarray(raw, dtype=np.float64).copy()

    def next_track_id(self) -> str:
        self._seq += 1
        return f"t{self._seq}"

    def step(self, commands: Mapping[str, ArmCommand]) -> Observation:
        if self.episode_over:
            raise SessionTerminated("episode_ended")
        for side, cmd in commands.items():
            if cmd.joints is not None:
                self._latched[side] = np.asarray(cmd.joints, dtype=np.float64).copy()
        reply = self.backend.step(commands)
        if reply.episode_over:
            self.episode_over = True
            self.end_reason = "episode_ended"
            raise SessionTerminated("episode_ended")
        return reply.observation

    def hold_step(
        self,
        *,
        ticks: int = 1,
        gripper_override: Mapping[str, float] | None = None,
    ) -> Observation:
        """Keep all latched joint targets steady for ``ticks`` control cycles."""
        cycles = max(0, int(ticks))
        latest = self.obs
        frozen = {side: self.hold_joints(side) for side in latest.arms}
        for _ in range(cycles):
            batch = {
                side: ArmCommand(
                    ee_pose=None,
                    gripper=float(
                        arm_st.gripper_command
                        if gripper_override is None
                        else gripper_override.get(side, arm_st.gripper_command)
                    ),
                    joints=frozen[side],
                )
                for side, arm_st in latest.arms.items()
            }
            latest = self.step(batch)
        return latest

    def record_track(self, entry: dict[str, Any]) -> None:
        self.tracks.append(entry)
