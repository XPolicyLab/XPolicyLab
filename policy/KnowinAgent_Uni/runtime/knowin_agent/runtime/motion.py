"""Closed-loop motion controller with waypoint-gated tracking and calibrated thin-object retention.

Key first-principles control guarantees:
1. Closed-loop waypoint gating: advances to the next planned joint waypoint only once the arm
   actually tracks the active waypoint within ``ARRIVE_WAYPOINT_RAD``, with derivative-aware
   lag monitoring so heavy/large wrist rotations are never falsely aborted mid-turn.
2. Closed-loop terminal convergence settling: holds the terminal joint pose up to
   ``MAX_SETTLE_TICKS`` until position/rotation error meets tolerance (stopping immediately upon
   convergence or on genuine multi-tick zero-progress contact).
3. Dynamic gripper settling + accurate empty-jaw floor: steps until fingers physically stop
   moving; reports ``holding='no'`` whenever ``opening < EMPTY_OPENING_FLOOR`` (never mistaking
   0.000 empty air for a confirmed grasp or triggering rigid-object downward release probes on
   thin sheets), emits an observation-only ``holding_evidence='near_support_unverified'`` cue when
   fully closed near the support plane, while keeping thin grasps (``0.004..0.040``) immune to
   false ``'dropped'`` interruptions.
4. Structured status dicts for all non-fatal outcomes (never raises uncaught ValueError on
   ``path_blocked``).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np

from knowin_agent.backends.base import ArmCommand, Observation
from knowin_agent.backends.robodojo.kinematics import unwrap_physx_joints
from knowin_agent.core.se3 import Pose, rot_x
from knowin_agent.robot_model.arx_x5 import ARMS, LOWER_LIMITS, UPPER_LIMITS

CONVERGE_POS_M = 0.0035
CONVERGE_ROT_RAD = 0.025
PRECISION_POS_M = 0.0025
PRECISION_ROT_RAD = 0.020
ARRIVE_WAYPOINT_RAD = 0.14
STALL_MIN_PROGRESS_RAD = 0.015
STALL_CONSECUTIVE_TICKS = 4
MAX_WAYPOINT_TICKS = 10
MAX_SETTLE_TICKS = 12
TERMINAL_STALL_WINDOW = 4
TERMINAL_PROGRESS_POS_M = 0.0012
TERMINAL_PROGRESS_ROT_RAD = 0.010

EMPTY_OPENING_FLOOR = 0.004
THICK_GRASP_THRESHOLD = 0.040
COLLAPSED_OPENING_THRESHOLD = 0.006
DROP_CONSECUTIVE_TICKS = 2
CARRYING_CONTACT_LAG_CAP_RAD = 0.24
# Fingertip height above the support surface within which fully closed jaws may be pinching a sheet whose
# thickness is below EMPTY_OPENING_FLOOR.
SHEET_PINCH_TIP_GAP_M = 0.008


class MotionController:
    """Executes planned single-arm and synchronized dual-arm motions with closed-loop guards."""

    def __init__(self, runtime: Any) -> None:
        self.rt = runtime
        self._grasp_baseline: dict[str, Optional[float]] = {a: None for a in ARMS}
        self._holding_intent: dict[str, bool] = {a: False for a in ARMS}
        self._held_hang_m: dict[str, float] = {a: 0.0 for a in ARMS}
        self._held_radius_m: dict[str, float] = {a: 0.0 for a in ARMS}

    def held_envelope(self, arm: str) -> tuple[float, float]:
        """Return estimated ``(hang_below_grasp_m, lateral_radius_m)`` of the object held by ``arm``."""
        if not self._holding_intent.get(arm, False):
            return 0.0, 0.0
        return float(self._held_hang_m.get(arm, 0.0)), float(self._held_radius_m.get(arm, 0.0))

    @staticmethod
    def _classify_resistance(lag_vec_m: np.ndarray) -> tuple[float, list[float], str]:
        """Decompose ``target_grasp - actual_grasp`` into physical lag magnitude & dominant resistance axis."""
        vec = np.asarray(lag_vec_m, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(vec))
        vec_mm = [round(float(v) * 1000.0, 2) for v in vec]
        lag_mm = round(norm * 1000.0, 2)
        if norm < 0.006:
            return lag_mm, vec_mm, "none"
        # target_z < actual_z (vec[2] < 0) means arm was held up from below by a surface/rim.
        if -vec[2] >= 0.50 * norm:
            return lag_mm, vec_mm, "z_from_below"
        if vec[2] >= 0.50 * norm:
            return lag_mm, vec_mm, "z_from_above"
        return lag_mm, vec_mm, "lateral"

    def holding_state(self, arm: str) -> dict[str, Any]:
        st = self.rt.obs.arms[arm]
        opening = float(st.gripper_opening)
        cmd = float(st.gripper_command)
        # True physical clamping force in a PD gripper scales with compression margin (opening - cmd).
        # Zero margin (opening == cmd) means jaws reached setpoint unimpeded on empty air, even for partial closes.
        margin = max(0.0, opening - cmd)
        intent = self._holding_intent.get(arm, False)
        # cmd >= 0.80 is our own "release intent" band (SDK opens with 1.0, closes with 0.0); 0.015 is ~4x the
        # empty-jaw tracking floor, i.e. jaws visibly stopped by an object rather than PD steady-state error.
        if cmd >= 0.80 or margin < EMPTY_OPENING_FLOOR:
            holding = "no"
        elif margin >= 0.015:
            holding = "yes"
        elif intent and self._grasp_baseline.get(arm) is not None and EMPTY_OPENING_FLOOR <= self._grasp_baseline[arm] < THICK_GRASP_THRESHOLD:
            # Thin object gripped cleanly above empty jaw stop: avoid false empty reporting.
            holding = "thin_uncertain"
        else:
            holding = "thin_uncertain" if margin >= EMPTY_OPENING_FLOOR else "no"
        state: dict[str, Any] = {
            "arm": arm,
            "commanded": round(cmd, 4),
            "opening": round(opening, 4),
            "grip_margin": round(margin, 4),
            "holding": holding,
            "grasp_baseline": None if self._grasp_baseline.get(arm) is None else round(float(self._grasp_baseline[arm]), 4),
        }
        # Observation-only cue: near a support plane, jaw width alone cannot distinguish an empty close
        # from pinching a thin flexible object. Recomputed live from measured fingertip pose so lifting
        # clears it automatically, and never promoted to holding/intent so rigid-body probes stay clean.
        if cmd < 0.15 and math.isfinite(opening) and margin < EMPTY_OPENING_FLOOR:
            sup_z = self.rt.support_z
            if sup_z is not None and math.isfinite(float(sup_z)):
                tip_z = float(self.rt.fingertip_point(arm)[2])
                height = tip_z - float(sup_z)
                if math.isfinite(height) and -0.005 <= height <= SHEET_PINCH_TIP_GAP_M:
                    state["holding_evidence"] = {
                        "state": "near_support_unverified",
                        "tip_height_above_support_m": round(height, 4),
                        "support_z": round(float(sup_z), 4),
                        "note": (
                            "Negligible jaw margin near support does not confirm a grasp or an empty close. "
                            "Inspect live views; if clearance permits, a small controlled lift can test retention."
                        ),
                    }
        return state

    def _sync_stale_holding_intent(self, arm: str, obs: Observation) -> None:
        """Clear stale holding intent if a thick grasp already collapsed to empty air before motion starts."""
        if not self._holding_intent.get(arm, False):
            return
        baseline = self._grasp_baseline.get(arm)
        if baseline is None or baseline < THICK_GRASP_THRESHOLD:
            return
        st = obs.arms[arm]
        cur_margin = max(0.0, float(st.gripper_opening) - float(st.gripper_command))
        if cur_margin < EMPTY_OPENING_FLOOR:
            self._holding_intent[arm] = False
            self._grasp_baseline[arm] = None
            self._held_hang_m[arm] = 0.0
            self._held_radius_m[arm] = 0.0

    def _check_drop(self, arm: str, obs: Observation, drop_streak: int) -> tuple[bool, int]:
        """Calibrated drop detector based on jaw compression margin (accurate at any commanded width)."""
        if not self._holding_intent.get(arm, False):
            return False, 0
        baseline = self._grasp_baseline.get(arm)
        if baseline is None or baseline < THICK_GRASP_THRESHOLD:
            return False, 0
        st = obs.arms[arm]
        cur_margin = max(0.0, float(st.gripper_opening) - float(st.gripper_command))
        if cur_margin < COLLAPSED_OPENING_THRESHOLD and cur_margin < 0.35 * baseline:
            drop_streak += 1
            return drop_streak >= DROP_CONSECUTIVE_TICKS, drop_streak
        return False, 0

    @staticmethod
    def _normalize_gripper_value(value: Any) -> float:
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("open", "opened", "release"):
                return 1.0
            if norm in ("close", "closed", "grasp", "pinch"):
                return 0.0
            return float(np.clip(float(norm), 0.0, 1.0))
        return float(np.clip(float(value), 0.0, 1.0))

    def _update_gripper_post_state(self, arm: str, cmd_val: float, opening: float) -> dict[str, Any]:
        margin = max(0.0, opening - cmd_val)
        if cmd_val < 0.80:
            caught = margin >= EMPTY_OPENING_FLOOR
            self._holding_intent[arm] = caught
            self._grasp_baseline[arm] = margin if caught else None
            if caught:
                gp = self.rt.grasp_point(arm)
                sup_z = self.rt.support_z
                table_hang = (
                    float(np.clip(float(gp[2]) - float(sup_z) + 0.008, 0.035, 0.12))
                    if (sup_z is not None and -0.005 <= float(gp[2]) - float(sup_z) <= 0.115)
                    else 0.035
                )
                entry = self.rt.ledger.nearest_entry(gp, radius_m=0.065)
                if entry is not None:
                    entry_hang = float(np.clip(float(gp[2]) - float(entry.min_z), 0.015, 0.14))
                    rad = float(np.clip(max(float(entry.half_extents[0]), float(entry.half_extents[1])), 0.012, 0.08))
                    self._held_hang_m[arm] = max(entry_hang, table_hang) if sup_z is not None else entry_hang
                    self._held_radius_m[arm] = rad
                else:
                    self._held_hang_m[arm] = table_hang
                    self._held_radius_m[arm] = 0.022
                self.rt.ledger.remove_near(gp, radius_m=0.055)
            else:
                self._held_hang_m[arm] = 0.0
                self._held_radius_m[arm] = 0.0
        else:
            self._holding_intent[arm] = False
            self._grasp_baseline[arm] = None
            self._held_hang_m[arm] = 0.0
            self._held_radius_m[arm] = 0.0
            if hasattr(self.rt, "clear_tool_point"):
                self.rt.clear_tool_point(arm)
        state = self.holding_state(arm)
        return {
            "commanded": round(cmd_val, 4),
            "width": round(opening, 4),
            "opening": round(opening, 4),
            "grip_margin": round(margin, 4),
            "holding": state["holding"],
            **({"holding_evidence": state["holding_evidence"]} if "holding_evidence" in state else {}),
        }

    def _step_grippers(
        self,
        cmd_vals: Mapping[str, float],
        *,
        settle_steps: int = 4,
        label: str = "grippers",
    ) -> tuple[dict[str, dict[str, Any]], int, str]:
        if not cmd_vals:
            raise ValueError("set_grippers requires at least one arm target")
        for arm in cmd_vals:
            if arm not in ARMS:
                raise ValueError(f"unknown arm {arm!r}")
        min_ticks = max(2, min(int(settle_steps), 3))
        max_ticks = max(int(settle_steps), 8)
        obs = self.rt.obs
        q_hold = {a: self.rt.executor.hold_joints(a) for a in ARMS}
        prev_open = {a: float(obs.arms[a].gripper_opening) for a in cmd_vals}
        still_streak = {a: 0 for a in cmd_vals}
        ticks = 0
        for step_i in range(max_ticks):
            cmds = {
                a: ArmCommand(
                    ee_pose=None,
                    gripper=(cmd_vals[a] if a in cmd_vals else obs.arms[a].gripper_command),
                    joints=q_hold[a],
                )
                for a in ARMS
            }
            obs = self.rt.executor.step(cmds)
            ticks += 1
            for a in cmd_vals:
                cur_open = float(obs.arms[a].gripper_opening)
                if abs(cur_open - prev_open[a]) < 0.002:
                    still_streak[a] += 1
                else:
                    still_streak[a] = 0
                prev_open[a] = cur_open
            if (step_i + 1) >= min_ticks and all(still_streak[a] >= 2 for a in cmd_vals):
                break
        self.rt.note_motion(obs.tick)
        per_arm = {
            a: self._update_gripper_post_state(a, cmd_vals[a], float(obs.arms[a].gripper_opening))
            for a in cmd_vals
        }
        track_id = self.rt.executor.next_track_id()
        self.rt.executor.record_track({"track": track_id, "label": label, "arms": list(cmd_vals.keys()), "ticks": ticks})
        return per_arm, ticks, track_id

    def set_grippers(
        self,
        values: Mapping[str, float | str],
        *,
        settle_steps: int = 4,
        label: str = "grippers",
    ) -> dict[str, Any]:
        """Command one or both grippers simultaneously and step until all commanded jaws rest."""
        cmd_vals = {str(a): self._normalize_gripper_value(v) for a, v in values.items()}
        per_arm, ticks, track_id = self._step_grippers(cmd_vals, settle_steps=settle_steps, label=label)
        return {
            "status": "command_sent",
            "arms": per_arm,
            "ticks": ticks,
            "track": track_id,
        }

    def set_gripper(
        self,
        arm: str,
        value: float | str,
        *,
        settle_steps: int = 4,
        label: str = "gripper",
    ) -> dict[str, Any]:
        """Command gripper and step dynamically until jaws physically come to rest."""
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        cmd_val = self._normalize_gripper_value(value)
        per_arm, ticks, track_id = self._step_grippers({arm: cmd_val}, settle_steps=settle_steps, label=label)
        return {
            "status": "command_sent",
            "arm": arm,
            **per_arm[arm],
            "ticks": ticks,
            "track": track_id,
        }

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
        step_m: Optional[float] = None,
        settle_ticks: int = MAX_SETTLE_TICKS,
        precision: bool = False,
        slow_mode: bool = False,
        allow_contact: bool = False,
        allow_yaw_flip: bool = True,
        min_clearance_m: Optional[float] = None,
    ) -> dict[str, Any]:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        path = "line" if str(path).lower() == "linear" else str(path).lower()
        other = "right" if arm == "left" else "left"
        obs = self.rt.obs
        q0 = obs.arms[arm].joints.copy()
        start_grasp = self.rt.grasp_point(arm).copy()
        q_other = self.rt.executor.hold_joints(other)
        other_start_xyz = obs.arms[other].ee_pose.position.copy()
        planner = self.rt.planner

        self._sync_stale_holding_intent(arm, obs)
        carrying = float(obs.arms[arm].gripper_command) < 0.80 and self._holding_intent.get(arm, False)
        has_bound_tool = getattr(self.rt, "_tool_offsets_flange", {}).get(arm) is not None
        held_hang_m, held_rad_m = self.held_envelope(arm)
        explicit_fast = False
        if step_m is not None:
            eff_step_m = float(np.clip(float(step_m), 0.002, 0.080))
            explicit_fast = eff_step_m >= 0.032
        elif slow_mode:
            eff_step_m = 0.010
        elif precision:
            eff_step_m = 0.014
        elif carrying:
            eff_step_m = 0.016
        else:
            eff_step_m = 0.028
        pos_tol = PRECISION_POS_M if (precision or slow_mode) else CONVERGE_POS_M
        rot_tol = PRECISION_ROT_RAD if (precision or slow_mode) else CONVERGE_ROT_RAD
        # For explicit slow, intentional close-quarters contact/handover moves (allow_contact + slow_mode
        # or min_clearance_m <= 4 mm), split the parallel jaws into physical dual-finger bars separated by
        # live gripper opening so small-object bimanual handovers are not blocked by empty air between jaws;
        # normal free-space moves retain conservative 8 mm whole-hand clearance.
        l_open = float(obs.arms["left"].gripper_opening)
        r_open = float(obs.arms["right"].gripper_opening)
        if min_clearance_m is not None:
            eff_clr = float(min_clearance_m)
            clr_kwargs: dict[str, Any] = {"min_clearance_m": eff_clr}
            if eff_clr <= 0.004:
                clr_kwargs.update({"split_jaws": True, "left_opening": l_open, "right_opening": r_open})
        elif allow_contact and slow_mode:
            clr_kwargs = {
                "min_clearance_m": 0.002,
                "split_jaws": True,
                "left_opening": l_open,
                "right_opening": r_open,
            }
        else:
            clr_kwargs = {}

        # Open parallel jaws are 180-deg symmetric about the pointing axis when vertical & empty:
        # pick the 180-deg flip if it substantially reduces wrist travel.
        eff_target = target_flange
        if allow_yaw_flip and not carrying and not has_bound_tool and not final:
            r_tgt = target_flange.rotation()
            if float(r_tgt[2, 0]) <= -0.90:
                q_direct, _, _ = planner.solve_ik(arm, target_flange, seed=q0)
                r_flip = r_tgt @ rot_x(180.0)
                pose_flip = Pose.from_rot_pos(r_flip, target_flange.position)
                q_flip, _, _ = planner.solve_ik(arm, pose_flip, seed=q0)
                if q_flip is not None and (
                    q_direct is None or float(np.linalg.norm(q_flip - q0)) + 0.35 < float(np.linalg.norm(q_direct - q0))
                ):
                    eff_target = pose_flip

        # Optional SceneLedger obstacle-clearance arch for free-space horizontal transits (including carried hang).
        waypoints: list[np.ndarray] = []
        path_used = path
        if avoid_obstacles and path != "line":
            cur_grasp = self.rt.grasp_point(arm)
            tgt_grasp = planner.model.grasp_pose_from_flange(eff_target).position
            req_z = self.rt.ledger.required_transit_z(
                cur_grasp, tgt_grasp, held_hang_m=held_hang_m, held_radius_m=held_rad_m
            )
            if req_z is not None:
                p_start = obs.arms[arm].ee_pose
                z1 = max(float(cur_grasp[2]), float(req_z))
                z2 = max(float(tgt_grasp[2]), float(req_z))
                if hasattr(self.rt, "solve_vertical_clearance_pose"):
                    via1 = self.rt.solve_vertical_clearance_pose(arm, cur_grasp[:2], z1, p_start, seed=q0)
                    seg1 = planner.plan(arm, q0, via1, path="auto", other_joints=q_other, step_m=eff_step_m, **clr_kwargs)
                    q_mid1 = seg1.waypoints[-1] if (seg1.ok and seg1.waypoints) else q0
                    via2 = self.rt.solve_vertical_clearance_pose(arm, tgt_grasp[:2], z2, eff_target, seed=q_mid1)
                else:
                    lift_delta = max(0.0, req_z - min(float(cur_grasp[2]), float(tgt_grasp[2])))
                    via1 = Pose(np.array([p_start.position[0], p_start.position[1], p_start.position[2] + lift_delta]), p_start.quaternion)
                    seg1 = planner.plan(arm, q0, via1, path="auto", other_joints=q_other, step_m=eff_step_m, **clr_kwargs)
                    via2 = Pose(np.array([eff_target.position[0], eff_target.position[1], max(eff_target.position[2], p_start.position[2] + lift_delta)]), eff_target.quaternion)
                if seg1.ok and seg1.waypoints:
                    seg2 = planner.plan(arm, seg1.waypoints[-1], via2, path="auto", other_joints=q_other, step_m=eff_step_m, **clr_kwargs)
                    if seg2.ok and seg2.waypoints:
                        seg3 = planner.plan(arm, seg2.waypoints[-1], eff_target, path="auto", other_joints=q_other, step_m=eff_step_m, **clr_kwargs)
                        if seg3.ok and seg3.waypoints:
                            waypoints = list(seg1.waypoints) + list(seg2.waypoints) + list(seg3.waypoints)
                            path_used = "arch_clear"

        if not waypoints:
            dist_to_target = float(np.linalg.norm(eff_target.position - obs.arms[arm].ee_pose.position))
            if allow_contact and step_m is not None and dist_to_target > 0.065 and eff_step_m < 0.0055:
                eff_step_m = 0.0055
            if (
                not allow_contact
                and (slow_mode or eff_step_m <= 0.010)
                and dist_to_target > 0.090
                and path in ("auto", "line")
            ):
                # Smart decelerating profile: normal transit down to final 5.0 cm, then fine precision step.
                alpha = max(0.0, 1.0 - 0.050 / dist_to_target)
                mid_pose = obs.arms[arm].ee_pose.interpolate(eff_target, alpha)
                cruise_step = 0.016 if carrying else 0.026
                seg_a = planner.plan(arm, q0, mid_pose, path=path, other_joints=q_other, step_m=cruise_step, **clr_kwargs)
                if seg_a.ok and seg_a.waypoints:
                    fine_step = eff_step_m if step_m is not None else 0.010
                    seg_b = planner.plan(
                        arm, seg_a.waypoints[-1], eff_target, path="line", other_joints=q_other, step_m=fine_step, **clr_kwargs
                    )
                    if seg_b.ok and seg_b.waypoints:
                        waypoints = list(seg_a.waypoints) + list(seg_b.waypoints)
                        path_used = f"{path}_decel"

        if not waypoints:
            plan = planner.plan(arm, q0, eff_target, path=path, other_joints=q_other, step_m=eff_step_m, **clr_kwargs)
            if not plan.ok:
                blk_out: dict[str, Any] = {
                    "status": "path_blocked",
                    "arm": arm,
                    "reason": plan.reason,
                    "reachable": plan.reachable,
                    "requested_pose": eff_target.as_list(),
                    "ticks": 0,
                }
                if not plan.reachable and hasattr(planner, "reachable_alternatives"):
                    tp_pred = (
                        self.rt.tool_point(arm, flange_pose=eff_target)
                        if has_bound_tool and hasattr(self.rt, "tool_point")
                        else None
                    )
                    alts = planner.reachable_alternatives(
                        arm, eff_target, seed=q0, pivot_world=tp_pred, max_results=3
                    )
                    if alts:
                        blk_out["reachable_alternatives"] = alts
                return blk_out
            waypoints = list(plan.waypoints)
            path_used = plan.path_kind

        # Swept-path obstacle telemetry (non-blocking warning on intentional close approaches).
        swept_pts = [planner.model.grasp_pose_from_flange(planner.fk(arm, q)).position for q in waypoints]
        clearance_check = self.rt.ledger.check_swept_path(
            swept_pts, held_hang_m=held_hang_m, held_radius_m=held_rad_m
        )

        # Keep ``final`` parameter for API compatibility; step limits are never read or enforced.
        del final

        # Closed-loop waypoint-gated execution with derivative-aware lag guard and terminal settling.
        ticks_used = 0
        drop_streak = 0
        status = "tracking_reached"
        max_settle = max(0, int(settle_ticks))
        extra_contact_ticks = 18 if (allow_contact and not explicit_fast) else 8
        max_total_ticks = max(len(waypoints) * 2 + max_settle + extra_contact_ticks, 24)
        last_idx = len(waypoints) - 1
        way = 0
        way_ticks = 0
        stall_streak = 0
        stall_limit = STALL_CONSECUTIVE_TICKS + (2 if allow_contact else 0)
        prev_lag: Optional[float] = None
        terminal_hist: list[tuple[float, float]] = []
        prev_grasp_xyz = start_grasp.copy()
        max_tick_disp_m = 0.0
        guarded_carrying = bool(guard_drop and self._holding_intent.get(arm, False))
        start_flange_z = float(obs.arms[arm].ee_pose.position[2])
        downward_guarded_place = bool(
            guarded_carrying
            and not allow_contact
            and float(eff_target.position[2]) < start_flange_z - 0.012
        )
        seat_contact_streak = 0

        if waypoints:
            while ticks_used < max_total_ticks:
                q_prev_tick = obs.arms[arm].joints.copy()
                prev_flange_z = float(obs.arms[arm].ee_pose.position[2])
                q_cmd = waypoints[way]
                cmds = {
                    a: ArmCommand(
                        ee_pose=None,
                        gripper=obs.arms[a].gripper_command,
                        joints=(q_cmd if a == arm else q_other),
                    )
                    for a in ARMS
                }
                obs = self.rt.executor.step(cmds)
                ticks_used += 1
                self.rt.note_motion(obs.tick)
                cur_grasp_xyz = self.rt.grasp_point(arm)
                step_disp = float(np.linalg.norm(cur_grasp_xyz - prev_grasp_xyz))
                if step_disp > max_tick_disp_m:
                    max_tick_disp_m = step_disp
                prev_grasp_xyz = cur_grasp_xyz

                q_after_tick = obs.arms[arm].joints
                if (
                    float(np.max(np.abs(q_after_tick - q_prev_tick))) > 1.50
                    and float(np.max(np.abs(q_after_tick - q_cmd))) > 1.50
                ):
                    status = "contact_stopped" if allow_contact else "blocked"
                    q_can, q_br = unwrap_physx_joints(q_after_tick)
                    self.rt.executor.sync_hold_joints(arm, q_br + np.clip(q_can, LOWER_LIMITS, UPPER_LIMITS))
                    break

                if guard_drop:
                    dropped, drop_streak = self._check_drop(arm, obs, drop_streak)
                    if dropped:
                        status = "dropped"
                        self._holding_intent[arm] = False
                        self._held_hang_m[arm] = 0.0
                        self._held_radius_m[arm] = 0.0
                        q_can, q_br = unwrap_physx_joints(obs.arms[arm].joints)
                        self.rt.executor.sync_hold_joints(arm, q_br + np.clip(q_can, LOWER_LIMITS, UPPER_LIMITS))
                        break

                if downward_guarded_place:
                    cur_flange_z = float(obs.arms[arm].ee_pose.position[2])
                    cmd_flange_z = float(planner.fk(arm, q_cmd).position[2])
                    if (cur_flange_z - cmd_flange_z) >= 0.0075 and (prev_flange_z - cur_flange_z) < 0.0012:
                        seat_contact_streak += 1
                        if seat_contact_streak >= 2:
                            status = "blocked"
                            break
                    else:
                        seat_contact_streak = 0

                dp, da = obs.arms[arm].ee_pose.errors_to(eff_target)
                lag = float(np.max(np.abs(obs.arms[arm].joints - q_cmd)))

                if way < last_idx:
                    # When allow_contact=True, ramp intermediate waypoints smoothly under normal spring/contact resistance,
                    # but cap joint wind-up when carrying a drop-guarded payload so rim collisions do not crush/eject it.
                    can_advance_contact = (explicit_fast and allow_contact) or (
                        allow_contact
                        and way_ticks >= 1
                        and (not guarded_carrying or lag <= CARRYING_CONTACT_LAG_CAP_RAD)
                    )
                    if seat_contact_streak == 0 and (lag <= ARRIVE_WAYPOINT_RAD or can_advance_contact):
                        way += 1
                        way_ticks = 0
                        stall_streak = 0
                        prev_lag = None
                    else:
                        way_ticks += 1
                        making_progress = prev_lag is not None and (prev_lag - lag) >= STALL_MIN_PROGRESS_RAD
                        if making_progress and way_ticks <= MAX_WAYPOINT_TICKS:
                            stall_streak = 0
                        else:
                            stall_streak += 1
                            if stall_streak >= stall_limit:
                                status = "contact_stopped" if allow_contact else "blocked"
                                break
                        prev_lag = lag
                else:
                    terminal_hist.append((dp, da))
                    if dp <= pos_tol and da <= rot_tol:
                        status = "tracking_reached"
                        break
                    eff_settle = (
                        max(max_settle, 6)
                        if (explicit_fast and allow_contact)
                        else (
                            max(1, max_settle)
                            if explicit_fast
                            else (max(max_settle, 8) if allow_contact else max(1, max_settle))
                        )
                    )
                    contact_short_pos = 0.015 if explicit_fast else 0.0075
                    contact_short_rot = 0.15 if explicit_fast else 0.12
                    stall_win = 2 if (explicit_fast and allow_contact) else TERMINAL_STALL_WINDOW
                    actively_progressing = False
                    if allow_contact and not explicit_fast:
                        if len(terminal_hist) <= stall_win:
                            actively_progressing = True
                        else:
                            old_dp_p, old_da_p = terminal_hist[-stall_win - 1]
                            actively_progressing = (
                                (old_dp_p - dp) >= TERMINAL_PROGRESS_POS_M
                                or (old_da_p - da) >= TERMINAL_PROGRESS_ROT_RAD
                            )
                    max_term_ticks = max(eff_settle, 22) if actively_progressing else eff_settle
                    if len(terminal_hist) >= max_term_ticks:
                        if allow_contact and (dp > contact_short_pos or da > contact_short_rot):
                            status = "contact_stopped"
                        break
                    if len(terminal_hist) > stall_win:
                        old_dp, old_da = terminal_hist[-stall_win - 1]
                        if (old_dp - dp) < TERMINAL_PROGRESS_POS_M and (old_da - da) < TERMINAL_PROGRESS_ROT_RAD:
                            if dp > contact_short_pos or da > contact_short_rot:
                                status = "contact_stopped" if allow_contact else "blocked"
                            else:
                                status = "tracking_reached"
                            break

        dp_end, da_end = obs.arms[arm].ee_pose.errors_to(eff_target)
        end_short_pos = 0.025 if explicit_fast else 0.0085
        end_short_rot = 0.25 if explicit_fast else 0.15
        if status == "tracking_reached" and (dp_end > end_short_pos or da_end > end_short_rot):
            status = "contact_stopped" if allow_contact else "blocked"
        if status == "blocked" or (status == "contact_stopped" and guarded_carrying and not explicit_fast):
            q_can, q_br = unwrap_physx_joints(obs.arms[arm].joints)
            self.rt.executor.sync_hold_joints(arm, q_br + np.clip(q_can, LOWER_LIMITS, UPPER_LIMITS))
        actual_grasp = self.rt.grasp_point(arm)
        target_grasp = planner.model.grasp_pose_from_flange(eff_target).position
        lag_vec = target_grasp - actual_grasp
        lag_mm, lag_vec_mm, resistance_axis = self._classify_resistance(lag_vec)
        travel_vec = actual_grasp - start_grasp
        travel_mm = round(float(np.linalg.norm(travel_vec)) * 1000.0, 2)
        cmd_vec = target_grasp - start_grasp
        cmd_norm = float(np.linalg.norm(cmd_vec))
        lateral_deflection_mm = 0.0
        if cmd_norm > 1e-4:
            cmd_dir = cmd_vec / cmd_norm
            perp = lag_vec - float(np.dot(lag_vec, cmd_dir)) * cmd_dir
            lateral_deflection_mm = round(float(np.linalg.norm(perp)) * 1000.0, 2)
        other_shift_mm = round(float(np.linalg.norm(obs.arms[other].ee_pose.position - other_start_xyz)) * 1000.0, 2)

        track_id = self.rt.executor.next_track_id()
        self.rt.executor.record_track(
            {"track": track_id, "label": label, "arms": [arm], "ticks": ticks_used, "status": status}
        )
        result: dict[str, Any] = {
            "status": status,
            "arm": arm,
            "path": path_used,
            "ticks": ticks_used,
            "planned_actions": len(waypoints),
            "position_error_mm": round(dp_end * 1000.0, 2),
            "rotation_error_deg": round(math.degrees(da_end), 2),
            "lag_mm": lag_mm,
            "lag_vector_mm": lag_vec_mm,
            "resistance_axis": resistance_axis,
            "reached_xyz": [round(float(v), 4) for v in obs.arms[arm].ee_pose.position],
            "grasp_xyz": [round(float(v), 4) for v in actual_grasp],
            "peak_speed_mps": round(max_tick_disp_m * float(getattr(self.rt.profile, "control_hz", 25.0)), 3),
            "track": track_id,
        }
        if status in ("contact_stopped", "blocked"):
            result["travel_mm"] = travel_mm
            result["commanded_distance_mm"] = round(cmd_norm * 1000.0, 2)
            result["unreached_mm"] = round(dp_end * 1000.0, 2)
            result["lateral_deflection_mm"] = lateral_deflection_mm
        if other_shift_mm >= 8.0:
            result["other_arm_disturbed_mm"] = other_shift_mm
        if has_bound_tool and hasattr(self.rt, "tool_point"):
            tp_now = self.rt.tool_point(arm)
            if tp_now is not None:
                result["tool_xyz"] = [round(float(v), 4) for v in tp_now]
        if not clearance_check["clear"]:
            result["obstacle_warnings"] = clearance_check["conflicts"]
        return result

    def move_sequence(
        self,
        arm: str,
        target_flanges: Sequence[Pose],
        *,
        path: str = "auto",
        guard_drop: bool = True,
        allow_contact: bool = False,
        slow_last: bool = False,
        step_m: Optional[float] = None,
        final_step_m: Optional[float] = None,
        settle_ticks: int = 4,
        label: str = "move_path",
    ) -> dict[str, Any]:
        """Plan and execute a continuous multi-waypoint trajectory with zero stop-and-settle at intermediate via-points."""
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        if not target_flanges:
            raise ValueError("target_flanges must be non-empty")
        if len(target_flanges) == 1:
            eff_single_step = final_step_m if final_step_m is not None else step_m
            return self.move_to(
                arm,
                target_flanges[0],
                path=path,
                guard_drop=guard_drop,
                avoid_obstacles=False,
                slow_mode=slow_last,
                allow_contact=allow_contact,
                allow_yaw_flip=False,
                step_m=eff_single_step,
                settle_ticks=settle_ticks,
                label=label,
            )

        other = "right" if arm == "left" else "left"
        obs = self.rt.obs
        q_prev = obs.arms[arm].joints.copy()
        q_other = self.rt.executor.hold_joints(other)
        start_grasp = self.rt.grasp_point(arm).copy()
        other_start_xyz = obs.arms[other].ee_pose.position.copy()
        planner = self.rt.planner
        self._sync_stale_holding_intent(arm, obs)
        carrying = float(obs.arms[arm].gripper_command) < 0.80 and self._holding_intent.get(arm, False)
        has_bound_tool = getattr(self.rt, "_tool_offsets_flange", {}).get(arm) is not None
        held_hang_m, held_rad_m = self.held_envelope(arm)
        default_cruise = 0.022 if carrying else 0.032
        base_step = float(np.clip(float(step_m), 0.002, 0.080)) if step_m is not None else default_cruise

        waypoints: list[np.ndarray] = []
        for idx, fl in enumerate(target_flanges):
            is_last = idx == len(target_flanges) - 1
            if is_last and final_step_m is not None:
                seg_step = float(np.clip(float(final_step_m), 0.002, 0.080))
            elif is_last and slow_last:
                seg_step = min(base_step, 0.010)
            elif not allow_contact and not is_last:
                # Keep free-air intermediate transit arcs at normal cruise speed even when caller passed a fine terminal step_m.
                seg_step = max(base_step, 0.022 if carrying else 0.028)
            else:
                seg_step = base_step
            seg_path = "line" if (is_last and slow_last and path == "auto") else path
            clr_kw = (
                {
                    "min_clearance_m": 0.002,
                    "split_jaws": True,
                    "left_opening": float(obs.arms["left"].gripper_opening),
                    "right_opening": float(obs.arms["right"].gripper_opening),
                }
                if (is_last and allow_contact and slow_last)
                else {}
            )
            pl = planner.plan(arm, q_prev, fl, path=seg_path, other_joints=q_other, step_m=seg_step, **clr_kw)
            if not pl.ok:
                blk: dict[str, Any] = {
                    "status": "path_blocked",
                    "arm": arm,
                    "failed_waypoint_index": idx,
                    "reason": pl.reason,
                    "reachable": pl.reachable,
                    "requested_pose": fl.as_list(),
                    "ticks": 0,
                }
                if not pl.reachable and hasattr(planner, "reachable_alternatives"):
                    tp_pred = (
                        self.rt.tool_point(arm, flange_pose=fl)
                        if has_bound_tool and hasattr(self.rt, "tool_point")
                        else None
                    )
                    alts = planner.reachable_alternatives(arm, fl, seed=q_prev, pivot_world=tp_pred, max_results=3)
                    if alts:
                        blk["reachable_alternatives"] = alts
                return blk
            if pl.waypoints:
                waypoints.extend(pl.waypoints)
                q_prev = pl.waypoints[-1]

        eff_target = target_flanges[-1]
        if not waypoints:
            return self.move_to(arm, eff_target, path=path, allow_contact=allow_contact, settle_ticks=settle_ticks, label=label)

        swept_pts = [planner.model.grasp_pose_from_flange(planner.fk(arm, q)).position for q in waypoints]
        clearance_check = self.rt.ledger.check_swept_path(
            swept_pts, held_hang_m=held_hang_m, held_radius_m=held_rad_m
        )

        ticks_used = 0
        drop_streak = 0
        status = "tracking_reached"
        max_settle = max(1, int(settle_ticks))
        max_total_ticks = max(len(waypoints) * 2 + max_settle + (18 if allow_contact else 8), 24)
        last_idx = len(waypoints) - 1
        way = 0
        way_ticks = 0
        stall_streak = 0
        stall_limit = STALL_CONSECUTIVE_TICKS + (2 if allow_contact else 0)
        prev_lag: Optional[float] = None
        terminal_hist: list[tuple[float, float]] = []
        prev_grasp_xyz = start_grasp.copy()
        max_tick_disp_m = 0.0
        pos_tol = PRECISION_POS_M if slow_last else CONVERGE_POS_M
        rot_tol = PRECISION_ROT_RAD if slow_last else CONVERGE_ROT_RAD
        guarded_carrying = bool(guard_drop and self._holding_intent.get(arm, False))
        start_flange_z = float(obs.arms[arm].ee_pose.position[2])
        downward_guarded_place = bool(
            guarded_carrying
            and not allow_contact
            and float(eff_target.position[2]) < start_flange_z - 0.012
        )
        seat_contact_streak = 0

        while ticks_used < max_total_ticks:
            q_prev_tick = obs.arms[arm].joints.copy()
            prev_flange_z = float(obs.arms[arm].ee_pose.position[2])
            q_cmd = waypoints[way]
            cmds = {
                a: ArmCommand(ee_pose=None, gripper=obs.arms[a].gripper_command, joints=(q_cmd if a == arm else q_other))
                for a in ARMS
            }
            obs = self.rt.executor.step(cmds)
            ticks_used += 1
            self.rt.note_motion(obs.tick)
            cur_g = self.rt.planner.model.grasp_pose_from_flange(obs.arms[arm].ee_pose).position
            max_tick_disp_m = max(max_tick_disp_m, float(np.linalg.norm(cur_g - prev_grasp_xyz)))
            prev_grasp_xyz = cur_g

            q_after_tick = obs.arms[arm].joints
            if (
                float(np.max(np.abs(q_after_tick - q_prev_tick))) > 1.50
                and float(np.max(np.abs(q_after_tick - q_cmd))) > 1.50
            ):
                status = "contact_stopped" if allow_contact else "blocked"
                q_can, q_br = unwrap_physx_joints(q_after_tick)
                self.rt.executor.sync_hold_joints(arm, q_br + np.clip(q_can, LOWER_LIMITS, UPPER_LIMITS))
                break

            if guard_drop:
                dropped, drop_streak = self._check_drop(arm, obs, drop_streak)
                if dropped:
                    status = "dropped"
                    self._holding_intent[arm] = False
                    self._held_hang_m[arm] = 0.0
                    self._held_radius_m[arm] = 0.0
                    self.rt.executor.sync_hold_joints(arm, obs.arms[arm].joints)
                    break

            if downward_guarded_place:
                cur_flange_z = float(obs.arms[arm].ee_pose.position[2])
                cmd_flange_z = float(planner.fk(arm, q_cmd).position[2])
                if (
                    cmd_flange_z < prev_flange_z
                    and (cur_flange_z - cmd_flange_z) >= 0.0075
                    and (prev_flange_z - cur_flange_z) < 0.0012
                ):
                    seat_contact_streak += 1
                    if seat_contact_streak >= 2:
                        status = "blocked"
                        break
                else:
                    seat_contact_streak = 0

            lag = float(np.max(np.abs(obs.arms[arm].joints - q_cmd)))
            if way < last_idx:
                if seat_contact_streak == 0 and (
                    lag <= ARRIVE_WAYPOINT_RAD
                    or (
                        allow_contact
                        and way_ticks >= 1
                        and (not guarded_carrying or lag <= CARRYING_CONTACT_LAG_CAP_RAD)
                    )
                ):
                    way += 1
                    way_ticks = 0
                    stall_streak = 0
                    prev_lag = None
                else:
                    way_ticks += 1
                    making_progress = prev_lag is not None and (prev_lag - lag) >= STALL_MIN_PROGRESS_RAD
                    if making_progress and way_ticks <= MAX_WAYPOINT_TICKS:
                        stall_streak = 0
                    else:
                        stall_streak += 1
                        if stall_streak >= stall_limit:
                            status = "contact_stopped" if allow_contact else "blocked"
                            break
                    prev_lag = lag
            else:
                dp, da = obs.arms[arm].ee_pose.errors_to(eff_target)
                terminal_hist.append((dp, da))
                if dp <= pos_tol and da <= rot_tol:
                    status = "tracking_reached"
                    break
                base_term = max(max_settle, 8 if allow_contact else max_settle)
                actively_prog = False
                if allow_contact:
                    if len(terminal_hist) <= TERMINAL_STALL_WINDOW:
                        actively_prog = True
                    else:
                        odp, oda = terminal_hist[-TERMINAL_STALL_WINDOW - 1]
                        actively_prog = (
                            (odp - dp) >= TERMINAL_PROGRESS_POS_M or (oda - da) >= TERMINAL_PROGRESS_ROT_RAD
                        )
                if len(terminal_hist) >= (max(base_term, 22) if actively_prog else base_term):
                    if allow_contact and (dp > 0.0075 or da > 0.12):
                        status = "contact_stopped"
                    break
                if len(terminal_hist) > TERMINAL_STALL_WINDOW:
                    old_dp, old_da = terminal_hist[-TERMINAL_STALL_WINDOW - 1]
                    if (old_dp - dp) < TERMINAL_PROGRESS_POS_M and (old_da - da) < TERMINAL_PROGRESS_ROT_RAD:
                        status = ("contact_stopped" if allow_contact else "blocked") if (dp > 0.0075 or da > 0.12) else "tracking_reached"
                        break

        dp_end, da_end = obs.arms[arm].ee_pose.errors_to(eff_target)
        if status == "tracking_reached" and (dp_end > 0.0085 or da_end > 0.15):
            status = "contact_stopped" if allow_contact else "blocked"
        if status == "blocked" or (status == "contact_stopped" and guarded_carrying):
            q_can, q_br = unwrap_physx_joints(obs.arms[arm].joints)
            self.rt.executor.sync_hold_joints(arm, q_br + np.clip(q_can, LOWER_LIMITS, UPPER_LIMITS))
        actual_grasp = self.rt.grasp_point(arm)
        target_grasp = planner.model.grasp_pose_from_flange(eff_target).position
        lag_vec = target_grasp - actual_grasp
        lag_mm, lag_vec_mm, resistance_axis = self._classify_resistance(lag_vec)
        other_shift_mm = round(float(np.linalg.norm(obs.arms[other].ee_pose.position - other_start_xyz)) * 1000.0, 2)
        track_id = self.rt.executor.next_track_id()
        self.rt.executor.record_track(
            {"track": track_id, "label": label, "arms": [arm], "ticks": ticks_used, "status": status}
        )
        res_out: dict[str, Any] = {
            "status": status,
            "arm": arm,
            "path": f"sequence_{len(target_flanges)}",
            "ticks": ticks_used,
            "planned_actions": len(waypoints),
            "waypoints_completed": len(target_flanges),
            "position_error_mm": round(dp_end * 1000.0, 2),
            "rotation_error_deg": round(math.degrees(da_end), 2),
            "lag_mm": lag_mm,
            "lag_vector_mm": lag_vec_mm,
            "resistance_axis": resistance_axis,
            "reached_xyz": [round(float(v), 4) for v in obs.arms[arm].ee_pose.position],
            "grasp_xyz": [round(float(v), 4) for v in actual_grasp],
            "peak_speed_mps": round(max_tick_disp_m * float(getattr(self.rt.profile, "control_hz", 25.0)), 3),
            "track": track_id,
        }
        if status in ("contact_stopped", "blocked"):
            res_out["unreached_mm"] = round(dp_end * 1000.0, 2)
            res_out["travel_mm"] = round(float(np.linalg.norm(actual_grasp - start_grasp)) * 1000.0, 2)
        if other_shift_mm >= 8.0:
            res_out["other_arm_disturbed_mm"] = other_shift_mm
        if has_bound_tool and hasattr(self.rt, "tool_point"):
            tp_now = self.rt.tool_point(arm)
            if tp_now is not None:
                res_out["tool_xyz"] = [round(float(v), 4) for v in tp_now]
        if not clearance_check["clear"]:
            res_out["obstacle_warnings"] = clearance_check["conflicts"]
        return res_out

    def move_both(
        self,
        targets: Mapping[str, Pose],
        *,
        paths: Optional[Mapping[str, str]] = None,
        step_m: Optional[Mapping[str, float]] = None,
        final: bool = False,
        allow_contact: bool = False,
        label: str = "both",
        settle_ticks: int = MAX_SETTLE_TICKS,
    ) -> dict[str, Any]:
        """Atomic dual-arm planning, collision check, budget check, and closed-loop synchronized execution."""
        obs = self.rt.obs
        q_starts = {a: obs.arms[a].joints.copy() for a in ARMS}
        eff_steps: dict[str, float] = {}
        raw_steps = step_m or {}
        for a in targets:
            if a in raw_steps and raw_steps[a] is not None:
                eff_steps[a] = float(np.clip(float(raw_steps[a]), 0.004, 0.080))
            else:
                eff_steps[a] = 0.028
        ok, synced, reason, min_clr = self.rt.planner.plan_bimanual(
            q_starts, targets, paths=paths, step_m=eff_steps
        )
        if not ok:
            return {
                "status": "path_blocked",
                "reason": reason,
                "min_clearance_m": None if not math.isfinite(min_clr) else round(min_clr, 4),
                "ticks": 0,
            }
        n_steps = len(synced["left"])
        del final

        ticks_used = 0
        status = "tracking_reached"
        max_settle = max(0, int(settle_ticks))
        max_total_ticks = max(n_steps * 2 + max_settle + 8, 24)
        last_idx = n_steps - 1
        way = 0
        way_ticks = 0
        stall_streak = 0
        prev_lag: Optional[float] = None
        term_ticks = 0

        if n_steps > 0:
            while ticks_used < max_total_ticks:
                cmds = {
                    a: ArmCommand(ee_pose=None, gripper=obs.arms[a].gripper_command, joints=synced[a][way])
                    for a in ARMS
                }
                obs = self.rt.executor.step(cmds)
                ticks_used += 1
                self.rt.note_motion(obs.tick)

                lag = max(float(np.max(np.abs(obs.arms[a].joints - synced[a][way]))) for a in ARMS)
                if way < last_idx:
                    if lag <= ARRIVE_WAYPOINT_RAD or (allow_contact and way_ticks >= 1):
                        way += 1
                        way_ticks = 0
                        stall_streak = 0
                        prev_lag = None
                    else:
                        way_ticks += 1
                        making_progress = prev_lag is not None and (prev_lag - lag) >= STALL_MIN_PROGRESS_RAD
                        if making_progress and way_ticks <= MAX_WAYPOINT_TICKS:
                            stall_streak = 0
                        else:
                            stall_streak += 1
                            if stall_streak >= STALL_CONSECUTIVE_TICKS:
                                status = "contact_stopped" if allow_contact else "blocked"
                                break
                        prev_lag = lag
                else:
                    term_ticks += 1
                    converged = all(
                        obs.arms[a].ee_pose.errors_to(targets[a])[0] <= CONVERGE_POS_M
                        and obs.arms[a].ee_pose.errors_to(targets[a])[1] <= CONVERGE_ROT_RAD
                        for a in targets
                    )
                    if converged or term_ticks >= max(1, max_settle):
                        break

        per_arm: dict[str, Any] = {}
        for a, tgt in targets.items():
            dp, da = obs.arms[a].ee_pose.errors_to(tgt)
            actual_grasp = self.rt.planner.model.grasp_pose_from_flange(obs.arms[a].ee_pose).position
            target_grasp = self.rt.planner.model.grasp_pose_from_flange(tgt).position
            lag_mm, lag_vec_mm, resistance_axis = self._classify_resistance(target_grasp - actual_grasp)
            a_st = "tracking_reached" if (dp <= 0.025 and da <= 0.25) else ("contact_stopped" if allow_contact else "blocked")
            if a_st != "tracking_reached":
                status = a_st
                if a_st == "blocked":
                    self.rt.executor.sync_hold_joints(a, obs.arms[a].joints)
            per_arm[a] = {
                "status": a_st,
                "position_error_mm": round(dp * 1000.0, 2),
                "rotation_error_deg": round(math.degrees(da), 2),
                "reached_xyz": [round(float(v), 4) for v in obs.arms[a].ee_pose.position],
                "grasp_xyz": [round(float(v), 4) for v in actual_grasp],
                "lag_mm": lag_mm,
                "lag_vector_mm": lag_vec_mm,
                "resistance_axis": resistance_axis,
            }
        track_id = self.rt.executor.next_track_id()
        self.rt.executor.record_track(
            {"track": track_id, "label": label, "arms": list(targets.keys()), "ticks": ticks_used, "status": status}
        )
        return {"status": status, "ticks": ticks_used, "arms": per_arm, "track": track_id}
