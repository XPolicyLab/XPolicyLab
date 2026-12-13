"""v6.5 VerifyEffect: physical outcome verification after every action (fail-closed, zero default-success).

The fast loop only reports whether a trajectory finished without a safety stop. VerifyEffect checks the
*physical result* using a fresh visual re-observation plus proprioceptive / contact-proxy signals
(never simulator ground truth), and classifies it as SUCCESS / PARTIAL / UNCERTAIN / FAILURE:

    grasp    : object rises together with the gripper during lift and contact is present
    place    : after release the object rests (two still observations) inside the target region
    push/pull: object displaced along expected direction (and reaches destination for goal-directed push)
    align    : object laterally aligned within tolerance (and records latest position for Insert)
    insert   : object inside the hole footprint and below the rim after release
    rotate   : actual TCP orientation rotated along commanded axis while maintaining grip
    press    : physical contact force exceeded contact threshold during press stroke
    pour     : vessel achieved target pour tilt while remaining held (never released!)
    support  : TCP positioned at support point with stabilizing contact force
    handover : receiver holds, giver released
    retract  : TCP actually retracted upward or reached home
    task end : all required subgoals done, required place_target satisfied, gripper state & homing met
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np

from tvwla.config import VerifyConfig
from tvwla.math_utils.lie import log_so3
from tvwla.schemas.ipc import ExecutionEvent, ExecutionStatus
from tvwla.schemas.state import HarnessState, VerifyRecord


@dataclass
class VerifyInputs:
    skill_name: str
    postcondition: Dict[str, Any]
    event: ExecutionEvent
    pre_obj_pos: Optional[np.ndarray]
    tcp_pos: np.ndarray
    observe: Callable[[], Optional[np.ndarray]]
    settle: Callable[[float], None]
    contact_force_n: float = 0.0
    home_pos: Optional[np.ndarray] = None
    object_height_m: float = 0.04
    pre_tcp_pos: Optional[np.ndarray] = None
    pre_tcp_rot: Optional[np.ndarray] = None
    tcp_rot: Optional[np.ndarray] = None
    peak_contact_force_n: float = 0.0
    max_tilt_rad: float = 0.0
    extras: Dict[str, Any] = field(default_factory=dict)


class EffectVerifier:
    """Generic, fail-closed task-agnostic verification driven by each skill's declared postconditions."""

    CONTACT_MIN_N = 0.6

    def __init__(self, cfg: Optional[VerifyConfig] = None) -> None:
        self.cfg = cfg or VerifyConfig()

    def verify(self, inp: VerifyInputs, object_id: Optional[str] = None) -> VerifyRecord:
        post = inp.postcondition or {"type": "none"}
        kind = str(post.get("type", "none"))
        if inp.event.status != ExecutionStatus.SUCCESS:
            return VerifyRecord(
                skill_name=inp.skill_name,
                outcome="FAILURE",
                reason=f"execution {inp.event.status.value}: {inp.event.message}",
                object_id=object_id,
            )
        handler = getattr(self, f"_v_{kind}", None)
        if handler is None:
            # Fail-closed: NEVER default to SUCCESS when no physical postcondition verifier exists!
            return VerifyRecord(
                skill_name=inp.skill_name,
                outcome="UNCERTAIN",
                reason=f"no physical postcondition verifier implemented for '{kind}'",
                object_id=object_id,
            )
        rec: VerifyRecord = handler(inp, post)
        rec.object_id = object_id
        if inp.event.metrics.get("needs_verification") and rec.outcome == "SUCCESS" and kind not in ("observation",):
            rec.evidence["cautious_ticks"] = inp.event.metrics.get("cautious_ticks", 0)
        return rec

    # ------------------------------------------------------------------ grasp
    def _v_grasp_lift(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        obs = inp.observe()
        if obs is None or inp.pre_obj_pos is None:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="no visual re-observation available")
        rise = float(obs[2] - inp.pre_obj_pos[2])
        follow_dist = float(np.linalg.norm(obs - inp.tcp_pos))
        follows = follow_dist < 0.06 + 0.5 * inp.object_height_m
        contact = inp.contact_force_n >= self.CONTACT_MIN_N
        ev = {
            "rise_m": round(rise, 4),
            "follow_dist_m": round(follow_dist, 4),
            "contact_n": round(inp.contact_force_n, 3),
            "obs": [round(float(x), 4) for x in obs],
        }
        if rise >= self.cfg.lift_min_rise_m and follows and contact:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="object lifted with gripper", evidence=ev)
        if contact and (rise >= 0.3 * self.cfg.lift_min_rise_m or follows):
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="contact but object not following gripper (slipping / dragging)", evidence=ev)
        if not contact and rise >= self.cfg.lift_min_rise_m and follows:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="visual lift without contact evidence", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="object did not move with gripper", evidence=ev)

    def _v_still_held(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        if inp.contact_force_n >= self.CONTACT_MIN_N:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="still held", evidence={"contact_n": round(inp.contact_force_n, 3)})
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="lost grip while holding", evidence={"contact_n": round(inp.contact_force_n, 3)})

    # ------------------------------------------------------------------ place / release
    def _v_placed_in_region(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        dst = np.asarray(post.get("p_dst", [0.0, 0.0, 0.0]), dtype=np.float64)
        inp.settle(0.15)
        o1 = inp.observe()
        inp.settle(0.10)
        o2 = inp.observe()
        if o1 is None or o2 is None:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="no visual re-observation available")
        still = float(np.linalg.norm(o2 - o1)) < self.cfg.still_tol_m
        dist = float(np.linalg.norm(o2[:2] - dst[:2]))
        released = inp.contact_force_n < self.CONTACT_MIN_N and float(np.linalg.norm(o2 - inp.tcp_pos)) > 0.03
        ev = {"dist_xy_m": round(dist, 4), "still": still, "released": released, "obs": [round(float(x), 4) for x in o2]}
        if not released:
            return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="object did not leave the gripper", evidence=ev)
        if not still:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="object still moving after release", evidence=ev)
        if dist <= self.cfg.place_radius_m:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="object resting inside target region", evidence=ev)
        if dist <= self.cfg.place_partial_radius_m:
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="object resting near but outside target region", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="object resting far from target", evidence=ev)

    def _v_released(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        inp.settle(0.1)
        if inp.contact_force_n < self.CONTACT_MIN_N:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="gripper released")
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="contact persists after release")

    # ------------------------------------------------------------------ planar motion
    def _v_displaced(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        obs = inp.observe()
        if obs is None or inp.pre_obj_pos is None:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="no visual re-observation available")
        d = np.asarray(post.get("direction", [1.0, 0.0, 0.0]), dtype=np.float64)[:2]
        n = float(np.linalg.norm(d))
        d = d / n if n > 1e-6 else np.array([1.0, 0.0])
        disp = obs[:2] - inp.pre_obj_pos[:2]
        proj = float(np.dot(disp, d))
        expected = max(float(post.get("expected_m", 0.02)), 1e-3)
        ev: Dict[str, Any] = {
            "proj_m": round(proj, 4),
            "expected_m": round(expected, 4),
            "obs": [round(float(x), 4) for x in obs],
        }

        # For goal-directed push (non-preparatory with p_end), verify final goal proximity too!
        p_end_raw = post.get("p_end")
        is_prep = bool(post.get("preparatory", False))
        if p_end_raw is not None and not is_prep:
            p_end = np.asarray(p_end_raw, dtype=np.float64)
            dist_goal = float(np.linalg.norm(obs[:2] - p_end[:2]))
            init_dist = float(np.linalg.norm(inp.pre_obj_pos[:2] - p_end[:2]))
            ev["dist_goal_m"] = round(dist_goal, 4)
            ev["init_dist_m"] = round(init_dist, 4)
            if dist_goal <= self.cfg.place_radius_m:
                return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="object pushed to destination", evidence=ev)
            if proj >= 0.3 * expected and dist_goal < init_dist - 0.01:
                return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="object moved toward destination but short of goal", evidence=ev)
            return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="object did not reach push destination", evidence=ev)

        if proj >= self.cfg.push_min_progress * expected:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="object displaced along push direction", evidence=ev)
        if proj >= 0.2 * expected:
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="insufficient displacement", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="object did not move as expected", evidence=ev)

    def _v_held_displaced(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        obs = inp.observe()
        if obs is None:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="no observation")
        err = float(np.linalg.norm(obs[:2] - np.asarray(post["p_end"], dtype=np.float64)[:2]))
        held = inp.contact_force_n >= self.CONTACT_MIN_N
        ev = {"err_m": round(err, 4), "obs": [round(float(x), 4) for x in obs]}
        if err < 0.03 and held:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="held object reached goal", evidence=ev)
        if held:
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="held object short of goal", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="object lost during drag", evidence=ev)

    # ------------------------------------------------------------------ fine manipulation & pose
    def _v_aligned(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        obs = inp.observe()
        if obs is None:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="no observation")
        err = float(np.linalg.norm(obs[:2] - np.asarray(post["p_target"], dtype=np.float64)[:2]))
        tol = float(post.get("tol", 0.004))
        ev = {"err_m": round(err, 4), "obs": [round(float(x), 4) for x in obs]}
        if err <= tol:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="aligned", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL" if err <= 4 * tol else "FAILURE", reason="alignment error", evidence=ev)

    def _v_inserted(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        inp.settle(0.15)
        o1 = inp.observe()
        inp.settle(0.10)
        o2 = inp.observe()
        if o1 is None or o2 is None:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="no observation")
        hole = np.asarray(post["p_hole"], dtype=np.float64)
        lateral = float(np.linalg.norm(o2[:2] - hole[:2]))
        depth_ok = o2[2] <= hole[2] - 0.5 * float(post.get("depth_m", 0.03)) + 0.5 * inp.object_height_m
        still = float(np.linalg.norm(o2 - o1)) < self.cfg.still_tol_m
        ev = {"lateral_m": round(lateral, 4), "depth_ok": bool(depth_ok), "still": still, "obs": [round(float(x), 4) for x in o2]}
        if lateral < 0.01 and depth_ok and still:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="inserted and stable", evidence=ev)
        if lateral < 0.02:
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="partially inserted", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="not inserted", evidence=ev)

    def _v_rotated(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        if inp.contact_force_n < self.CONTACT_MIN_N:
            return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="lost grip during rotation/tilt", evidence={"contact_n": round(inp.contact_force_n, 3)})
        if inp.pre_tcp_rot is None or inp.tcp_rot is None:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="missing pre/post TCP orientation for rotation check")
        target_ang = abs(float(post.get("angle_rad", 0.0)))
        rot_vec = log_so3(np.asarray(inp.tcp_rot, dtype=np.float64) @ np.asarray(inp.pre_tcp_rot, dtype=np.float64).T)
        achieved = float(np.linalg.norm(rot_vec))
        ev = {"achieved_rad": round(achieved, 4), "target_rad": round(target_ang, 4), "contact_n": round(inp.contact_force_n, 3)}
        if target_ang < 1e-3 or achieved >= 0.7 * target_ang:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="rotation/tilt achieved while holding", evidence=ev)
        if achieved >= 0.25 * target_ang:
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="insufficient rotation/tilt angle", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="rotation/tilt did not occur", evidence=ev)

    def _v_pressed(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        peak_f = max(
            float(inp.peak_contact_force_n),
            float(inp.contact_force_n),
            float(inp.event.metrics.get("peak_normal_force_n", 0.0)),
        )
        ev = {"peak_contact_n": round(peak_f, 3), "min_required_n": self.CONTACT_MIN_N}
        if peak_f >= self.CONTACT_MIN_N:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="press contact force verified", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="no press contact force detected (missed target / empty space)", evidence=ev)

    def _v_poured(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        if inp.contact_force_n < self.CONTACT_MIN_N:
            return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="vessel dropped during pour", evidence={"contact_n": round(inp.contact_force_n, 3)})
        target_tilt = abs(float(post.get("tilt_rad", 1.2)))
        achieved_tilt = max(float(inp.max_tilt_rad), float(inp.event.metrics.get("max_tilt_rad", 0.0)))
        ev = {"max_tilt_rad": round(achieved_tilt, 4), "target_tilt_rad": round(target_tilt, 4), "contact_n": round(inp.contact_force_n, 3)}
        if achieved_tilt >= 0.7 * target_tilt:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="pour tilt completed while holding vessel", evidence=ev)
        if achieved_tilt >= 0.3 * target_tilt:
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="incomplete pour tilt", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="pour tilt not achieved", evidence=ev)

    def _v_supported(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        p_sup = np.asarray(post.get("p_support", inp.tcp_pos), dtype=np.float64)
        dist = float(np.linalg.norm(inp.tcp_pos - p_sup))
        peak_f = max(float(inp.peak_contact_force_n), float(inp.contact_force_n), float(inp.event.metrics.get("peak_normal_force_n", 0.0)))
        ev = {"dist_m": round(dist, 4), "contact_n": round(peak_f, 3)}
        if dist <= 0.04 and peak_f >= 0.35:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="support contact established", evidence=ev)
        if dist <= 0.06:
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="at support pose without stabilizing contact force", evidence=ev)
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="failed to reach support pose", evidence=ev)

    # ------------------------------------------------------------------ bimanual / recovery / perception
    def _v_handed_over(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        receiver_force = float(inp.extras.get("receiver_contact_n", 0.0))
        if receiver_force >= self.CONTACT_MIN_N and inp.contact_force_n < self.CONTACT_MIN_N:
            return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="receiver holds, giver released")
        if receiver_force >= self.CONTACT_MIN_N:
            return VerifyRecord(skill_name=inp.skill_name, outcome="PARTIAL", reason="both hands still holding")
        return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason="receiver did not take the object")

    def _v_at_pose(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        if inp.home_pos is not None:
            d_home = float(np.linalg.norm(inp.tcp_pos - inp.home_pos))
            if d_home < 0.04:
                return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason=f"retracted to home ({d_home * 1000:.1f} mm)", evidence={"home_dist_m": round(d_home, 4)})
        if inp.pre_tcp_pos is not None:
            dz = float(inp.tcp_pos[2] - inp.pre_tcp_pos[2])
            if dz >= 0.03:
                return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason=f"retracted upward by {dz * 1000:.1f} mm", evidence={"dz_m": round(dz, 4)})
            return VerifyRecord(skill_name=inp.skill_name, outcome="FAILURE", reason=f"retract did not lift or reach home (dz={dz * 1000:.1f} mm)", evidence={"dz_m": round(dz, 4)})
        return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="missing reference pose for retract verification")

    def _v_at_home(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        if inp.home_pos is None:
            return VerifyRecord(skill_name=inp.skill_name, outcome="UNCERTAIN", reason="no home reference provided")
        d = float(np.linalg.norm(inp.tcp_pos - inp.home_pos))
        return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS" if d < 0.03 else "PARTIAL", reason=f"home distance {d * 1000:.1f} mm", evidence={"home_dist_m": round(d, 4)})

    def _v_observation(self, inp: VerifyInputs, post: Dict[str, Any]) -> VerifyRecord:
        return VerifyRecord(skill_name=inp.skill_name, outcome="SUCCESS", reason="perception action")


def task_end_check(state: HarnessState, at_home: bool, require_home: bool, place_radius_m: float = 0.06) -> VerifyRecord:
    """Final episode check: all required subgoals done, required place_target met, gripper state & homing."""
    mem = state.memory
    missing = [sg.subgoal_id for sg in mem.pending_subgoals if sg.status in ("pending", "active")]
    if missing:
        return VerifyRecord(skill_name="task_end", outcome="FAILURE", reason=f"pending subgoals: {missing}")

    # Enforce explicit place_target even if the decomposer accidentally omitted a place subgoal!
    if state.place_target is not None:
        if mem.anything_held():
            return VerifyRecord(skill_name="task_end", outcome="PARTIAL", reason="object still held while place_target was required")
        has_place_done = any(sg.skill_hint in ("place", "insert", "release") for sg in mem.completed_subgoals)
        if not has_place_done:
            return VerifyRecord(skill_name="task_end", outcome="FAILURE", reason="place_target was required but no placement subgoal completed")
        dst = np.asarray(state.place_target, dtype=np.float64)
        obj = state.active_object()
        if obj is not None:
            err_xy = float(np.linalg.norm(obj.position[:2] - dst[:2]))
            if err_xy > max(place_radius_m, 0.06):
                return VerifyRecord(
                    skill_name="task_end",
                    outcome="PARTIAL",
                    reason=f"active object {err_xy * 1000:.1f} mm from required place_target",
                    evidence={"dist_xy_m": round(err_xy, 4)},
                )

    last = mem.completed_subgoals[-1] if mem.completed_subgoals else None
    if last is not None and last.skill_hint in ("place", "insert", "release") and mem.anything_held():
        return VerifyRecord(skill_name="task_end", outcome="PARTIAL", reason="object still held after final placement")
    if require_home and not at_home:
        return VerifyRecord(skill_name="task_end", outcome="PARTIAL", reason="robot not returned home")
    return VerifyRecord(skill_name="task_end", outcome="SUCCESS", reason="all subgoals verified", evidence={"progress": mem.progress()})
