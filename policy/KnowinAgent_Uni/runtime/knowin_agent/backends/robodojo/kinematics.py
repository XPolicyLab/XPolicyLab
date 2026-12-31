"""Kinematic trajectory planner for dual ARX-X5 arms.

Key guarantees:
1. Singularity-free Cartesian line interpolation using geodesic SO(3) slerp (exact at 180 deg).
2. Joint-space planning with automatic elevated clear-arc fallback when direct joint
   interpolation dips below endpoint heights.
3. Strict time-synchronized bimanual capsule collision checking across every waypoint
   (negative clearance is always rejected).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Optional, Sequence

import numpy as np

from knowin_agent.core.se3 import Pose, axis_angle_to_rot, quat_from_rot
from knowin_agent.robot_model.arx_x5 import (
    ARMS,
    CHAIN_REACH_M,
    LOWER_LIMITS,
    UPPER_LIMITS,
    ArxModel,
    bimanual_clearance,
    gripper_orientation,
)

MAX_STEP_M = 0.028
MAX_STEP_RAD = 0.18
MAX_JOINT_STEP_RAD = 0.24
DEFAULT_BIMANUAL_CLEARANCE_M = 0.008
JOINT_MID = 0.5 * (LOWER_LIMITS + UPPER_LIMITS)
TWO_PI = 2.0 * math.pi


def unwrap_physx_joints(joints: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose raw joint readings into canonical URDF-branch angles and ``2*pi*k`` revolution offsets.

    Centering the ``2*pi`` nearest-integer quotient around ``JOINT_MID`` keeps single-branch
    joint-limit overshoots (up to ``JOINT_MID +- pi``) on ``branch_offset = 0`` while mapping
    multi-revolution PhysX depenetration wraps cleanly back into ``[LOWER_LIMITS, UPPER_LIMITS]``.
    """
    q_raw = np.asarray(joints, dtype=np.float64).reshape(6)
    revs = np.round((q_raw - JOINT_MID) / TWO_PI)
    branch_offset = np.where(revs == 0.0, 0.0, revs * TWO_PI)
    return q_raw - branch_offset, branch_offset


@dataclass(frozen=True)
class TrajectoryPlan:
    ok: bool
    path_kind: str
    waypoints: tuple[np.ndarray, ...] = ()
    reason: Optional[str] = None
    min_clearance_m: Optional[float] = None
    reachable: bool = True


class ArxPlanner:
    """Host-side reachability, Cartesian line, joint-space, and bimanual trajectory planner."""

    def __init__(self, model: Optional[ArxModel] = None) -> None:
        self.model = model if model is not None else ArxModel()

    @property
    def chain_length_m(self) -> float:
        return CHAIN_REACH_M

    def fk(self, arm: str, joints: Sequence[float] | np.ndarray) -> Pose:
        return self.model.fk(arm, joints)

    def model_residual(self, arm: str, joints: Sequence[float] | np.ndarray, ee_pose: Pose) -> tuple[float, float]:
        return self.model.fk_residual(arm, joints, ee_pose)

    def solve_ik(
        self,
        arm: str,
        target_flange: Pose,
        seed: Optional[Sequence[float] | np.ndarray] = None,
        *,
        check_surface: bool = True,
    ) -> tuple[Optional[np.ndarray], float, float]:
        if seed is None:
            return self.model.ik(arm, target_flange, seed=None, check_surface=check_surface)
        seed_canon, branch_offset = unwrap_physx_joints(seed)
        sol, dp, da = self.model.ik(arm, target_flange, seed=seed_canon, check_surface=check_surface)
        if sol is not None and np.any(branch_offset != 0.0):
            sol = sol + branch_offset
        return sol, dp, da

    def diagnose_ik_failure(
        self,
        arm: str,
        target_flange: Pose,
        seed: Optional[Sequence[float] | np.ndarray],
        dp: float,
        da: float,
    ) -> tuple[str, Optional[float]]:
        """Distinguish support-surface clipping from genuine kinematic unreachability."""
        if dp <= 1e-3 and da <= 9e-3:
            sol_ns, _, _ = self.solve_ik(arm, target_flange, seed=seed, check_surface=False)
            if sol_ns is not None:
                ok_surf, margin = self.model.surface_clearance_ok(arm, sol_ns)
                if not ok_surf:
                    need_mm = max(0.5, -margin * 1000.0)
                    return (
                        f"IK converged but pose clips calibrated support surface "
                        f"(margin {margin * 1000.0:.1f} mm vs support_z={self.model.support_z:.4f}); "
                        f"raise Z by >= {need_mm:.1f} mm or reduce pitch",
                        margin,
                    )
        return (
            f"IK did not converge (closest miss {dp * 1000.0:.1f} mm, {math.degrees(da):.1f} deg)",
            None,
        )

    def reachable_alternatives(
        self,
        arm: str,
        target_flange: Pose,
        seed: Optional[Sequence[float] | np.ndarray] = None,
        *,
        pivot_world: Optional[Sequence[float] | np.ndarray] = None,
        max_results: int = 3,
    ) -> list[dict]:
        """Find nearby reachable hand orientations keeping ``pivot_world`` (default: grasp point) fixed."""
        pivot = (
            np.asarray(pivot_world, dtype=np.float64).reshape(3)
            if pivot_world is not None
            else self.model.grasp_pose_from_flange(target_flange).position
        )
        r0 = target_flange.rotation()
        p0 = target_flange.position
        q_seed = None if seed is None else np.asarray(seed, dtype=np.float64)
        local_axes = {
            "tool_roll": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "jaw_tilt": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "cross_tilt": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        }
        schedule: list[tuple[int, str]] = []
        for deg in (20, 35, 50, 70, 90, 120, 150):
            for ax_name in ("tool_roll", "jaw_tilt", "cross_tilt"):
                for sgn in (1, -1):
                    schedule.append((sgn * deg, ax_name))
        for ax_name in ("tool_roll", "jaw_tilt", "cross_tilt"):
            schedule.append((180, ax_name))

        found: list[dict] = []
        for deg, ax_name in schedule:
            r_local = axis_angle_to_rot(local_axes[ax_name], math.radians(float(deg)))
            r_cand = r0 @ r_local
            r_world = r_cand @ r0.T
            p_cand = pivot + r_world @ (p0 - pivot)
            pose_cand = Pose.from_rot_pos(r_cand, p_cand)
            sol, _, _ = self.solve_ik(arm, pose_cand, seed=q_seed)
            if sol is None:
                continue
            travel = (
                round(float(math.degrees(np.linalg.norm(sol - q_seed))), 1)
                if q_seed is not None
                else None
            )
            found.append(
                {
                    "change": f"{ax_name} {deg:+d} deg about working point",
                    "quaternion": [round(float(v), 6) for v in quat_from_rot(r_cand)],
                    "flange_xyz": [round(float(v), 4) for v in p_cand],
                    "joint_travel_deg": travel,
                }
            )
            if len(found) >= max(1, int(max_results)) * 2:
                break
        if q_seed is not None:
            found.sort(key=lambda item: float(item["joint_travel_deg"] or 0.0))
        return found[: max(1, int(max_results))]

    def check_reach(
        self,
        arm: str,
        target_flange: Pose,
        seed: Optional[Sequence[float] | np.ndarray] = None,
        *,
        grasp_xyz: Optional[np.ndarray] = None,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        frame: str = "flange",
    ) -> dict:
        sol, dp, da = self.solve_ik(arm, target_flange, seed=seed)
        if sol is not None:
            travel = None
            if seed is not None:
                travel = round(float(math.degrees(np.linalg.norm(sol - np.asarray(seed, dtype=np.float64)))), 1)
            return {
                "reachable": True,
                "joint_travel_deg": travel,
                "reason": "full-pose IK solution (collisions not checked)",
                "variants": [],
                "joints": sol.tolist(),
            }
        reason, surf_margin = self.diagnose_ik_failure(arm, target_flange, seed, dp, da)
        variants: list[dict] = []
        if grasp_xyz is not None and yaw is not None:
            for alt_pitch in (75.0, 60.0, 45.0):
                if abs(alt_pitch - pitch) < 5.0:
                    continue
                for alt_yaw in (yaw, yaw + 180.0):
                    r = gripper_orientation(alt_yaw, alt_pitch, roll)
                    pose = Pose.from_rot_pos(r, grasp_xyz)
                    flange = self.model.flange_pose_from_grasp(pose) if frame == "grasp" else pose
                    s2, _, _ = self.solve_ik(arm, flange, seed=seed)
                    if s2 is not None:
                        variants.append({"pitch": round(alt_pitch, 1), "yaw": round(alt_yaw, 1), "roll": round(roll, 1)})
                        if len(variants) >= 4:
                            break
                if len(variants) >= 4:
                    break
        if not variants:
            variants = self.reachable_alternatives(
                arm, target_flange, seed=seed, pivot_world=grasp_xyz, max_results=3
            )
        out: dict = {
            "reachable": False if surf_margin is not None else "unknown",
            "joint_travel_deg": None,
            "reason": reason,
            "variants": variants,
        }
        if surf_margin is not None:
            out["surface_margin_mm"] = round(surf_margin * 1000.0, 1)
        return out

    def inter_arm_clearance(
        self,
        q_left: Sequence[float] | np.ndarray,
        q_right: Sequence[float] | np.ndarray,
        *,
        split_jaws: bool = False,
        left_opening: float = 0.55,
        right_opening: float = 0.55,
    ) -> dict:
        return bimanual_clearance(
            self.model,
            q_left,
            q_right,
            split_jaws=split_jaws,
            left_opening=left_opening,
            right_opening=right_opening,
        )

    def _check_sequence_bimanual(
        self,
        arm: str,
        seq: Sequence[np.ndarray],
        other_joints: Optional[np.ndarray],
        min_clearance_m: float,
        *,
        split_jaws: bool = False,
        left_opening: float = 0.55,
        right_opening: float = 0.55,
    ) -> tuple[bool, float]:
        if other_joints is None:
            return True, float("inf")
        other_q = np.asarray(other_joints, dtype=np.float64)
        worst = float("inf")
        for q in seq:
            ql, qr = (q, other_q) if arm == "left" else (other_q, q)
            clr = float(
                bimanual_clearance(
                    self.model,
                    ql,
                    qr,
                    split_jaws=split_jaws,
                    left_opening=left_opening,
                    right_opening=right_opening,
                )["clearance_m"]
            )
            if clr < worst:
                worst = clr
            if clr < min_clearance_m:
                return False, worst
        return True, worst

    def plan_line(
        self,
        arm: str,
        q_start: np.ndarray,
        target_flange: Pose,
        *,
        other_joints: Optional[np.ndarray] = None,
        step_m: float = MAX_STEP_M,
        step_rad: float = MAX_STEP_RAD,
        min_clearance_m: float = DEFAULT_BIMANUAL_CLEARANCE_M,
        split_jaws: bool = False,
        left_opening: float = 0.55,
        right_opening: float = 0.55,
    ) -> TrajectoryPlan:
        """Plan a Cartesian straight-line + SO(3) geodesic path with IK at every waypoint."""
        q0, branch_offset = unwrap_physx_joints(q_start)
        p0 = self.model.fk(arm, q0)
        dp, da = p0.errors_to(target_flange)
        eff_step_m = max(1e-3, float(step_m))
        eff_step_rad = min(0.55, max(1e-3, float(step_rad)) * max(1.0, eff_step_m / MAX_STEP_M))
        n_steps = max(1, int(math.ceil(max(dp / eff_step_m, da / eff_step_rad))))
        waypoints: list[np.ndarray] = []
        q_prev = q0.copy()
        for k in range(1, n_steps + 1):
            u = k / n_steps
            pose_k = p0.interpolate(target_flange, u)
            q_k, err_p, err_a = self.model.ik(arm, pose_k, seed=q_prev, max_iters=60)
            if q_k is None:
                diag_reason, surf_margin = self.diagnose_ik_failure(arm, pose_k, q_prev, err_p, err_a)
                reason_str = (
                    f"the line clips calibrated support surface {u * dp:.3f} m along it ({diag_reason})"
                    if surf_margin is not None
                    else f"the line leaves the arm's reach {u * dp:.3f} m along it"
                )
                end_ok = (
                    self.model.ik(arm, target_flange, seed=q_prev, max_iters=60)[0] is not None
                    if k < n_steps
                    else False
                )
                return TrajectoryPlan(
                    ok=False,
                    path_kind="line",
                    reason=reason_str,
                    reachable=end_ok,
                )
            max_dq = float(np.max(np.abs(q_k - q_prev)))
            if max_dq > 0.85:
                return TrajectoryPlan(
                    ok=False,
                    path_kind="line",
                    reason="the line passes a singular pose (the wrist would flip)",
                    reachable=True,
                )
            # Near stretched poses a small Cartesian step can need a large joint step; split any step above
            # MAX_JOINT_STEP_RAD into joint-space substeps so no single control tick commands a whip.
            if max_dq > MAX_JOINT_STEP_RAD:
                waypoints.extend(self._interpolate_joints(q_prev, q_k, MAX_JOINT_STEP_RAD))
            else:
                waypoints.append(q_k)
            q_prev = q_k
        ok_clr, worst_clr = self._check_sequence_bimanual(
            arm,
            waypoints,
            other_joints,
            min_clearance_m,
            split_jaws=split_jaws,
            left_opening=left_opening,
            right_opening=right_opening,
        )
        if not ok_clr:
            return TrajectoryPlan(
                ok=False,
                path_kind="line",
                reason=f"bimanual clearance violated ({worst_clr * 1000.0:.1f} mm < {min_clearance_m * 1000.0:.1f} mm)",
                min_clearance_m=worst_clr,
                reachable=True,
            )
        if np.any(branch_offset != 0.0):
            waypoints = [wp + branch_offset for wp in waypoints]
        return TrajectoryPlan(ok=True, path_kind="line", waypoints=tuple(waypoints), min_clearance_m=worst_clr)

    def _interpolate_joints(self, q_a: np.ndarray, q_b: np.ndarray, max_step_rad: float) -> list[np.ndarray]:
        dq = q_b - q_a
        eff_max = max(1e-3, float(max_step_rad))
        # Cap proximal long-lever shoulder/elbow step size on large reconfigurations (>0.35 rad)
        # so multi-radian joint moves never whip the 0.55 m arm at multi-m/s speeds in PhysX.
        prox_max = min(eff_max, 0.12) if float(np.max(np.abs(dq[:3]))) > 0.35 else eff_max
        per_joint_cap = np.array([prox_max, prox_max, prox_max, eff_max, eff_max, eff_max], dtype=np.float64)
        n = max(1, int(math.ceil(float(np.max(np.abs(dq) / per_joint_cap)))))
        return [q_a + (k / n) * dq for k in range(1, n + 1)]

    def _validate_joint_seq(
        self,
        arm: str,
        seq: Sequence[np.ndarray],
        z_floor: float,
        other_joints: Optional[np.ndarray],
        min_clearance_m: float,
        *,
        split_jaws: bool = False,
        left_opening: float = 0.55,
        right_opening: float = 0.55,
    ) -> tuple[bool, Optional[str], float]:
        worst_clr = float("inf")
        other_q = None if other_joints is None else np.asarray(other_joints, dtype=np.float64)
        for q in seq:
            if np.any(q < LOWER_LIMITS - 1e-4) or np.any(q > UPPER_LIMITS + 1e-4):
                return False, "joint trajectory exceeds joint limits", worst_clr
            ok_surf, _ = self.model.surface_clearance_ok(arm, q)
            if not ok_surf:
                return False, "joint trajectory clips the calibrated support surface", worst_clr
            tip_z = float(self.model.tip_position(self.model.fk(arm, q))[2])
            if tip_z < z_floor:
                return False, "a joint-space move would take the fingertips below both ends", worst_clr
            if other_q is not None:
                ql, qr = (q, other_q) if arm == "left" else (other_q, q)
                clr = float(
                    bimanual_clearance(
                        self.model,
                        ql,
                        qr,
                        split_jaws=split_jaws,
                        left_opening=left_opening,
                        right_opening=right_opening,
                    )["clearance_m"]
                )
                if clr < worst_clr:
                    worst_clr = clr
                if clr < min_clearance_m:
                    return False, f"bimanual clearance violated ({clr * 1000.0:.1f} mm)", worst_clr
        return True, None, worst_clr

    def _build_limit_recovery_prefix(
        self,
        arm: str,
        q_raw: np.ndarray,
        other_joints: Optional[np.ndarray],
        min_clearance_m: float,
        *,
        split_jaws: bool = False,
        left_opening: float = 0.55,
        right_opening: float = 0.55,
    ) -> tuple[list[np.ndarray], np.ndarray, Optional[str]]:
        """Recover smoothly back inside ``[LOWER_LIMITS, UPPER_LIMITS]`` when PhysX contact pushes joints past limits."""
        q_clamped = np.clip(q_raw, LOWER_LIMITS, UPPER_LIMITS)
        overshoot = float(np.max(np.abs(q_raw - q_clamped)))
        if overshoot <= 0.06:
            return [], q_clamped, None

        # Check if elbow/tip were forced below support_z: if so, swing base yaw outward (>=1.57 rad,
        # clear in front of the tabletop edge) before unwrapping shoulder/elbow back into safe bounds.
        z_surf = float(self.model.support_z)
        fl_raw = self.model.fk(arm, q_raw)
        tip_raw_z = float(self.model.tip_position(fl_raw)[2])
        _, origins_raw, _ = self.model.fk_frames(arm, q_raw)
        below_table = tip_raw_z < z_surf - 0.010 or any(float(o[2]) < z_surf for o in origins_raw[1:])

        prefix: list[np.ndarray] = []
        if below_table:
            j0_clear, q_unwrap = self.model.safe_retract_joints(arm, q_raw)
            q_swing = q_raw.copy()
            q_swing[0] = j0_clear
            prefix.extend(self._interpolate_joints(q_raw, q_swing, 0.09))
            prefix.extend(self._interpolate_joints(q_swing, q_unwrap, 0.09))
            q_anchor = q_unwrap
        else:
            prefix.extend(self._interpolate_joints(q_raw, q_clamped, 0.09))
            q_anchor = q_clamped

        if other_joints is not None:
            other_q = np.asarray(other_joints, dtype=np.float64)
            for q in prefix:
                ql, qr = (q, other_q) if arm == "left" else (other_q, q)
                clr = float(
                    bimanual_clearance(
                        self.model,
                        ql,
                        qr,
                        split_jaws=split_jaws,
                        left_opening=left_opening,
                        right_opening=right_opening,
                    )["clearance_m"]
                )
                if clr < min(min_clearance_m, 0.002):
                    return [], q_clamped, f"bimanual clearance violated during limit recovery ({clr * 1000.0:.1f} mm)"
        return prefix, q_anchor, None

    def plan_joint(
        self,
        arm: str,
        q_start: np.ndarray,
        target_flange: Pose,
        *,
        other_joints: Optional[np.ndarray] = None,
        max_joint_step_rad: float = MAX_JOINT_STEP_RAD,
        min_clearance_m: float = DEFAULT_BIMANUAL_CLEARANCE_M,
        dip_margin_m: float = 0.015,
        auto_elevate: bool = True,
        split_jaws: bool = False,
        left_opening: float = 0.55,
        right_opening: float = 0.55,
    ) -> TrajectoryPlan:
        """Plan a collision- and surface-checked joint path, with automatic elevated clear-arc fallback."""
        q_raw, branch_offset = unwrap_physx_joints(q_start)
        has_branch = bool(np.any(branch_offset != 0.0))

        def _with_branch(seq: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
            return tuple(wp + branch_offset for wp in seq) if has_branch else tuple(seq)

        recovery_prefix, q0, rec_err = self._build_limit_recovery_prefix(
            arm,
            q_raw,
            other_joints,
            min_clearance_m,
            split_jaws=split_jaws,
            left_opening=left_opening,
            right_opening=right_opening,
        )
        if rec_err is not None:
            return TrajectoryPlan(ok=False, path_kind="joint", reason=rec_err, reachable=True)
        q_goal, dp, da = self.model.ik(arm, target_flange, seed=q0)
        if q_goal is None:
            diag_reason, surf_margin = self.diagnose_ik_failure(arm, target_flange, q0, dp, da)
            reason_str = (
                diag_reason
                if surf_margin is not None
                else f"target flange pose unreachable ({dp * 1000.0:.1f} mm, {math.degrees(da):.1f} deg)"
            )
            return TrajectoryPlan(
                ok=False,
                path_kind="joint",
                reason=reason_str,
                reachable=False,
            )
        p0 = self.model.fk(arm, q0)
        tip0_z = float(self.model.tip_position(p0)[2])
        tip1_z = float(self.model.tip_position(self.model.fk(arm, q_goal))[2])
        z_floor = min(tip0_z, tip1_z) - float(dip_margin_m)

        direct = self._interpolate_joints(q0, q_goal, max_joint_step_rad)
        ok, reason, worst_clr = self._validate_joint_seq(
            arm,
            direct,
            z_floor,
            other_joints,
            min_clearance_m,
            split_jaws=split_jaws,
            left_opening=left_opening,
            right_opening=right_opening,
        )
        if ok:
            return TrajectoryPlan(
                ok=True,
                path_kind="joint",
                waypoints=_with_branch(recovery_prefix + direct),
                min_clearance_m=worst_clr,
            )

        # Automatic 2-segment elevated clear-arc fallback eliminates endpoint-dip deadlocks.
        if auto_elevate and reason in (
            "a joint-space move would take the fingertips below both ends",
            "joint trajectory clips the calibrated support surface",
        ):
            mid_pose = p0.interpolate(target_flange, 0.5)
            for lift_m in (0.04, 0.08, 0.13):
                via_pos = mid_pose.position.copy()
                via_pos[2] = max(float(p0.position[2]), float(target_flange.position[2])) + lift_m
                via_pose = Pose(via_pos, mid_pose.quaternion)
                q_via, _, _ = self.model.ik(arm, via_pose, seed=0.5 * (q0 + q_goal))
                if q_via is None:
                    continue
                seg1 = self._interpolate_joints(q0, q_via, max_joint_step_rad)
                seg2 = self._interpolate_joints(q_via, q_goal, max_joint_step_rad)
                combined = seg1 + seg2
                ok2, _, clr2 = self._validate_joint_seq(
                    arm,
                    combined,
                    z_floor,
                    other_joints,
                    min_clearance_m,
                    split_jaws=split_jaws,
                    left_opening=left_opening,
                    right_opening=right_opening,
                )
                if ok2:
                    return TrajectoryPlan(
                        ok=True,
                        path_kind="joint_arc",
                        waypoints=_with_branch(recovery_prefix + combined),
                        min_clearance_m=clr2,
                    )
            # Only allow a modest wrist-reorientation dip (<= 3.0 cm) when BOTH endpoints are high in open air
            # (>= 16 cm above tabletop) and the entire trajectory stays >= 13 cm above tabletop, clear of objects.
            open_air_floor = max(min(tip0_z, tip1_z) - 0.030, float(self.model.support_z) + 0.130)
            if (
                reason == "a joint-space move would take the fingertips below both ends"
                and min(tip0_z, tip1_z) >= float(self.model.support_z) + 0.160
                and open_air_floor < z_floor
            ):
                ok_air, _, clr_air = self._validate_joint_seq(
                    arm,
                    direct,
                    open_air_floor,
                    other_joints,
                    min_clearance_m,
                    split_jaws=split_jaws,
                    left_opening=left_opening,
                    right_opening=right_opening,
                )
                if ok_air:
                    return TrajectoryPlan(
                        ok=True,
                        path_kind="joint",
                        waypoints=_with_branch(recovery_prefix + direct),
                        min_clearance_m=clr_air,
                    )

        return TrajectoryPlan(
            ok=False,
            path_kind="joint",
            reason=reason or "joint trajectory blocked",
            min_clearance_m=None if not math.isfinite(worst_clr) else worst_clr,
            reachable=True,
        )

    def plan(
        self,
        arm: str,
        q_start: np.ndarray,
        target_flange: Pose,
        *,
        path: str = "auto",
        other_joints: Optional[np.ndarray] = None,
        min_clearance_m: float = DEFAULT_BIMANUAL_CLEARANCE_M,
        step_m: float = MAX_STEP_M,
        split_jaws: bool = False,
        left_opening: float = 0.55,
        right_opening: float = 0.55,
    ) -> TrajectoryPlan:
        norm_path = "line" if str(path).lower() == "linear" else str(path).lower()
        jaw_kw = {
            "split_jaws": split_jaws,
            "left_opening": left_opening,
            "right_opening": right_opening,
        }
        if norm_path == "line":
            return self.plan_line(
                arm,
                q_start,
                target_flange,
                other_joints=other_joints,
                step_m=step_m,
                min_clearance_m=min_clearance_m,
                **jaw_kw,
            )
        if norm_path == "joint":
            return self.plan_joint(
                arm, q_start, target_flange, other_joints=other_joints, min_clearance_m=min_clearance_m, **jaw_kw
            )
        # Auto mode: prefer straight Cartesian line; fall back to collision-checked joint/arc path.
        line_plan = self.plan_line(
            arm,
            q_start,
            target_flange,
            other_joints=other_joints,
            step_m=step_m,
            min_clearance_m=min_clearance_m,
            **jaw_kw,
        )
        if line_plan.ok:
            return line_plan
        joint_plan = self.plan_joint(
            arm, q_start, target_flange, other_joints=other_joints, min_clearance_m=min_clearance_m, **jaw_kw
        )
        if joint_plan.ok:
            return joint_plan
        return joint_plan

    def plan_bimanual(
        self,
        q_starts: Mapping[str, np.ndarray],
        targets: Mapping[str, Pose],
        *,
        paths: Optional[Mapping[str, str]] = None,
        step_m: Optional[Mapping[str, float]] = None,
        min_clearance_m: float = DEFAULT_BIMANUAL_CLEARANCE_M,
    ) -> tuple[bool, dict[str, tuple[np.ndarray, ...]], Optional[str], float]:
        """Atomically plan and time-synchronously collision-check both arms together."""
        paths = paths or {}
        step_map = step_m or {}
        plans: dict[str, TrajectoryPlan] = {}
        for arm in ARMS:
            if arm in targets:
                p = self.plan(
                    arm,
                    q_starts[arm],
                    targets[arm],
                    path=paths.get(arm, "auto"),
                    other_joints=None,
                    min_clearance_m=min_clearance_m,
                    step_m=float(step_map.get(arm, MAX_STEP_M)),
                )
                if not p.ok:
                    return False, {}, f"{arm}: {p.reason}", float("nan")
                plans[arm] = p
        max_len = max((len(p.waypoints) for p in plans.values()), default=0)
        if max_len == 0:
            return True, {a: () for a in ARMS}, None, float("inf")
        synced: dict[str, list[np.ndarray]] = {}
        for arm in ARMS:
            if arm in plans:
                seq = list(plans[arm].waypoints)
                while len(seq) < max_len:
                    seq.append(seq[-1])
                synced[arm] = seq
            else:
                q_hold = np.asarray(q_starts[arm], dtype=np.float64)
                synced[arm] = [q_hold for _ in range(max_len)]
        worst_clr = float("inf")
        for k in range(max_len):
            clr = float(bimanual_clearance(self.model, synced["left"][k], synced["right"][k])["clearance_m"])
            if clr < worst_clr:
                worst_clr = clr
            if clr < min_clearance_m:
                return (
                    False,
                    {},
                    f"time-synchronized bimanual clearance violated at step {k + 1}/{max_len} ({clr * 1000.0:.1f} mm)",
                    worst_clr,
                )
        return True, {arm: tuple(synced[arm]) for arm in ARMS}, None, worst_clr
