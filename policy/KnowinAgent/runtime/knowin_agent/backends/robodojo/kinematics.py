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

from knowin_agent.core.se3 import Pose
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
        return self.model.ik(arm, target_flange, seed=seed, check_surface=check_surface)

    def diagnose_ik_failure(
        self,
        arm: str,
        target_flange: Pose,
        seed: Optional[Sequence[float] | np.ndarray],
        dp: float,
        da: float,
    ) -> tuple[str, Optional[float]]:
        """Distinguish support-surface clipping from genuine kinematic unreachability."""
        if dp <= 1e-3 and da <= 6e-3:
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
    ) -> dict:
        return bimanual_clearance(self.model, q_left, q_right)

    def _check_sequence_bimanual(
        self,
        arm: str,
        seq: Sequence[np.ndarray],
        other_joints: Optional[np.ndarray],
        min_clearance_m: float,
    ) -> tuple[bool, float]:
        if other_joints is None:
            return True, float("inf")
        other_q = np.asarray(other_joints, dtype=np.float64)
        worst = float("inf")
        for q in seq:
            ql, qr = (q, other_q) if arm == "left" else (other_q, q)
            clr = float(bimanual_clearance(self.model, ql, qr)["clearance_m"])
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
    ) -> TrajectoryPlan:
        """Plan a Cartesian straight-line + SO(3) geodesic path with IK at every waypoint."""
        q0 = np.asarray(q_start, dtype=np.float64)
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
                return TrajectoryPlan(
                    ok=False,
                    path_kind="line",
                    reason=reason_str,
                    reachable=(k < n_steps),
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
        ok_clr, worst_clr = self._check_sequence_bimanual(arm, waypoints, other_joints, min_clearance_m)
        if not ok_clr:
            return TrajectoryPlan(
                ok=False,
                path_kind="line",
                reason=f"bimanual clearance violated ({worst_clr * 1000.0:.1f} mm < {min_clearance_m * 1000.0:.1f} mm)",
                min_clearance_m=worst_clr,
                reachable=True,
            )
        return TrajectoryPlan(ok=True, path_kind="line", waypoints=tuple(waypoints), min_clearance_m=worst_clr)

    def _interpolate_joints(self, q_a: np.ndarray, q_b: np.ndarray, max_step_rad: float) -> list[np.ndarray]:
        dq = q_b - q_a
        n = max(1, int(math.ceil(float(np.max(np.abs(dq))) / max(1e-3, max_step_rad))))
        return [q_a + (k / n) * dq for k in range(1, n + 1)]

    def _validate_joint_seq(
        self,
        arm: str,
        seq: Sequence[np.ndarray],
        z_floor: float,
        other_joints: Optional[np.ndarray],
        min_clearance_m: float,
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
                clr = float(bimanual_clearance(self.model, ql, qr)["clearance_m"])
                if clr < worst_clr:
                    worst_clr = clr
                if clr < min_clearance_m:
                    return False, f"bimanual clearance violated ({clr * 1000.0:.1f} mm)", worst_clr
        return True, None, worst_clr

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
    ) -> TrajectoryPlan:
        """Plan a collision- and surface-checked joint path, with automatic elevated clear-arc fallback."""
        q0 = np.asarray(q_start, dtype=np.float64)
        # Prevent soft-limit contact overshoot (~0.002-0.05 rad) from deadlocking joint-space recovery.
        q0_clamped = np.clip(q0, LOWER_LIMITS, UPPER_LIMITS)
        if float(np.max(np.abs(q0 - q0_clamped))) <= 0.06:
            q0 = q0_clamped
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
        ok, reason, worst_clr = self._validate_joint_seq(arm, direct, z_floor, other_joints, min_clearance_m)
        if ok:
            return TrajectoryPlan(ok=True, path_kind="joint", waypoints=tuple(direct), min_clearance_m=worst_clr)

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
                ok2, _, clr2 = self._validate_joint_seq(arm, combined, z_floor, other_joints, min_clearance_m)
                if ok2:
                    return TrajectoryPlan(
                        ok=True,
                        path_kind="joint_arc",
                        waypoints=tuple(combined),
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
                    arm, direct, open_air_floor, other_joints, min_clearance_m
                )
                if ok_air:
                    return TrajectoryPlan(
                        ok=True,
                        path_kind="joint",
                        waypoints=tuple(direct),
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
    ) -> TrajectoryPlan:
        norm_path = "line" if str(path).lower() == "linear" else str(path).lower()
        if norm_path == "line":
            return self.plan_line(
                arm, q_start, target_flange, other_joints=other_joints, step_m=step_m, min_clearance_m=min_clearance_m
            )
        if norm_path == "joint":
            return self.plan_joint(
                arm, q_start, target_flange, other_joints=other_joints, min_clearance_m=min_clearance_m
            )
        # Auto mode: prefer straight Cartesian line; fall back to collision-checked joint/arc path.
        line_plan = self.plan_line(
            arm, q_start, target_flange, other_joints=other_joints, step_m=step_m, min_clearance_m=min_clearance_m
        )
        if line_plan.ok:
            return line_plan
        joint_plan = self.plan_joint(
            arm, q_start, target_flange, other_joints=other_joints, min_clearance_m=min_clearance_m
        )
        if joint_plan.ok:
            return joint_plan
        return line_plan if not joint_plan.reachable else joint_plan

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
