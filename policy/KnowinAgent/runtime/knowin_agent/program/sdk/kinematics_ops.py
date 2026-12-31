"""Rigid-body SO(3) frame solvers, reachability preflight, and active wrist-view planning."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from knowin_agent.core.se3 import Pose, axis_angle_to_rot, finite_vector, quat_from_rot
from knowin_agent.robot_model.arx_x5 import ARMS, gripper_orientation
from knowin_agent.runtime.engine import RobotRuntime


def build_kinematics_ops(rt: RobotRuntime) -> dict[str, Callable[..., Any]]:
    """Build SO(3) rigid-body transforms and zero-action kinematic pre-check primitives."""

    def gripper_rotation(yaw: float, pitch: float = 90.0, roll: float = 0.0) -> np.ndarray:
        """3x3 flange rotation matrix ``Rz(90 + yaw) @ Ry(pitch) @ Rx(roll)`` (degrees)."""
        return gripper_orientation(float(yaw), float(pitch), float(roll))

    def quat_from_ypr(yaw: float = 0.0, pitch: float = 90.0, roll: float = 0.0) -> list[float]:
        """Unit ``[w, x, y, z]`` quaternion from ARX-X5 ``(yaw, pitch, roll)`` degrees."""
        return [round(float(v), 6) for v in quat_from_rot(gripper_rotation(yaw, pitch, roll))]

    def axis_rotation(axis: Sequence[float], angle_deg: float) -> np.ndarray:
        """3x3 Rodrigues rotation matrix about ``axis`` by ``angle_deg``."""
        return axis_angle_to_rot(axis, math.radians(float(angle_deg)))

    def frame_from_landmarks(
        origin_xyz: Sequence[float],
        x_point_xyz: Sequence[float],
        xy_plane_point_xyz: Sequence[float],
    ) -> dict[str, Any]:
        """Build a right-handed orthonormal 3D frame from 3 non-collinear landmarks."""
        o = finite_vector(origin_xyz, 3, "origin_xyz")
        px = finite_vector(x_point_xyz, 3, "x_point_xyz")
        py = finite_vector(xy_plane_point_xyz, 3, "xy_plane_point_xyz")
        ex = px - o
        nx = float(np.linalg.norm(ex))
        if nx < 1e-6:
            raise ValueError("origin and x_point coincide")
        ex /= nx
        ez = np.cross(ex, py - o)
        nz = float(np.linalg.norm(ez))
        if nz < 1e-6:
            raise ValueError("landmarks are collinear")
        ez /= nz
        ey = np.cross(ez, ex)
        rot = np.column_stack([ex, ey, ez])
        return {
            "origin_xyz": [round(float(v), 4) for v in o],
            "rotation": rot,
            "quaternion": [round(float(v), 6) for v in quat_from_rot(rot)],
        }

    def solve_rigid_pose(
        arm: str,
        current_feature_xyz: Sequence[float],
        current_feature_rot: np.ndarray,
        target_feature_xyz: Sequence[float],
        target_feature_rot: np.ndarray,
        *,
        frame: str = "grasp",
    ) -> dict[str, Any]:
        """Exact rigid-body grasp-invariant solver: given a held object's current and target
        pose ``(xyz, R)``, compute the required arm ``(xyz, quaternion)`` maintaining rigid grasp."""
        p_cur = finite_vector(current_feature_xyz, 3, "current_feature_xyz")
        r_cur = np.asarray(current_feature_rot, dtype=np.float64)
        p_tgt = finite_vector(target_feature_xyz, 3, "target_feature_xyz")
        r_tgt = np.asarray(target_feature_rot, dtype=np.float64)
        if r_cur.shape != (3, 3) or r_tgt.shape != (3, 3):
            raise ValueError("rotation matrices must be 3x3")
        r_delta = r_tgt @ r_cur.T
        ee_cur = rt.grasp_pose(arm) if frame == "grasp" else rt.obs.arms[arm].ee_pose
        r_ee_tgt = r_delta @ ee_cur.rotation()
        p_ee_tgt = p_tgt + r_delta @ (ee_cur.position - p_cur)
        q_tgt = quat_from_rot(r_ee_tgt)
        flange_tgt = rt.target_flange_pose(p_ee_tgt, quaternion=q_tgt, frame=frame, arm=arm)
        reach = rt.planner.check_reach(arm, flange_tgt, seed=rt.obs.arms[arm].joints)
        return {
            "arm": arm,
            "frame": frame,
            "xyz": [round(float(v), 4) for v in p_ee_tgt],
            "quaternion": [round(float(v), 6) for v in q_tgt],
            "rotation": r_ee_tgt,
            "reachable": reach["reachable"],
            "joint_travel_deg": reach["joint_travel_deg"],
        }

    def check_reach(
        xyz: Any,
        *,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        frame: str = "grasp",
        arms: Sequence[str] = ARMS,
    ) -> dict[str, dict[str, Any]]:
        """Zero-action IK reachability pre-check for one or both arms."""
        pos = rt.memory.resolve_xyz(xyz)
        out: dict[str, dict[str, Any]] = {}
        for arm in arms:
            flange = rt.target_flange_pose(
                pos, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm
            )
            out[arm] = rt.planner.check_reach(
                arm,
                flange,
                seed=rt.obs.arms[arm].joints,
                grasp_xyz=pos,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                frame=frame,
            )
        return out

    def preflight_route(
        arm: str,
        points: Sequence[Any],
        *,
        yaw: Optional[float] = None,
        yaws: Optional[Sequence[float]] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        frame: str = "grasp",
    ) -> dict[str, Any]:
        """Zero-action reachability check along an entire sequence of waypoints; selects lowest-travel yaw."""
        cand_yaws = list(yaws) if yaws is not None else [yaw]
        best: Optional[dict[str, Any]] = None
        for y in cand_yaws:
            seed = rt.obs.arms[arm].joints.copy()
            total_travel = 0.0
            all_ok = True
            per_pt: list[dict[str, Any]] = []
            for pt in points:
                flange = rt.target_flange_pose(pt, yaw=y, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm)
                sol, dp, da = rt.planner.solve_ik(arm, flange, seed=seed)
                if sol is None:
                    all_ok = False
                    diag_reason, surf_margin = rt.planner.diagnose_ik_failure(arm, flange, seed, dp, da)
                    entry: dict[str, Any] = {"reachable": False, "miss_mm": round(dp * 1000.0, 1), "reason": diag_reason}
                    if surf_margin is not None:
                        entry["surface_margin_mm"] = round(surf_margin * 1000.0, 1)
                    per_pt.append(entry)
                    break
                step_deg = float(math.degrees(np.linalg.norm(sol - seed)))
                total_travel += step_deg
                seed = sol
                per_pt.append({"reachable": True, "step_deg": round(step_deg, 1)})
            cand = {
                "reachable": all_ok,
                "yaw": y,
                "total_travel_deg": round(total_travel, 1) if all_ok else None,
                "waypoints": per_pt,
            }
            if all_ok:
                pts_xyz = [rt.memory.resolve_xyz(pt) for pt in points]
                hang_m, rad_m = rt.motion.held_envelope(arm)
                clr = rt.ledger.check_swept_path(pts_xyz, held_hang_m=hang_m, held_radius_m=rad_m)
                cand["obstacles_clear"] = clr["clear"]
                if not clr["clear"]:
                    cand["obstacle_conflicts"] = clr["conflicts"]
                    cand["recommended_transit_z"] = clr["recommended_transit_z"]
            if all_ok and (best is None or not best["reachable"] or cand["total_travel_deg"] < best["total_travel_deg"]):
                best = cand
            elif best is None:
                best = cand
        return best or {"reachable": False, "waypoints": []}

    def inter_arm_clearance(
        q_left: Optional[Sequence[float]] = None,
        q_right: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Exact signed 6-link capsule clearance between left and right arms."""
        ql = rt.obs.arms["left"].joints if q_left is None else finite_vector(q_left, 6, "q_left")
        qr = rt.obs.arms["right"].joints if q_right is None else finite_vector(q_right, 6, "q_right")
        return rt.planner.inter_arm_clearance(ql, qr)

    def observer_view_candidates(
        arm: str,
        target_xyz: Any,
        *,
        distances_m: Sequence[float] = (0.18, 0.24, 0.30),
        pitches_deg: Sequence[float] = (45.0, 65.0, 85.0),
        azimuths_deg: Sequence[float] = (-45.0, 0.0, 45.0, -90.0, 90.0),
    ) -> list[dict[str, Any]]:
        """Zero-action reachable wrist-camera observer poses aimed at ``target_xyz``, sorted by joint travel."""
        tgt = rt.memory.resolve_xyz(target_xyz)
        seed = rt.obs.arms[arm].joints
        other = "right" if arm == "left" else "left"
        q_other = rt.obs.arms[other].joints
        cands: list[dict[str, Any]] = []
        for dist in distances_m:
            for pitch in pitches_deg:
                for az in azimuths_deg:
                    rot = gripper_orientation(float(az), float(pitch), 0.0)
                    # Back off from the target against the flange approach axis (flange x) so the view aims at it.
                    flange_pos = tgt - float(dist) * rot[:, 0]
                    flange = Pose.from_rot_pos(rot, flange_pos)
                    sol, _, _ = rt.planner.solve_ik(arm, flange, seed=seed)
                    if sol is None:
                        continue
                    ql, qr = (sol, q_other) if arm == "left" else (q_other, sol)
                    clr = float(rt.planner.inter_arm_clearance(ql, qr)["clearance_m"])
                    if clr < 0.015:
                        continue
                    travel = float(math.degrees(np.linalg.norm(sol - seed)))
                    cands.append({
                        "arm": arm,
                        "flange_xyz": [round(float(v), 4) for v in flange_pos],
                        "yaw": round(float(az), 1),
                        "pitch": round(float(pitch), 1),
                        "distance_m": round(float(dist), 3),
                        "joint_travel_deg": round(travel, 1),
                        "clearance_m": round(clr, 4),
                    })
        cands.sort(key=lambda c: c["joint_travel_deg"])
        return cands[:8]

    return {
        "gripper_rotation": gripper_rotation,
        "quat_from_ypr": quat_from_ypr,
        "axis_rotation": axis_rotation,
        "frame_from_landmarks": frame_from_landmarks,
        "solve_rigid_pose": solve_rigid_pose,
        "anchor_rigid_target": solve_rigid_pose,
        "check_reach": check_reach,
        "preflight_route": preflight_route,
        "inter_arm_clearance": inter_arm_clearance,
        "observer_view_candidates": observer_view_candidates,
    }
