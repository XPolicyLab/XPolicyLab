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

    def _shortest_arc_rot(u_from: Sequence[float], u_to: Sequence[float]) -> np.ndarray:
        a = finite_vector(u_from, 3, "feature_axis")
        b = finite_vector(u_to, 3, "target_axis")
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            raise ValueError("feature_axis and target_axis must be non-zero")
        a, b = a / na, b / nb
        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        if dot > 1.0 - 1e-9:
            return np.eye(3, dtype=np.float64)
        if dot < -1.0 + 1e-7:
            ref = np.array([1.0, 0.0, 0.0]) if abs(float(a[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
            ortho = np.cross(a, ref)
            ortho /= float(np.linalg.norm(ortho))
            return axis_angle_to_rot(ortho, math.pi)
        cross = np.cross(a, b)
        axis = cross / float(np.linalg.norm(cross))
        return axis_angle_to_rot(axis, math.acos(dot))

    def bind_tool_point(
        arm: str,
        world_xyz: Any,
        *,
        axis_world: Optional[Sequence[float]] = None,
        name: str = "tool_point",
    ) -> dict[str, Any]:
        """Bind a live-measured 3D working point on a held tool/object rigidly to ``arm`` (0 ticks).

        Once bound, ``move_to(..., frame='tool')``, ``dynamic_strike(..., frame='tool')``,
        ``push_planar(..., frame='tool')``, ``place(..., frame='tool')``, and ``preview_plan``
        all place and preview this exact held feature point with zero lever-arm drift.
        Automatically cleared when ``arm``'s gripper opens.
        """
        return rt.bind_tool_point(arm, world_xyz, axis_world=axis_world, name=name)

    def clear_tool_point(arm: Optional[str] = None) -> dict[str, Any]:
        """Clear bound held-tool working point(s) on ``arm`` (or both arms if ``arm=None``)."""
        return rt.clear_tool_point(arm)

    def move_feature(
        arm: str,
        feature_xyz: Any,
        target_xyz: Any,
        *,
        feature_axis: Optional[Sequence[float]] = None,
        target_axis: Optional[Sequence[float]] = None,
        tilt_axis: Optional[Sequence[float]] = None,
        tilt_deg: float = 0.0,
        execute: bool = False,
        path: str = "auto",
        slow_mode: bool = False,
        allow_contact: bool = False,
        avoid_obstacles: bool = True,
        step_m: Optional[float] = None,
        settle_ticks: Optional[int] = None,
        label: str = "move_feature",
    ) -> dict[str, Any]:
        """Object-centric rigid-body solver (and optional 1-call executor) placing a held feature at ``target_xyz``.

        Given a world-measured point ``feature_xyz`` on a held tool/object (or ``'tool'`` to use ``bind_tool_point``),
        computes the exact arm pose that lands ``feature_xyz`` at ``target_xyz``, optionally aligning
        ``feature_axis -> target_axis`` (shortest 3D arc) and/or tilting by ``tilt_deg`` about ``tilt_axis``
        through ``target_xyz`` with zero lever-arm drift. Pass ``execute=True`` to move immediately.
        """
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        if (feature_axis is None) != (target_axis is None):
            raise ValueError("supply both feature_axis and target_axis, or neither")
        if isinstance(feature_xyz, str) and feature_xyz.strip().lower() == "tool":
            tp = rt.tool_point(arm)
            if tp is None:
                raise ValueError(f"no tool point bound on {arm!r}; pass explicit feature_xyz or call bind_tool_point")
            p_from = tp
        else:
            p_from = rt.memory.resolve_xyz(feature_xyz)
        p_to = rt.memory.resolve_xyz(target_xyz)

        ee_cur = rt.obs.arms[arm].ee_pose
        r_delta = np.eye(3, dtype=np.float64)
        if feature_axis is not None and target_axis is not None:
            r_delta = _shortest_arc_rot(feature_axis, target_axis) @ r_delta
        if abs(float(tilt_deg)) > 1e-9:
            if tilt_axis is None:
                raise ValueError("tilt_axis is required when tilt_deg is non-zero")
            r_delta = axis_angle_to_rot(tilt_axis, math.radians(float(tilt_deg))) @ r_delta

        r_flange_tgt = r_delta @ ee_cur.rotation()
        p_flange_tgt = p_to + r_delta @ (ee_cur.position - p_from)
        flange_tgt = Pose.from_rot_pos(r_flange_tgt, p_flange_tgt)
        grasp_tgt = rt.planner.model.grasp_pose_from_flange(flange_tgt)
        q_tgt = quat_from_rot(r_flange_tgt)
        reach = rt.planner.check_reach(arm, flange_tgt, seed=rt.obs.arms[arm].joints, grasp_xyz=p_to)

        out: dict[str, Any] = {
            "arm": arm,
            "feature_from_xyz": [round(float(v), 4) for v in p_from],
            "feature_target_xyz": [round(float(v), 4) for v in p_to],
            "grasp_xyz": [round(float(v), 4) for v in grasp_tgt.position],
            "flange_xyz": [round(float(v), 4) for v in p_flange_tgt],
            "quaternion": [round(float(v), 6) for v in q_tgt],
            "reachable": reach["reachable"],
            "joint_travel_deg": reach["joint_travel_deg"],
        }
        if not reach["reachable"] and reach.get("variants"):
            out["reachable_alternatives"] = reach["variants"]
        if execute:
            extra_kw: dict[str, Any] = {}
            if step_m is not None:
                extra_kw["step_m"] = float(step_m)
            if settle_ticks is not None:
                extra_kw["settle_ticks"] = int(settle_ticks)
            mv = rt.motion.move_to(
                arm,
                flange_tgt,
                path=path,
                avoid_obstacles=avoid_obstacles,
                slow_mode=slow_mode,
                allow_contact=allow_contact,
                allow_yaw_flip=False,
                label=label,
                **extra_kw,
            )
            ee_after = rt.obs.arms[arm].ee_pose
            local_feat = ee_cur.rotation().T @ (p_from - ee_cur.position)
            feat_after = ee_after.position + ee_after.rotation() @ local_feat
            out["execution"] = mv
            out["status"] = mv["status"]
            out["reached_feature_xyz"] = [round(float(v), 4) for v in feat_after]
            out["feature_error_mm"] = round(float(np.linalg.norm(feat_after - p_to)) * 1000.0, 2)
        return out

    def check_reach(
        xyz: Any,
        *,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
        arms: Sequence[str] = ARMS,
    ) -> dict[str, dict[str, Any]]:
        """Zero-action IK reachability pre-check for one or both arms (supports ``frame='tool'`` / ``tool_point_xyz``)."""
        pos = rt.memory.resolve_xyz(xyz)
        out: dict[str, dict[str, Any]] = {}
        for arm in arms:
            if (frame == "tool" and rt.tool_point(arm) is None and tool_point_xyz is None):
                out[arm] = {"reachable": False, "joint_travel_deg": None, "reason": f"no tool point bound on {arm}", "variants": []}
                continue
            flange = rt.target_flange_pose_with_ceiling(
                arm,
                pos,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                quaternion=quaternion,
                frame=frame,
                tool_point_xyz=tool_point_xyz,
                seed=rt.obs.arms[arm].joints,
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

    def reachable_alternatives(
        xyz: Any,
        *,
        arm: Optional[str] = None,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
    ) -> Any:
        """Zero-action scan of nearby reachable ``(pitch, yaw, roll)`` orientation alternatives at ``xyz``."""
        arms_q: Sequence[str] = (arm,) if arm is not None else ARMS
        res = check_reach(
            xyz,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            frame=frame,
            tool_point_xyz=tool_point_xyz,
            arms=arms_q,
        )
        per_arm: dict[str, list[dict[str, Any]]] = {}
        for a in arms_q:
            info = res.get(a) or {}
            alts = list(info.get("variants") or info.get("reachable_alternatives") or [])
            if info.get("reachable") is True and not alts:
                alts = [
                    {
                        "pitch": round(float(pitch), 1),
                        "yaw": round(float(yaw if yaw is not None else 0.0), 1),
                        "roll": round(float(roll), 1),
                        "joint_travel_deg": info.get("joint_travel_deg"),
                    }
                ]
            per_arm[a] = alts
        return per_arm[arm] if arm is not None else per_arm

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
        tool_point_xyz: Optional[Any] = None,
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
                flange = rt.target_flange_pose_with_ceiling(
                    arm,
                    pt,
                    yaw=y,
                    pitch=pitch,
                    roll=roll,
                    quaternion=quaternion,
                    frame=frame,
                    tool_point_xyz=tool_point_xyz,
                    seed=seed,
                )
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
        *,
        left_opening: Optional[float] = None,
        right_opening: Optional[float] = None,
        split_jaws: bool = False,
    ) -> dict[str, Any]:
        """Exact signed 6-link capsule clearance (plus true dual-jaw ``jaw_clearance_m`` and ``body_clearance_m``)."""
        ql = rt.obs.arms["left"].joints if q_left is None else finite_vector(q_left, 6, "q_left")
        qr = rt.obs.arms["right"].joints if q_right is None else finite_vector(q_right, 6, "q_right")
        lo = float(rt.obs.arms["left"].gripper_opening) if left_opening is None else float(left_opening)
        ro = float(rt.obs.arms["right"].gripper_opening) if right_opening is None else float(right_opening)
        return rt.planner.inter_arm_clearance(
            ql, qr, split_jaws=split_jaws, left_opening=lo, right_opening=ro
        )

    def observer_view_candidates(
        arm: str,
        target_xyz: Any,
        *,
        distances_m: Sequence[float] = (0.24, 0.30, 0.36),
        pitches_deg: Sequence[float] = (45.0, 65.0, 85.0),
        azimuths_deg: Sequence[float] = (-45.0, 0.0, 45.0, -90.0, 90.0),
    ) -> list[dict[str, Any]]:
        """Zero-action reachable wrist-camera observer poses aimed at ``target_xyz``, sorted by joint travel."""
        tgt = rt.memory.resolve_xyz(target_xyz)
        seed = rt.obs.arms[arm].joints
        other = "right" if arm == "left" else "left"
        q_other = rt.obs.arms[other].joints
        other_holding = bool(getattr(rt.motion, "_holding_intent", {}).get(other, False))
        other_grasp = rt.grasp_point(other)
        cands: list[dict[str, Any]] = []
        for dist in distances_m:
            for pitch in pitches_deg:
                for az in azimuths_deg:
                    rot = gripper_orientation(float(az), float(pitch), 0.0)
                    # Back off from the target against the flange approach axis (flange x) so the view aims at it.
                    flange_pos = tgt - float(dist) * rot[:, 0]
                    flange = Pose.from_rot_pos(rot, flange_pos)
                    tip_pos = rt.planner.model.tip_position(flange)
                    if float(np.linalg.norm(tip_pos - tgt)) < 0.065:
                        continue
                    grasp_pos = rt.planner.model.grasp_pose_from_flange(flange).position
                    if other_holding and float(np.linalg.norm(grasp_pos - other_grasp)) < 0.16:
                        continue
                    sol, _, _ = rt.planner.solve_ik(arm, flange, seed=seed)
                    if sol is None:
                        continue
                    ql, qr = (sol, q_other) if arm == "left" else (q_other, sol)
                    clr = float(rt.planner.inter_arm_clearance(ql, qr)["clearance_m"])
                    if clr < (0.035 if other_holding else 0.015):
                        continue
                    travel = float(math.degrees(np.linalg.norm(sol - seed)))
                    cands.append({
                        "arm": arm,
                        "flange_xyz": [round(float(v), 4) for v in flange_pos],
                        "grasp_xyz": [round(float(v), 4) for v in grasp_pos],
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
        "bind_tool_point": bind_tool_point,
        "clear_tool_point": clear_tool_point,
        "move_feature": move_feature,
        "check_reach": check_reach,
        "reachable_alternatives": reachable_alternatives,
        "preflight_route": preflight_route,
        "inter_arm_clearance": inter_arm_clearance,
        "observer_view_candidates": observer_view_candidates,
    }
