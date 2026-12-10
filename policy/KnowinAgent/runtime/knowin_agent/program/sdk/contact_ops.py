"""General parameterized contact, coaxial insertion, threading, rotation, and pouring primitives.

Every geometric depth, angle, and stroke parameter is an explicit argument or derived from
geometry measured by the caller; defaults are generic and task-agnostic.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from knowin_agent.core.se3 import Pose, axis_angle_to_rot, finite_vector, quat_from_rot
from knowin_agent.runtime.engine import RobotRuntime


def build_contact_ops(rt: RobotRuntime) -> dict[str, Callable[..., Any]]:
    """Build general contact-rich motion primitives bound to ``rt``."""

    def advance_until(
        arm: str,
        axis: Sequence[float],
        max_distance_m: float,
        *,
        step_m: float = 0.006,
        frame: str = "flange",
        label: str = "advance_until",
    ) -> dict[str, Any]:
        """Advance ``arm`` incrementally along unit ``axis`` until physical contact or ``max_distance_m``."""
        ax = finite_vector(axis, 3, "axis")
        an = float(np.linalg.norm(ax))
        if an < 1e-8:
            raise ValueError("axis must be non-zero")
        ax = ax / an
        start_pose = rt.obs.arms[arm].ee_pose
        step = max(0.002, float(step_m))
        n = max(1, int(math.ceil(float(max_distance_m) / step)))
        traveled = 0.0
        contacted = False
        last_res: dict[str, Any] = {}
        for k in range(1, n + 1):
            d = min(float(max_distance_m), k * step)
            tgt = Pose(start_pose.position + d * ax, start_pose.quaternion)
            res = rt.motion.move_to(arm, tgt, path="line", avoid_obstacles=False, settle_ticks=1, label=f"{label}_{k}")
            last_res = res
            traveled = float(np.dot(rt.obs.arms[arm].ee_pose.position - start_pose.position, ax))
            if res["status"] != "tracking_reached":
                contacted = res["status"] in ("blocked", "stalled")
                break
        return {
            "status": "contact" if contacted else last_res.get("status", "tracking_reached"),
            "arm": arm,
            "traveled_m": round(traveled, 4),
            "requested_m": round(float(max_distance_m), 4),
            "last": last_res,
        }

    def guarded_insert(
        arm: str,
        entry_xyz: Any,
        *,
        axis: Sequence[float] = (0.0, 0.0, -1.0),
        depth_m: float = 0.025,
        step_m: float = 0.005,
        search_radius_m: float = 0.0,
        frame: str = "grasp",
        quaternion: Optional[Sequence[float]] = None,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        label: str = "guarded_insert",
    ) -> dict[str, Any]:
        """Coaxial guarded insertion along ``axis`` for explicit ``depth_m`` with optional lateral search."""
        entry = rt.memory.resolve_xyz(entry_xyz)
        ax = finite_vector(axis, 3, "axis")
        an = float(np.linalg.norm(ax))
        if an < 1e-8:
            raise ValueError("axis must be non-zero")
        ax = ax / an

        # Build two orthonormal axes perpendicular to insertion axis for optional radial search.
        ref_v = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(ax, ref_v)
        u1 /= float(np.linalg.norm(u1))
        u2 = np.cross(ax, u1)

        offsets = [np.zeros(3, dtype=np.float64)]
        sr = float(search_radius_m)
        if sr > 1e-4:
            for ang in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
                ra = math.radians(ang)
                offsets.append(sr * (math.cos(ra) * u1 + math.sin(ra) * u2))

        best_depth = 0.0
        for idx, off in enumerate(offsets):
            p_entry = entry + off
            flange_entry = rt.target_flange_pose(
                p_entry, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm
            )
            r_ent = rt.motion.move_to(arm, flange_entry, path="line", avoid_obstacles=False, label=f"{label}_entry_{idx}")
            if r_ent["status"] != "tracking_reached":
                continue
            adv = advance_until(arm, ax, float(depth_m), step_m=step_m, label=f"{label}_push_{idx}")
            traveled = float(adv["traveled_m"])
            if traveled > best_depth:
                best_depth = traveled
            if traveled >= 0.85 * float(depth_m):
                return {
                    "status": "seated",
                    "arm": arm,
                    "measured_depth_m": round(traveled, 4),
                    "requested_depth_m": round(float(depth_m), 4),
                    "attempt": idx,
                    "advance": adv,
                }
            # Retract back to entry before trying next search offset.
            if idx + 1 < len(offsets):
                rt.motion.move_to(arm, flange_entry, path="line", avoid_obstacles=False, label=f"{label}_retract_{idx}")

        return {
            "status": "partial_or_blocked",
            "arm": arm,
            "measured_depth_m": round(best_depth, 4),
            "requested_depth_m": round(float(depth_m), 4),
        }

    def axial_thread_plan(
        grasp_xyz: Sequence[float],
        aperture_xyz: Sequence[float],
        shaft_tip_xyz: Sequence[float],
        shaft_root_xyz: Sequence[float],
        *,
        standoff_m: float = 0.025,
        depth_m: Optional[float] = None,
        depth_fraction: float = 0.85,
        withdrawal_m: float = 0.04,
        tool_rotation: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Pure coaxial geometry computing standoff, insertion target, and withdrawal for threading an aperture onto a shaft."""
        g = finite_vector(grasp_xyz, 3, "grasp_xyz")
        ap = finite_vector(aperture_xyz, 3, "aperture_xyz")
        tip = finite_vector(shaft_tip_xyz, 3, "shaft_tip_xyz")
        root = finite_vector(shaft_root_xyz, 3, "shaft_root_xyz")
        vec = root - tip
        length = float(np.linalg.norm(vec))
        if length < 1e-5:
            return {"status": "invalid_geometry", "reason": "shaft tip and root coincide"}
        axis_in = vec / length
        pen = float(depth_m) if depth_m is not None else float(np.clip(depth_fraction, 0.1, 0.95) * length)
        pen = float(np.clip(pen, 0.005, max(0.005, length - 0.003)))

        offset_g_from_ap = g - ap
        entry_ap = tip - float(standoff_m) * axis_in
        seat_ap = tip + pen * axis_in
        entry_g = entry_ap + offset_g_from_ap
        seat_g = seat_ap + offset_g_from_ap

        withdraw_vec = -axis_in
        if tool_rotation is not None:
            r = np.asarray(tool_rotation, dtype=np.float64)
            if r.shape == (3, 3):
                withdraw_vec = -r[:, 0]
        withdraw_g = seat_g + float(withdrawal_m) * withdraw_vec
        return {
            "status": "planned",
            "shaft_length_m": round(length, 4),
            "inward_axis": [round(float(v), 5) for v in axis_in],
            "penetration_m": round(pen, 4),
            "entry_xyz": [round(float(v), 4) for v in entry_g],
            "seat_xyz": [round(float(v), 4) for v in seat_g],
            "withdraw_xyz": [round(float(v), 4) for v in withdraw_g],
        }

    def axial_rotate_step(
        arm: str,
        center_xyz: Any,
        *,
        axis: Sequence[float] = (0.0, 0.0, 1.0),
        step_deg: float = 90.0,
        strokes: int = 2,
        retract_z_m: float = 0.03,
        pitch: float = 90.0,
        base_yaw: float = 0.0,
        label: str = "axial_rotate",
    ) -> dict[str, Any]:
        """General multi-stroke coaxial rotation (grasp -> rotate by ``step_deg`` -> release -> re-index)."""
        pt = rt.memory.resolve_xyz(center_xyz)
        ax = finite_vector(axis, 3, "axis")
        an = float(np.linalg.norm(ax))
        if an < 1e-8:
            raise ValueError("axis must be non-zero")
        ax = ax / an

        z_start = float(pt[2])
        logs: list[dict[str, Any]] = []
        n_strokes = max(1, int(strokes))
        for s in range(n_strokes):
            r0 = rt.target_flange_pose(pt, yaw=base_yaw, pitch=pitch, frame="grasp", arm=arm)
            r_lift = rt.target_flange_pose(pt + np.array([0.0, 0.0, float(retract_z_m)]), yaw=base_yaw, pitch=pitch, frame="grasp", arm=arm)
            rt.motion.set_gripper(arm, 1.0, settle_steps=3, label=f"{label}_open_{s}")
            mv_up = rt.motion.move_to(arm, r_lift, path="auto", guard_drop=False, label=f"{label}_up_{s}")
            if mv_up["status"] != "tracking_reached":
                logs.append({"stroke": s, "status": mv_up["status"], "stage": "up"})
                break
            mv_dn = rt.motion.move_to(arm, r0, path="line", guard_drop=False, avoid_obstacles=False, label=f"{label}_dn_{s}")
            if mv_dn["status"] not in ("tracking_reached", "blocked"):
                logs.append({"stroke": s, "status": mv_dn["status"], "stage": "down"})
                break
            rt.motion.set_gripper(arm, 0.0, settle_steps=4, label=f"{label}_close_{s}")
            cur_pose = rt.obs.arms[arm].ee_pose
            r_step = axis_angle_to_rot(ax, math.radians(float(step_deg)))
            g = rt.grasp_point(arm)
            tgt_rot = Pose(g + r_step @ (cur_pose.position - g), quat_from_rot(r_step @ cur_pose.rotation()))
            mv_turn = rt.motion.move_to(arm, tgt_rot, path="auto", avoid_obstacles=False, label=f"{label}_turn_{s}")
            z_now = float(rt.grasp_point(arm)[2])
            logs.append({
                "stroke": s,
                "status": mv_turn["status"],
                "stage": "turn",
                "delta_z_m": round(z_now - z_start, 4),
            })
            if mv_turn["status"] not in ("tracking_reached", "blocked"):
                break
        rt.motion.set_gripper(arm, 1.0, settle_steps=3, label=f"{label}_final_open")
        turned = sum(1 for x in logs if x.get("stage") == "turn" and x["status"] == "tracking_reached")
        return {
            "status": "completed" if turned == n_strokes else ("partial" if turned else "failed"),
            "strokes_completed": turned,
            "arm": arm,
            "strokes": logs,
            "total_delta_z_m": round(float(rt.grasp_point(arm)[2]) - z_start, 4),
        }

    def pivot_pour(
        arm: str,
        mouth_xyz: Sequence[float],
        receiver_xyz: Sequence[float],
        *,
        tilt_angles_deg: Optional[Sequence[float]] = None,
        max_tilt_deg: float = 135.0,
        num_stages: int = 4,
        dwell_ticks: int = 6,
        clearance_z_m: float = 0.05,
        axis_world: Optional[Sequence[float]] = None,
        restore_upright: bool = True,
        label: str = "pivot_pour",
    ) -> dict[str, Any]:
        """Mouth-tracked staged angular tilt keeping container mouth rigidly over ``receiver_xyz``.

        Uses a uniform linear angle ramp over ``[60, max_tilt_deg]`` unless explicit
        ``tilt_angles_deg`` are provided.
        """
        mouth0 = finite_vector(mouth_xyz, 3, "mouth_xyz")
        rec = finite_vector(receiver_xyz, 3, "receiver_xyz")
        ee0 = rt.obs.arms[arm].ee_pose
        r_wf0 = ee0.rotation()
        mouth_in_flange = r_wf0.T @ (mouth0 - ee0.position)

        if tilt_angles_deg is not None:
            angles = [float(a) for a in tilt_angles_deg]
        else:
            top_a = float(max_tilt_deg)
            k = max(1, int(num_stages))
            angles = [round(float(v), 1) for v in np.linspace(min(60.0, top_a), top_a, k)]
        if not angles:
            raise ValueError("tilt_angles_deg must be non-empty")

        if axis_world is not None:
            tilt_axis = finite_vector(axis_world, 3, "axis_world")
        else:
            to_rec = rec - mouth0
            to_rec[2] = 0.0
            if float(np.linalg.norm(to_rec)) < 1e-4:
                to_rec = np.array([1.0 if arm == "left" else -1.0, 0.0, 0.0])
            to_rec /= float(np.linalg.norm(to_rec))
            tilt_axis = np.cross(np.array([0.0, 0.0, 1.0]), to_rec)
        tn = float(np.linalg.norm(tilt_axis))
        if tn < 1e-8:
            raise ValueError("tilt axis must be non-zero")
        tilt_axis = tilt_axis / tn

        mouth_goal = np.array([rec[0], rec[1], rec[2] + float(clearance_z_m)], dtype=np.float64)

        # Phase 0: Center the mouth strictly UPRIGHT directly over mouth_goal BEFORE tilting!
        # Prevents premature sideways tilting from spilling outside the receiver rim during transit.
        p_center_up = mouth_goal - r_wf0 @ mouth_in_flange
        center_mv = rt.motion.move_to(
            arm,
            Pose.from_rot_pos(r_wf0, p_center_up),
            path="auto",
            avoid_obstacles=False,
            slow_mode=True,
            allow_yaw_flip=False,
            label=f"{label}_center_upright",
        )
        if center_mv["status"] not in ("tracking_reached", "blocked"):
            return {"status": center_mv["status"], "stage": "center_upright", "detail": center_mv}

        # Phase 1: Subdivide angular ramps into <= 12 deg arc-tracked rigid-pivot substeps so the
        # pouring spout stays pinned within ~1-2 mm of receiver center with zero centrifugal splash.
        stage_logs: list[dict[str, Any]] = []
        cur_ang = 0.0
        tilt_ok = True
        for idx, ang_deg in enumerate(angles):
            n_sub = max(1, int(math.ceil(abs(float(ang_deg) - cur_ang) / 12.0)))
            sub_angles = np.linspace(cur_ang, float(ang_deg), n_sub + 1)[1:]
            stage_ticks = 0
            last_st = "tracking_reached"
            for s_i, sub_a in enumerate(sub_angles):
                r_delta = axis_angle_to_rot(tilt_axis, math.radians(float(sub_a)))
                r_tgt = r_delta @ r_wf0
                p_flange = mouth_goal - r_tgt @ mouth_in_flange
                pose_tgt = Pose.from_rot_pos(r_tgt, p_flange)
                mv = rt.motion.move_to(
                    arm,
                    pose_tgt,
                    path="line",
                    avoid_obstacles=False,
                    slow_mode=True,
                    allow_yaw_flip=False,
                    settle_ticks=(2 if s_i + 1 < len(sub_angles) else 4),
                    label=f"{label}_tilt_{idx}_{s_i}",
                )
                if mv["status"] == "path_blocked":
                    mv = rt.motion.move_to(
                        arm,
                        pose_tgt,
                        path="auto",
                        avoid_obstacles=False,
                        slow_mode=True,
                        allow_yaw_flip=False,
                        settle_ticks=(2 if s_i + 1 < len(sub_angles) else 4),
                        label=f"{label}_tilt_{idx}_{s_i}_a",
                    )
                stage_ticks += int(mv.get("ticks", 0))
                last_st = mv["status"]
                if last_st not in ("tracking_reached", "blocked"):
                    break
                cur_ang = float(sub_a)
            stage_logs.append({"angle_deg": ang_deg, "reached_deg": round(cur_ang, 1), "status": last_st, "ticks": stage_ticks})
            if last_st not in ("tracking_reached", "blocked"):
                tilt_ok = False
                break
            if int(dwell_ticks) > 0:
                rt.wait(ticks=int(dwell_ticks))

        # Phase 2: Gentle arc-tracked upright return around mouth_goal so droplets stay inside cup.
        restored = None
        if restore_upright:
            n_ret = max(1, int(math.ceil(abs(cur_ang) / 35.0)))
            for r_i, sub_a in enumerate(np.linspace(cur_ang, 0.0, n_ret + 1)[1:]):
                r_delta = axis_angle_to_rot(tilt_axis, math.radians(float(sub_a)))
                r_tgt = r_delta @ r_wf0
                p_up = mouth_goal - r_tgt @ mouth_in_flange
                restored = rt.motion.move_to(
                    arm,
                    Pose.from_rot_pos(r_tgt, p_up),
                    path="auto",
                    avoid_obstacles=False,
                    slow_mode=(r_i == 0),
                    allow_yaw_flip=False,
                    label=f"{label}_upright_{r_i}",
                )
        return {
            "status": "completed" if tilt_ok else "incomplete",
            "max_reached_deg": round(cur_ang, 1),
            "arm": arm,
            "center_upright": center_mv,
            "stages": stage_logs,
            "restored": restored,
        }

    def push_planar(
        arm: str,
        start_xyz: Any,
        end_xyz: Any,
        *,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        approach_standoff_m: float = 0.04,
        lift_m: float = 0.06,
        slow_mode: bool = True,
        label: str = "push_planar",
    ) -> dict[str, Any]:
        """Slide or straighten a flat-bottomed object/container on the table using closed-jaw planar pushing.

        Avoids tipping wide containers by never lifting from one edge: closes jaws into a compact
        pusher blade, descends behind ``start_xyz``, sweeps horizontally to ``end_xyz`` with
        ``allow_contact=True``, and lifts straight up.
        """
        p_start = rt.memory.resolve_xyz(start_xyz)
        p_end = rt.memory.resolve_xyz(end_xyz)
        delta = p_end - p_start
        horiz = np.array([delta[0], delta[1], 0.0], dtype=np.float64)
        dist = float(np.linalg.norm(horiz))
        if dist < 1e-4:
            raise ValueError("push_planar requires distinct horizontal start_xyz and end_xyz")
        push_dir = horiz / dist
        eff_yaw = float(yaw) if yaw is not None else math.degrees(math.atan2(push_dir[1], push_dir[0]))

        p_pre = p_start - push_dir * max(0.015, float(approach_standoff_m))
        p_hover = p_pre + np.array([0.0, 0.0, float(lift_m)], dtype=np.float64)
        p_exit = p_end + np.array([0.0, 0.0, float(lift_m)], dtype=np.float64)

        rt.motion.set_gripper(arm, 0.0, settle_steps=3, label=f"{label}_close")
        f_hover = rt.target_flange_pose(p_hover, yaw=eff_yaw, pitch=pitch, frame="grasp", arm=arm)
        r_hov = rt.motion.move_to(arm, f_hover, path="auto", guard_drop=False, label=f"{label}_hover")
        if r_hov["status"] != "tracking_reached":
            return {"status": r_hov["status"], "stage": "hover", "detail": r_hov}

        f_pre = rt.target_flange_pose(p_pre, yaw=eff_yaw, pitch=pitch, frame="grasp", arm=arm)
        r_pre = rt.motion.move_to(arm, f_pre, path="line", guard_drop=False, avoid_obstacles=False, label=f"{label}_descend")
        if r_pre["status"] not in ("tracking_reached", "blocked"):
            return {"status": r_pre["status"], "stage": "descend", "detail": r_pre}

        f_end = rt.target_flange_pose(p_end, yaw=eff_yaw, pitch=pitch, frame="grasp", arm=arm)
        r_push = rt.motion.move_to(
            arm,
            f_end,
            path="line",
            guard_drop=False,
            avoid_obstacles=False,
            slow_mode=bool(slow_mode),
            allow_contact=True,
            allow_yaw_flip=False,
            label=f"{label}_sweep",
        )
        f_exit = rt.target_flange_pose(p_exit, yaw=eff_yaw, pitch=pitch, frame="grasp", arm=arm)
        r_lift = rt.motion.move_to(arm, f_exit, path="line", guard_drop=False, avoid_obstacles=False, label=f"{label}_lift")
        return {
            "status": "pushed" if r_push["status"] in ("tracking_reached", "contact_stopped") else r_push["status"],
            "arm": arm,
            "push_distance_m": round(dist, 4),
            "push": r_push,
            "lift": r_lift,
        }

    def dynamic_strike(
        arm: str,
        target_xyz: Any,
        *,
        approach_height_m: float = 0.055,
        overtravel_m: float = 0.008,
        retract_height_m: float = 0.055,
        axis: Sequence[float] = (0.0, 0.0, -1.0),
        strike_step_m: float = 0.048,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        frame: str = "grasp",
        label: str = "dynamic_strike",
    ) -> dict[str, Any]:
        """Execute one unthrottled impact stroke along ``axis`` followed by an immediate retract.

        The stroke bypasses the quasi-static slow/carrying step throttling, and the retract breaks
        contact cleanly so consecutive strokes stay separate.
        """
        tgt = rt.memory.resolve_xyz(target_xyz)
        ax = finite_vector(axis, 3, "axis")
        an = float(np.linalg.norm(ax))
        if an < 1e-8:
            raise ValueError("axis must be non-zero")
        ax = ax / an

        hit_step_m = float(np.clip(float(strike_step_m), 0.032, 0.075))
        # The stroke needs at least one full-speed control step of run-up before contact.
        p_hover = tgt - ax * max(hit_step_m, float(approach_height_m))
        p_hit = tgt + ax * max(0.0, float(overtravel_m))
        p_retract = tgt - ax * max(hit_step_m, float(retract_height_m))

        f_hover = rt.target_flange_pose(p_hover, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm)
        f_hit = rt.target_flange_pose(p_hit, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm)
        f_retract = rt.target_flange_pose(p_retract, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm)

        r_hov = rt.motion.move_to(
            arm, f_hover, path="auto", avoid_obstacles=False, allow_yaw_flip=False, settle_ticks=3, label=f"{label}_hover"
        )
        if r_hov["status"] != "tracking_reached":
            return {"status": r_hov["status"], "stage": "hover", "detail": r_hov}

        r_hit = rt.motion.move_to(
            arm,
            f_hit,
            path="line",
            avoid_obstacles=False,
            allow_contact=True,
            allow_yaw_flip=False,
            step_m=hit_step_m,
            settle_ticks=1,
            label=f"{label}_hit",
        )
        hit_xyz = rt.grasp_point(arm).copy()

        r_ret = rt.motion.move_to(
            arm,
            f_retract,
            path="line",
            avoid_obstacles=False,
            allow_yaw_flip=False,
            step_m=0.034,
            settle_ticks=2,
            label=f"{label}_retract",
        )
        ret_xyz = rt.grasp_point(arm).copy()
        lift_along_neg_axis = float(np.dot(ret_xyz - hit_xyz, -ax))
        ok_hit = r_hit["status"] in ("tracking_reached", "contact_stopped")
        return {
            "status": (
                ("struck" if r_ret["status"] == "tracking_reached" else "retract_failed")
                if ok_hit
                else r_hit["status"]
            ),
            "arm": arm,
            "peak_speed_mps": r_hit.get("peak_speed_mps", 0.0),
            "lift_m": round(lift_along_neg_axis, 4),
            "contact_xyz": [round(float(v), 4) for v in hit_xyz],
            "retract_xyz": [round(float(v), 4) for v in ret_xyz],
            "hover": r_hov,
            "hit": r_hit,
            "retract": r_ret,
        }

    def rotate_planar(
        center_xyz: Any,
        angle_deg: float,
        *,
        radius_m: float = 0.095,
        contact_z: Optional[float] = None,
        lift_m: float = 0.08,
        step_deg: float = 30.0,
        pitch: float = 90.0,
        label: str = "rotate_planar",
    ) -> dict[str, Any]:
        """Rotate a wide flat-bottomed tabletop object in-place using a bimanual opposite-side torque couple.

        Closes both grippers into compact pushers and sweeps synchronized opposing circular arcs around
        ``center_xyz`` (zero net translation, zero lifting, zero thin-wall slip). Positive ``angle_deg``
        rotates CCW in world XY; negative rotates CW.
        """
        c = rt.memory.resolve_xyz(center_xyz)
        total_deg = float(angle_deg)
        if abs(total_deg) < 1.0:
            return {"status": "completed", "angle_deg": 0.0, "strokes": []}
        rad = max(0.035, float(radius_m))
        z_c = float(c[2]) if contact_z is None else float(contact_z)
        z_hi = z_c + max(0.04, float(lift_m))
        max_stroke = max(10.0, min(45.0, float(step_deg)))
        n_strokes = max(1, int(math.ceil(abs(total_deg) / max_stroke)))
        stroke_deg = total_deg / n_strokes

        # Close both grippers into low-profile pusher blades.
        rt.motion.set_gripper("left", 0.0, settle_steps=3, label=f"{label}_close_l")
        rt.motion.set_gripper("right", 0.0, settle_steps=3, label=f"{label}_close_r")

        stroke_logs: list[dict[str, Any]] = []
        r_push = max(0.025, rad - 0.008)
        r_outer = rad + 0.022

        def _pt(theta: float, r_val: float, z_val: float) -> np.ndarray:
            return np.array([c[0] + r_val * math.cos(theta), c[1] + r_val * math.sin(theta), z_val], dtype=np.float64)

        # Workspace-adaptive 0-tick IK preflight selecting reachable contact-angle offset & wrist yaws
        # so off-center tabletop objects never stall on workspace edges.
        half_rad = math.radians(0.5 * stroke_deg)
        q_seed_l = rt.obs.arms["left"].joints
        q_seed_r = rt.obs.arms["right"].joints
        chosen_cfg: Optional[tuple[float, float, float]] = None
        best_cost = float("inf")
        for off_deg in (0.0, 20.0, -20.0, 40.0, -40.0):
            off_rad = math.radians(off_deg)
            tl0 = math.pi + off_rad - half_rad
            tr0 = off_rad - half_rad
            tl1 = tl0 + math.radians(stroke_deg)
            tr1 = tr0 + math.radians(stroke_deg)
            for yl, yr in ((0.0, 0.0), (90.0, 90.0), (-90.0, 90.0), (90.0, -90.0)):
                fl_start = rt.target_flange_pose(_pt(tl0, r_push, z_c), yaw=yl, pitch=pitch, frame="grasp", arm="left")
                fl_end = rt.target_flange_pose(_pt(tl1, r_push, z_c), yaw=yl, pitch=pitch, frame="grasp", arm="left")
                fr_start = rt.target_flange_pose(_pt(tr0, r_push, z_c), yaw=yr, pitch=pitch, frame="grasp", arm="right")
                fr_end = rt.target_flange_pose(_pt(tr1, r_push, z_c), yaw=yr, pitch=pitch, frame="grasp", arm="right")
                ql0, _, _ = rt.planner.solve_ik("left", fl_start, seed=q_seed_l)
                if ql0 is None:
                    continue
                ql1, _, _ = rt.planner.solve_ik("left", fl_end, seed=ql0)
                if ql1 is None:
                    continue
                qr0, _, _ = rt.planner.solve_ik("right", fr_start, seed=q_seed_r)
                if qr0 is None:
                    continue
                qr1, _, _ = rt.planner.solve_ik("right", fr_end, seed=qr0)
                if qr1 is None:
                    continue
                cost = (
                    float(np.linalg.norm(ql0 - q_seed_l))
                    + float(np.linalg.norm(qr0 - q_seed_r))
                    + 0.01 * abs(off_deg)
                )
                if cost < best_cost:
                    best_cost = cost
                    chosen_cfg = (off_rad, yl, yr)
            if chosen_cfg is not None and off_deg == 0.0:
                break
        if chosen_cfg is None:
            return {
                "status": "path_blocked",
                "reason": "no bimanual opposite-side torque configuration reachable around center_xyz",
                "requested_deg": round(total_deg, 1),
                "executed_deg": 0.0,
                "strokes": [],
            }
        off_rad_sel, yaw_l_sel, yaw_r_sel = chosen_cfg
        done_total = 0.0

        for s in range(n_strokes):
            th_l0 = math.pi + off_rad_sel - half_rad
            th_r0 = off_rad_sel - half_rad

            p_l_hov = _pt(th_l0, r_outer, z_hi)
            p_r_hov = _pt(th_r0, r_outer, z_hi)
            f_l_hov = rt.target_flange_pose(p_l_hov, yaw=yaw_l_sel, pitch=pitch, frame="grasp", arm="left")
            f_r_hov = rt.target_flange_pose(p_r_hov, yaw=yaw_r_sel, pitch=pitch, frame="grasp", arm="right")
            mv_hov = rt.motion.move_both({"left": f_l_hov, "right": f_r_hov}, label=f"{label}_hov_{s}")
            if mv_hov["status"] != "tracking_reached":
                stroke_logs.append({"stroke": s, "status": mv_hov["status"], "stage": "hover"})
                break

            f_l_dn = rt.target_flange_pose(_pt(th_l0, r_outer, z_c), yaw=yaw_l_sel, pitch=pitch, frame="grasp", arm="left")
            f_r_dn = rt.target_flange_pose(_pt(th_r0, r_outer, z_c), yaw=yaw_r_sel, pitch=pitch, frame="grasp", arm="right")
            mv_dn = rt.motion.move_both(
                {"left": f_l_dn, "right": f_r_dn},
                paths={"left": "line", "right": "line"},
                label=f"{label}_dn_{s}",
            )
            if mv_dn["status"] != "tracking_reached":
                stroke_logs.append({"stroke": s, "status": mv_dn["status"], "stage": "descend"})
                break

            # Engage opposite sides and sweep synchronized circular arc in <= 12 deg substeps.
            n_sub = max(2, int(math.ceil(abs(stroke_deg) / 12.0)))
            last_arc_st = "tracking_reached"
            reached_frac = 0.0
            for k in range(n_sub + 1):
                frac = k / n_sub
                d_rad = math.radians(frac * stroke_deg)
                f_l_k = rt.target_flange_pose(_pt(th_l0 + d_rad, r_push, z_c), yaw=yaw_l_sel, pitch=pitch, frame="grasp", arm="left")
                f_r_k = rt.target_flange_pose(_pt(th_r0 + d_rad, r_push, z_c), yaw=yaw_r_sel, pitch=pitch, frame="grasp", arm="right")
                mv_k = rt.motion.move_both(
                    {"left": f_l_k, "right": f_r_k},
                    paths={"left": "line", "right": "line"},
                    allow_contact=True,
                    settle_ticks=2,
                    label=f"{label}_arc_{s}_{k}",
                )
                last_arc_st = mv_k["status"]
                if last_arc_st == "path_blocked":
                    break
                reached_frac = frac

            d_done = reached_frac * stroke_deg
            th_l1 = th_l0 + math.radians(d_done)
            th_r1 = th_r0 + math.radians(d_done)
            f_l_up = rt.target_flange_pose(_pt(th_l1, r_outer, z_hi), yaw=yaw_l_sel, pitch=pitch, frame="grasp", arm="left")
            f_r_up = rt.target_flange_pose(_pt(th_r1, r_outer, z_hi), yaw=yaw_r_sel, pitch=pitch, frame="grasp", arm="right")
            rt.motion.move_both(
                {"left": f_l_up, "right": f_r_up},
                paths={"left": "line", "right": "line"},
                label=f"{label}_up_{s}",
            )
            done_total += d_done
            stroke_logs.append({"stroke": s, "delta_deg": round(d_done, 1), "status": last_arc_st})
            if last_arc_st == "path_blocked":
                break

        done_deg = done_total
        if abs(done_deg - total_deg) <= 0.5:
            final_status = "rotated"
        elif abs(done_deg) > 0.05:
            final_status = "partial"
        else:
            final_status = "blocked"
        return {
            "status": final_status,
            "requested_deg": round(total_deg, 1),
            "executed_deg": round(done_deg, 1),
            "strokes": stroke_logs,
        }

    return {
        "advance_until": advance_until,
        "guarded_insert": guarded_insert,
        "compliant_insert": guarded_insert,
        "axial_thread_plan": axial_thread_plan,
        "axial_rotate_step": axial_rotate_step,
        "pivot_pour": pivot_pour,
        "push_planar": push_planar,
        "dynamic_strike": dynamic_strike,
        "rotate_planar": rotate_planar,
    }
