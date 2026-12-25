"""General parameterized contact, coaxial insertion, threading, rotation, and pouring primitives.

Every geometric depth, angle, and stroke parameter is an explicit argument or derived from
geometry measured by the caller; defaults are generic and task-agnostic.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from knowin_agent.backends.base import ArmCommand
from knowin_agent.backends.robodojo.kinematics import unwrap_physx_joints
from knowin_agent.core.se3 import Pose, axis_angle_to_rot, finite_vector, quat_from_rot
from knowin_agent.robot_model.arx_x5 import ARMS, LOWER_LIMITS, UPPER_LIMITS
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
                contacted = res["status"] in ("blocked", "stalled", "contact_stopped")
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
        axis: Sequence[float] | str = (0.0, 0.0, -1.0),
        depth_m: float = 0.025,
        step_m: float = 0.005,
        search_radius_m: float = 0.0,
        approach_m: float = 0.0,
        release_width: Optional[float] = None,
        retract_m: float = 0.06,
        leading_extent_m: Optional[float] = None,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
        quaternion: Optional[Sequence[float]] = None,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        label: str = "guarded_insert",
    ) -> dict[str, Any]:
        """Coaxial guarded insertion along ``axis`` for explicit ``depth_m`` with optional approach, release, and vertical retract.

        Pass ``axis='coaxial'`` (or ``'-tool_z'``) and ``leading_extent_m`` (half-length from grasp center
        to lower leading end) when seating a tilted oblong part grasped across its minor width into a
        narrow opening; pass ``release_width`` (e.g. ``0.75`` or ``1.0``) to release once seated and
        withdraw vertically clear of any recorded container walls.
        """
        from knowin_agent.robot_model.arx_x5 import TCP_OFFSET_M

        entry = rt.memory.resolve_xyz(entry_xyz)
        ref_flange = rt.target_flange_pose(
            entry, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="flange", arm=arm
        )
        r_ref = ref_flange.rotation()
        is_coaxial = False
        if isinstance(axis, str):
            ax_key = axis.strip().lower()
            if ax_key in ("coaxial", "-tool_z", "longitudinal"):
                is_coaxial = True
                ax = -r_ref[:, 2].copy()
                if ax_key in ("coaxial", "longitudinal") and float(ax[2]) > 0.05:
                    ax = -ax
            elif ax_key in ("tool_x", "pointing"):
                ax = r_ref[:, 0].copy()
            else:
                raise ValueError(f"unknown symbolic axis {axis!r}; use 3D vector, 'coaxial', or 'tool_x'")
        else:
            ax = finite_vector(axis, 3, "axis")
        an = float(np.linalg.norm(ax))
        if an < 1e-8:
            raise ValueError("axis must be non-zero")
        ax = ax / an

        # Once the tilted part's lower pole reaches ``entry`` at the mouth of a vertical opening,
        # advance straight down the vertical bore centerline (-Z) rather than drifting outward along -tool_z_xy.
        adv_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64) if (is_coaxial and float(ax[2]) < -0.25) else ax.copy()

        tool_off = rt.resolve_tool_offset_flange(arm, frame=frame, tool_point_xyz=tool_point_xyz)
        lead_m = max(0.0, float(leading_extent_m)) if leading_extent_m is not None else 0.0

        def _entry_flange(p_ent: np.ndarray) -> Pose:
            p_work = p_ent - lead_m * ax if lead_m > 0.0 else p_ent
            if tool_off is not None:
                fl_b = rt.target_flange_pose(
                    p_work, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="flange", arm=arm
                )
                return Pose(fl_b.position - fl_b.rotation() @ tool_off, fl_b.quaternion)
            return rt.target_flange_pose(
                p_work, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm
            )

        # Build two orthonormal axes perpendicular to seating bore axis for optional radial search.
        ref_v = np.array([1.0, 0.0, 0.0]) if abs(adv_ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(adv_ax, ref_v)
        u1 /= float(np.linalg.norm(u1))
        u2 = np.cross(adv_ax, u1)

        offsets = [np.zeros(3, dtype=np.float64)]
        sr = float(search_radius_m)
        if sr > 1e-4:
            for ang in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
                ra = math.radians(ang)
                offsets.append(sr * (math.cos(ra) * u1 + math.sin(ra) * u2))

        cur_work = rt.working_point(arm, frame=frame, tool_offset_flange=tool_off) + lead_m * ax
        need_standoff = float(approach_m) > 1e-4 or (
            release_width is not None and float(np.linalg.norm(cur_work - entry)) > 0.055
        )
        if need_standoff:
            standoff_dist = max(0.065, float(approach_m))
            if is_coaxial:
                tx_xy = np.array([r_ref[0, 0], r_ref[1, 0], 0.0], dtype=np.float64)
                tx_n = float(np.linalg.norm(tx_xy))
                if tx_n > 1e-3:
                    open_back = -tx_xy / tx_n
                    inward_lead = max(0.0, float(np.dot(-lead_m * ax, -open_back)))
                    horiz_back_m = max(0.035, 0.50 * standoff_dist + inward_lead)
                    vert_up_m = max(0.055, 0.85 * standoff_dist)
                    p_pre = entry + horiz_back_m * open_back + np.array([0.0, 0.0, vert_up_m], dtype=np.float64)
                else:
                    p_pre = entry + np.array([0.0, 0.0, standoff_dist], dtype=np.float64)
            else:
                p_pre = entry - standoff_dist * ax
            fl_pre = _entry_flange(p_pre)
            ee_dist = float(np.linalg.norm(rt.obs.arms[arm].ee_pose.position - fl_pre.position))
            near_open_hover = is_coaxial and ee_dist <= 0.16 and float(rt.grasp_point(arm)[2]) >= float(entry[2]) - 0.015
            r_pre = rt.motion.move_to(
                arm,
                fl_pre,
                path=("line" if near_open_hover else "auto"),
                avoid_obstacles=(not near_open_hover),
                allow_yaw_flip=False,
                settle_ticks=4,
                label=f"{label}_approach",
            )
            if r_pre["status"] != "tracking_reached":
                return {"status": r_pre["status"], "stage": "approach", "arm": arm, "detail": r_pre}

        best_depth = 0.0
        seated_adv: Optional[dict[str, Any]] = None
        seated_idx = 0
        for idx, off in enumerate(offsets):
            p_entry = entry + off
            flange_entry = _entry_flange(p_entry)
            r_ent = rt.motion.move_to(
                arm, flange_entry, path="line", avoid_obstacles=False, allow_yaw_flip=False, label=f"{label}_entry_{idx}"
            )
            if r_ent["status"] not in ("tracking_reached", "blocked", "contact_stopped"):
                continue
            can_advance = r_ent["status"] == "tracking_reached" or float(r_ent.get("position_error_mm", 999.0)) <= 14.0
            if can_advance:
                adv = advance_until(arm, adv_ax, float(depth_m), step_m=step_m, label=f"{label}_push_{idx}")
                net_depth = float(np.dot(rt.obs.arms[arm].ee_pose.position - flange_entry.position, adv_ax))
                traveled = max(float(adv["traveled_m"]), net_depth)
            else:
                adv = {"status": "contact", "traveled_m": 0.0, "last": r_ent}
                traveled = 0.0
            if traveled > best_depth:
                best_depth = traveled
            if traveled >= 0.85 * float(depth_m) or (
                release_width is not None and adv.get("status") == "contact" and traveled >= 0.004
            ):
                seated_adv = adv
                seated_idx = idx
                break
            if idx + 1 < len(offsets):
                rt.motion.move_to(
                    arm, flange_entry, path="line", avoid_obstacles=False, allow_yaw_flip=False, label=f"{label}_retract_{idx}"
                )

        if seated_adv is not None:
            out_ok: dict[str, Any] = {
                "status": "seated",
                "arm": arm,
                "measured_depth_m": round(max(best_depth, float(seated_adv.get("traveled_m", 0.0))), 4),
                "requested_depth_m": round(float(depth_m), 4),
                "attempt": seated_idx,
                "advance": seated_adv,
            }
            if release_width is not None:
                rt.executor.sync_hold_joints(arm, rt.obs.arms[arm].joints)
                g_open = rt.motion.set_gripper(arm, float(np.clip(float(release_width), 0.0, 1.0)), settle_steps=4, label=f"{label}_release")
                sup_entry = rt.ledger.support_below(entry, pad_xy_m=0.04)
                c_top = float(sup_entry.top_z) if sup_entry is not None else 0.0
                cur_gp = rt.grasp_point(arm)
                z_ret = max(float(entry[2]) + max(0.04, float(retract_m)), float(cur_gp[2]) + 0.04, (c_top + 0.030) if c_top > float(entry[2]) else 0.0)
                fl_ret = rt.solve_vertical_clearance_pose(arm, cur_gp[:2], z_ret, rt.obs.arms[arm].ee_pose)
                r_ret = rt.motion.move_to(
                    arm, fl_ret, path="line", guard_drop=False, avoid_obstacles=False, allow_yaw_flip=False, settle_ticks=3, label=f"{label}_withdraw"
                )
                out_ok["release"] = g_open
                out_ok["withdraw"] = r_ret
            return out_ok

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
        advance_per_stroke_m: float = 0.0,
        retract_z_m: float = 0.03,
        pitch: float = 90.0,
        base_yaw: Optional[float] = None,
        substep_deg: float = 30.0,
        allow_contact: bool = True,
        label: str = "axial_rotate",
    ) -> dict[str, Any]:
        """General multi-stroke coaxial/helical ratchet rotation (full 1.0 release -> re-index -> clamp -> helical turn)."""
        from knowin_agent.robot_model.arx_x5 import LOWER_LIMITS, UPPER_LIMITS

        pt = rt.memory.resolve_xyz(center_xyz)
        ax = finite_vector(axis, 3, "axis")
        an = float(np.linalg.norm(ax))
        if an < 1e-8:
            raise ValueError("axis must be non-zero")
        ax = ax / an

        adv = float(advance_per_stroke_m)
        ret_m = max(0.0, float(retract_z_m))
        sub_deg = max(10.0, float(substep_deg))
        n_turn = max(1, int(math.ceil(abs(float(step_deg)) / sub_deg)))
        n_rew = max(1, int(math.ceil(abs(float(step_deg)) / 60.0)))
        axial_start = float(np.dot(pt, ax))
        logs: list[dict[str, Any]] = []
        n_strokes = max(1, int(strokes))

        def _pose_for_yaw(p_c: np.ndarray, yaw_deg: float, ang_deg: float) -> Pose:
            r_base = rt.target_flange_pose(p_c, yaw=yaw_deg, pitch=pitch, frame="grasp", arm=arm)
            if abs(ang_deg) <= 1e-6:
                return r_base
            r_rot = axis_angle_to_rot(ax, math.radians(ang_deg))
            return Pose(p_c + r_rot @ (r_base.position - p_c), quat_from_rot(r_rot @ r_base.rotation()))

        if base_yaw is None:
            from knowin_agent.backends.robodojo.kinematics import unwrap_physx_joints

            q_seed, _ = unwrap_physx_joints(rt.obs.arms[arm].joints)
            best_yaw = 0.0
            best_margin = -float("inf")
            sample_angs = (0.0, 0.5 * float(step_deg), float(step_deg))
            for cand_yaw in (-90.0, -75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0):
                q_cur = q_seed
                min_m = float("inf")
                feasible = True
                for ang in sample_angs:
                    q_sol, _, _ = rt.planner.solve_ik(arm, _pose_for_yaw(pt, cand_yaw, ang), seed=q_cur)
                    if q_sol is None:
                        feasible = False
                        break
                    margin = float(np.min(np.minimum(q_sol - LOWER_LIMITS, UPPER_LIMITS - q_sol)))
                    min_m = min(min_m, margin)
                    q_cur = q_sol
                if feasible and min_m > best_margin:
                    best_margin = min_m
                    best_yaw = cand_yaw
            eff_base_yaw = best_yaw
        else:
            eff_base_yaw = float(base_yaw)

        def _pose_at(p_c: np.ndarray, ang_deg: float) -> Pose:
            return _pose_for_yaw(p_c, eff_base_yaw, ang_deg)

        for s in range(n_strokes):
            pt_s = pt - float(s) * adv * ax
            pt_end = pt - float(s + 1) * adv * ax
            r0 = _pose_at(pt_s, 0.0)
            # Always open jaws to full 1.0 before re-indexing so sweeping fingers never brush corners.
            rt.motion.set_gripper(arm, 1.0, settle_steps=2, label=f"{label}_open_{s}")

            if ret_m > 1e-4:
                pt_lift = pt_s + ret_m * ax
                if s == 0:
                    idx_poses = [_pose_at(pt_lift, 0.0), r0]
                else:
                    idx_poses = (
                        [_pose_at(pt_lift, float(step_deg))]
                        + [_pose_at(pt_lift, ((n_rew - j) / n_rew) * float(step_deg)) for j in range(1, n_rew + 1)]
                        + [r0]
                    )
                mv_idx = rt.motion.move_sequence(
                    arm,
                    idx_poses,
                    path="line",
                    guard_drop=False,
                    allow_contact=allow_contact,
                    settle_ticks=1,
                    label=f"{label}_idx_{s}",
                )
            else:
                _, ang_err = rt.obs.arms[arm].ee_pose.errors_to(r0)
                if s > 0 or math.degrees(ang_err) > 95.0:
                    idx_poses = [_pose_at(pt_s, ((n_rew - j) / n_rew) * float(step_deg)) for j in range(1, n_rew + 1)]
                    mv_idx = rt.motion.move_sequence(
                        arm,
                        idx_poses,
                        path="line",
                        guard_drop=False,
                        allow_contact=allow_contact,
                        settle_ticks=1,
                        label=f"{label}_idx_{s}",
                    )
                else:
                    mv_idx = rt.motion.move_to(
                        arm,
                        r0,
                        path="line",
                        guard_drop=False,
                        avoid_obstacles=False,
                        allow_contact=allow_contact,
                        allow_yaw_flip=False,
                        settle_ticks=1,
                        label=f"{label}_idx_{s}",
                    )
            if mv_idx["status"] not in ("tracking_reached", "blocked", "contact_stopped"):
                logs.append({"stroke": s, "status": mv_idx["status"], "stage": "index"})
                break

            rt.motion.set_gripper(arm, 0.0, settle_steps=2, label=f"{label}_close_{s}")
            grip_opening = round(float(rt.obs.arms[arm].gripper_opening), 4)
            turn_poses = [
                _pose_at((1.0 - (k / n_turn)) * pt_s + (k / n_turn) * pt_end, (k / n_turn) * float(step_deg))
                for k in range(1, n_turn + 1)
            ]
            mv_turn = rt.motion.move_sequence(
                arm,
                turn_poses,
                path="line",
                guard_drop=False,
                allow_contact=allow_contact,
                settle_ticks=2,
                label=f"{label}_turn_{s}",
            )
            axial_now = float(np.dot(rt.grasp_point(arm), ax))
            logs.append({
                "stroke": s,
                "status": mv_turn["status"],
                "stage": "turn",
                "grip_opening": grip_opening,
                "delta_z_m": round(axial_now - axial_start, 4),
            })
            if mv_turn["status"] not in ("tracking_reached", "blocked", "contact_stopped"):
                break
        rt.motion.set_gripper(arm, 1.0, settle_steps=3, label=f"{label}_final_open")
        turned = sum(1 for x in logs if x.get("stage") == "turn" and x["status"] in ("tracking_reached", "contact_stopped"))
        return {
            "status": "completed" if turned == n_strokes else ("partial" if turned else "failed"),
            "strokes_completed": turned,
            "arm": arm,
            "strokes": logs,
            "total_delta_z_m": round(float(np.dot(rt.grasp_point(arm), ax)) - axial_start, 4),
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
        waypoints: Optional[Sequence[Any]] = None,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
        close_jaws: Optional[bool] = None,
        approach_standoff_m: float = 0.04,
        lift_m: float = 0.06,
        slow_mode: bool = True,
        step_m: Optional[float] = None,
        label: str = "push_planar",
    ) -> dict[str, Any]:
        """Slide, sweep, or straighten tabletop objects using closed jaws or a held sweeping tool.

        When ``frame='tool'`` or ``tool_point_xyz`` is supplied (or ``close_jaws=False``), preserves
        the current gripper hold and tracks the held tool's working point along ``start_xyz -> ... -> end_xyz``;
        otherwise closes empty jaws into a compact pusher blade as before.
        """
        p_start = rt.memory.resolve_xyz(start_xyz).copy()
        p_end = rt.memory.resolve_xyz(end_xyz).copy()
        chain_pts = [rt.memory.resolve_xyz(w).copy() for w in waypoints] if waypoints else []
        chain_pts.append(p_end)

        first_delta = chain_pts[0] - p_start
        horiz = np.array([first_delta[0], first_delta[1], 0.0], dtype=np.float64)
        dist0 = float(np.linalg.norm(horiz))
        if dist0 < 1e-4:
            raise ValueError("push_planar requires distinct horizontal start_xyz and end_xyz")
        push_dir = horiz / dist0

        tool_off = rt.resolve_tool_offset_flange(arm, frame=frame, tool_point_xyz=tool_point_xyz)
        using_tool = tool_off is not None
        # Prevent accidental downward table penetration when skimming with a rigid bound working point.
        if using_tool and rt.support_z is not None and math.isfinite(float(rt.support_z)):
            sup_floor = float(rt.support_z) + 0.001
            if float(rt.support_z) - 0.020 <= float(p_start[2]) < sup_floor:
                p_start[2] = sup_floor
            for wp_i in chain_pts:
                if float(rt.support_z) - 0.020 <= float(wp_i[2]) < sup_floor:
                    wp_i[2] = sup_floor
        # When pushing with a held tool, preserve current wrist orientation unless caller explicitly overrides yaw/quat!
        eff_yaw: Optional[float]
        if quaternion is not None or (using_tool and yaw is None):
            eff_yaw = yaw
        else:
            eff_yaw = float(yaw) if yaw is not None else math.degrees(math.atan2(push_dir[1], push_dir[0]))

        def _flange_at(pt_w: np.ndarray) -> Pose:
            if tool_off is not None:
                base_p = rt.target_flange_pose(
                    pt_w, yaw=eff_yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="flange", arm=arm
                )
                return Pose(base_p.position - base_p.rotation() @ tool_off, base_p.quaternion)
            return rt.target_flange_pose(
                pt_w, yaw=eff_yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm
            )

        standoff = float(approach_standoff_m)
        p_pre = p_start - push_dir * max(0.0, standoff) if standoff > 0.0 else p_start.copy()
        p_hover = p_pre + np.array([0.0, 0.0, float(lift_m)], dtype=np.float64)
        p_exit = chain_pts[-1] + np.array([0.0, 0.0, float(lift_m)], dtype=np.float64)

        should_close = (not using_tool and rt.motion.holding_state(arm)["holding"] == "no") if close_jaws is None else bool(close_jaws)
        if should_close:
            rt.motion.set_gripper(arm, 0.0, settle_steps=3, label=f"{label}_close")

        r_hov = rt.motion.move_to(
            arm, _flange_at(p_hover), path="auto", guard_drop=using_tool, settle_ticks=4, label=f"{label}_hover"
        )
        if r_hov["status"] != "tracking_reached":
            return {"status": r_hov["status"], "stage": "hover", "detail": r_hov}

        r_pre = rt.motion.move_to(
            arm,
            _flange_at(p_pre),
            path="line",
            guard_drop=using_tool,
            avoid_obstacles=False,
            allow_contact=True,
            settle_ticks=4,
            label=f"{label}_descend",
        )
        if r_pre["status"] not in ("tracking_reached", "blocked", "contact_stopped"):
            return {"status": r_pre["status"], "stage": "descend", "detail": r_pre}

        sweep_logs: list[dict[str, Any]] = []
        total_dist = 0.0
        prev_pt = p_start
        r_push: dict[str, Any] = r_pre
        extra_step = {"step_m": float(step_m)} if step_m is not None else {}
        for seg_i, wp in enumerate(chain_pts):
            total_dist += float(np.linalg.norm((wp - prev_pt)[:2]))
            prev_pt = wp
            r_push = rt.motion.move_to(
                arm,
                _flange_at(wp),
                path="line",
                guard_drop=using_tool,
                avoid_obstacles=False,
                slow_mode=bool(slow_mode) and step_m is None,
                allow_contact=True,
                allow_yaw_flip=False,
                settle_ticks=3,
                label=f"{label}_sweep" if len(chain_pts) == 1 else f"{label}_sweep_{seg_i}",
                **extra_step,
            )
            sweep_logs.append(r_push)
            if r_push["status"] not in ("tracking_reached", "contact_stopped", "blocked"):
                break

        r_lift = rt.motion.move_to(
            arm, _flange_at(p_exit), path="line", guard_drop=using_tool, avoid_obstacles=False, settle_ticks=4, label=f"{label}_lift"
        )
        out_res: dict[str, Any] = {
            "status": "pushed" if r_push["status"] in ("tracking_reached", "contact_stopped") else r_push["status"],
            "arm": arm,
            "push_distance_m": round(total_dist, 4),
            "push": r_push,
            "lift": r_lift,
        }
        if len(sweep_logs) > 1:
            out_res["segments"] = sweep_logs
        return out_res

    def dynamic_strike(
        arm: str,
        target_xyz: Any,
        *,
        approach_height_m: float = 0.055,
        overtravel_m: float = 0.018,
        retract_height_m: float = 0.055,
        axis: Sequence[float] = (0.0, 0.0, -1.0),
        strike_step_m: float = 0.048,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
        label: str = "dynamic_strike",
    ) -> dict[str, Any]:
        """Execute one unthrottled impact stroke along ``axis`` followed by immediate contact rebound.

        Pass the exact measured 3D surface point as ``target_xyz`` (never add a positive upward offset
        to ``target_xyz``; closed-loop contact cutoff rebounds automatically as soon as the working point
        reaches ``target_xyz`` so a held tool never grinds or slips in the jaws, while ``overtravel_m``
        provides PD torque headroom against gravity sag at extended arm reach).
        Supports ``tool_point_xyz`` (current 3D working point of a held tool) or ``frame='tool'``
        (via ``bind_tool_point``) so the bound tool point — not the gripper fingers — contacts ``target_xyz``.
        """
        tgt = rt.memory.resolve_xyz(target_xyz)
        ax = finite_vector(axis, 3, "axis")
        an = float(np.linalg.norm(ax))
        if an < 1e-8:
            raise ValueError("axis must be non-zero")
        ax = ax / an

        tool_off = rt.resolve_tool_offset_flange(arm, frame=frame, tool_point_xyz=tool_point_xyz)

        def _flange_for(pt_w: np.ndarray) -> Pose:
            if tool_off is not None:
                base_p = rt.target_flange_pose(
                    pt_w, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="flange", arm=arm
                )
                return Pose(base_p.position - base_p.rotation() @ tool_off, base_p.quaternion)
            return rt.target_flange_pose(
                pt_w, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm
            )

        hit_step_m = float(np.clip(float(strike_step_m), 0.042, 0.075))
        # Progressive closed-loop contact ramp: fast unthrottled dive to +5 mm past target_xyz, then
        # +10 mm -> >=+16 mm PD torque headroom so zero-lag poses rebound cleanly at ~5 mm (never grinding
        # or slipping a held tool) while extended-arm poses with gravity sag still reach crisp impact.
        max_over_m = max(0.016, float(overtravel_m))
        p_hover = tgt - ax * max(hit_step_m, 0.045, float(approach_height_m))
        p_tap1 = tgt + ax * min(0.0055, max_over_m)
        p_tap2 = tgt + ax * min(0.0105, max_over_m)
        p_hit = tgt + ax * max_over_m
        p_retract = tgt - ax * max(hit_step_m, float(retract_height_m))

        f_hover = _flange_for(p_hover)
        f_tap1 = _flange_for(p_tap1)
        f_tap2 = _flange_for(p_tap2)
        f_hit = _flange_for(p_hit)
        f_retract = _flange_for(p_retract)

        r_hov = rt.motion.move_to(
            arm, f_hover, path="auto", avoid_obstacles=False, allow_yaw_flip=False, settle_ticks=3, label=f"{label}_hover"
        )
        if r_hov["status"] != "tracking_reached":
            return {"status": r_hov["status"], "stage": "hover", "detail": r_hov}

        hover_xyz = rt.working_point(arm, frame=frame, tool_offset_flange=tool_off)
        other = "right" if arm == "left" else "left"
        q_other = rt.executor.hold_joints(other)
        plan_dive = rt.planner.plan(
            arm,
            rt.obs.arms[arm].joints.copy(),
            f_tap1,
            path="line",
            other_joints=q_other,
            step_m=max(hit_step_m, 0.058),
        )
        wps: list[np.ndarray] = list(plan_dive.waypoints) if (plan_dive.ok and plan_dive.waypoints) else []
        if wps:
            q_seed = wps[-1]
            for f_ext in (f_tap2, f_hit):
                pl_ext = rt.planner.plan(arm, q_seed, f_ext, path="line", other_joints=q_other, step_m=0.012)
                if pl_ext.ok and pl_ext.waypoints:
                    wps.extend(pl_ext.waypoints)
                    q_seed = wps[-1]
        if wps:
            max_hit_ticks = len(wps) + 8
            hit_ticks = 0
            hit_status = "tracking_reached"
            stall_ticks = 0
            prev_pen_m: Optional[float] = None
            prev_wp = hover_xyz.copy()
            max_disp_m = 0.0
            dt_ctrl = 1.0 / max(1.0, float(getattr(rt.profile, "control_hz", 25.0) or 25.0))
            for step_i in range(max_hit_ticks):
                obs_before = rt.obs
                q_prev_tick = obs_before.arms[arm].joints.copy()
                q_cmd = wps[min(step_i, len(wps) - 1)]
                cmds = {
                    a: ArmCommand(
                        ee_pose=None,
                        gripper=obs_before.arms[a].gripper_command,
                        joints=(q_cmd if a == arm else q_other),
                    )
                    for a in ARMS
                }
                obs_after = rt.executor.step(cmds)
                hit_ticks += 1
                rt.note_motion(obs_after.tick)
                q_after = obs_after.arms[arm].joints
                if (
                    float(np.max(np.abs(q_after - q_prev_tick))) > 1.50
                    and float(np.max(np.abs(q_after - q_cmd))) > 1.50
                ):
                    hit_status = "contact_stopped"
                    q_can, q_br = unwrap_physx_joints(q_after)
                    rt.executor.sync_hold_joints(arm, q_br + np.clip(q_can, LOWER_LIMITS, UPPER_LIMITS))
                    break
                cur_wp = rt.working_point(arm, frame=frame, tool_offset_flange=tool_off)
                max_disp_m = max(max_disp_m, float(np.linalg.norm(cur_wp - prev_wp)))
                prev_wp = cur_wp
                pen_m = float(np.dot(cur_wp - tgt, ax))
                if pen_m >= 0.0020:
                    hit_status = "tracking_reached"
                    break
                if step_i >= len(wps) - 1:
                    prog_m = abs(pen_m - prev_pen_m) if prev_pen_m is not None else 1.0
                    if prog_m < 0.0012:
                        stall_ticks += 1
                    else:
                        stall_ticks = 0
                    prev_pen_m = pen_m
                    if stall_ticks >= 2:
                        hit_status = "contact_stopped"
                        break
            hit_xyz = rt.working_point(arm, frame=frame, tool_offset_flange=tool_off)
            rt.executor.sync_hold_joints(arm, rt.obs.arms[arm].joints)
            dp_end, da_end = rt.obs.arms[arm].ee_pose.errors_to(f_hit)
            lag_mm, lag_vec_mm, res_axis = rt.motion._classify_resistance(p_hit - hit_xyz)
            r_hit: dict[str, Any] = {
                "status": hit_status,
                "arm": arm,
                "path": "line_closed_loop",
                "ticks": hit_ticks,
                "planned_actions": len(wps),
                "position_error_mm": round(dp_end * 1000.0, 2),
                "rotation_error_deg": round(math.degrees(da_end), 2),
                "lag_mm": lag_mm,
                "lag_vector_mm": lag_vec_mm,
                "resistance_axis": res_axis,
                "reached_xyz": [round(float(v), 4) for v in rt.obs.arms[arm].ee_pose.position],
                "grasp_xyz": [round(float(v), 4) for v in rt.grasp_point(arm)],
                "peak_speed_mps": round(max_disp_m / dt_ctrl, 3),
            }
        else:
            r_hit = rt.motion.move_to(
                arm,
                f_hit,
                path="line",
                guard_drop=False,
                avoid_obstacles=False,
                allow_contact=True,
                allow_yaw_flip=False,
                step_m=hit_step_m,
                settle_ticks=2,
                label=f"{label}_hit",
            )
            hit_xyz = rt.working_point(arm, frame=frame, tool_offset_flange=tool_off)

        r_ret = rt.motion.move_to(
            arm,
            f_retract,
            path="line",
            guard_drop=False,
            avoid_obstacles=False,
            allow_yaw_flip=False,
            step_m=0.034,
            settle_ticks=3,
            label=f"{label}_retract",
        )
        ret_xyz = rt.working_point(arm, frame=frame, tool_offset_flange=tool_off)

        stroke_travel_m = float(np.dot(hit_xyz - hover_xyz, ax))
        plane_penetration_m = float(np.dot(hit_xyz - tgt, ax))
        lift_along_neg_axis = float(np.dot(ret_xyz - hit_xyz, -ax))
        reached_plane = (plane_penetration_m >= 0.0005) or (
            plane_penetration_m >= -0.012 and r_hit.get("resistance_axis") == "z_from_below"
        )
        ok_hit = r_hit["status"] in ("tracking_reached", "contact_stopped") and reached_plane
        if r_hit["status"] in ("tracking_reached", "contact_stopped") and not reached_plane:
            final_st = "short_stroke"
        elif ok_hit:
            final_st = "struck" if (r_ret["status"] == "tracking_reached" and lift_along_neg_axis >= 0.012) else "retract_failed"
        else:
            final_st = r_hit["status"]
        return {
            "status": final_st,
            "arm": arm,
            "peak_speed_mps": r_hit.get("peak_speed_mps", 0.0),
            "stroke_travel_mm": round(stroke_travel_m * 1000.0, 2),
            "plane_penetration_mm": round(plane_penetration_m * 1000.0, 2),
            "reached_target_plane": bool(reached_plane),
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

    def turn_in_place(
        arm: str,
        angle_deg: float,
        *,
        axis: Sequence[float] = (0.0, 0.0, 1.0),
        pivot_xyz: Optional[Any] = None,
        frame: str = "tool",
        steps: int = 6,
        allow_contact: bool = True,
        step_m: float = 0.012,
        settle_ticks: int = 3,
        label: str = "turn_in_place",
    ) -> dict[str, Any]:
        """Rotate a currently held part or tool in-place by ``angle_deg`` around ``axis`` through ``pivot_xyz``.

        Unlike ``axial_rotate_step``, keeps the gripper CLOSED throughout and pivots strictly around
        ``pivot_xyz`` (defaults to the bound ``'tool'`` point if available, else ``grasp_point``) so an
        inserted shaft or cylindrical feature turns coaxially with zero lateral wrenching.
        """
        ax = finite_vector(axis, 3, "axis")
        an = float(np.linalg.norm(ax))
        if an < 1e-8:
            raise ValueError("axis must be non-zero")
        ax = ax / an

        if pivot_xyz is not None and not (isinstance(pivot_xyz, str) and pivot_xyz.strip().lower() == "tool"):
            piv = rt.memory.resolve_xyz(pivot_xyz)
        else:
            tp = rt.tool_point(arm) if str(frame).lower() == "tool" else None
            piv = tp if tp is not None else rt.grasp_point(arm)

        ee0 = rt.obs.arms[arm].ee_pose
        r0 = ee0.rotation()
        p0 = ee0.position.copy()
        n_sub = max(2, min(24, int(max(steps, math.ceil(abs(float(angle_deg)) / 18.0)))))
        flanges: list[Pose] = []
        for k in range(1, n_sub + 1):
            ang_rad = math.radians(float(angle_deg) * (k / n_sub))
            r_delta = axis_angle_to_rot(ax, ang_rad)
            p_k = piv + r_delta @ (p0 - piv)
            r_k = r_delta @ r0
            flanges.append(Pose.from_rot_pos(r_k, p_k))

        mv = rt.motion.move_sequence(
            arm,
            flanges,
            path="line",
            guard_drop=False,
            allow_contact=allow_contact,
            step_m=step_m,
            settle_ticks=settle_ticks,
            label=label,
        )
        ee1 = rt.obs.arms[arm].ee_pose
        rel_r = ee1.rotation() @ r0.T
        # Measure actual signed rotation achieved around ``ax``.
        cos_th = float(np.clip(0.5 * (np.trace(rel_r) - 1.0), -1.0, 1.0))
        abs_deg = math.degrees(math.acos(cos_th))
        skew_vec = 0.5 * np.array(
            [rel_r[2, 1] - rel_r[1, 2], rel_r[0, 2] - rel_r[2, 0], rel_r[1, 0] - rel_r[0, 1]],
            dtype=np.float64,
        )
        sgn = 1.0 if float(np.dot(skew_vec, ax)) >= 0.0 else -1.0
        actual_deg = sgn * abs_deg
        piv_after = piv + rel_r @ (p0 - piv) + (ee1.position - (piv + rel_r @ (p0 - piv)))
        drift_mm = float(np.linalg.norm((ee1.position + ee1.rotation() @ (r0.T @ (piv - p0))) - piv)) * 1000.0
        del piv_after
        ok = mv["status"] in ("tracking_reached", "contact_stopped") and abs(actual_deg) >= 0.75 * abs(float(angle_deg))
        return {
            "status": "turned" if ok else ("partial_turn" if abs(actual_deg) >= 5.0 else mv["status"]),
            "arm": arm,
            "requested_deg": round(float(angle_deg), 2),
            "executed_deg": round(actual_deg, 2),
            "pivot_xyz": [round(float(v), 4) for v in piv],
            "pivot_drift_mm": round(drift_mm, 2),
            "ticks": mv.get("ticks", 0),
            "detail": mv,
        }

    def fold_hinge(
        arm: str,
        start_xyz: Any,
        hinge_point_xyz: Any,
        hinge_axis: Sequence[float],
        angle_deg: float,
        *,
        steps: int = 6,
        gripper_width: Optional[float] = None,
        follow_orientation: bool = True,
        yaw: Optional[float] = None,
        pitch: float = 70.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
        overfold_deg: float = 5.0,
        retract_m: float = 0.045,
        step_m: float = 0.014,
        label: str = "fold_hinge",
    ) -> dict[str, Any]:
        """Sweep an exact 3D circular arc around ``(hinge_point_xyz, hinge_axis)`` to actuate a hinged panel or cover.

        Computes ``p(theta) = h_proj + R(hinge_axis, theta) @ (start_xyz - h_proj)`` and executes the
        entire arc continuously with ``allow_contact=True`` plus optional ``overfold_deg`` seating preload
        and clean withdrawal. Automatically falls back to fixed-orientation arc tracking if wrist limits
        reject full orientation co-rotation.
        """
        p_start = rt.memory.resolve_xyz(start_xyz)
        h_pt = rt.memory.resolve_xyz(hinge_point_xyz)
        h_ax = finite_vector(hinge_axis, 3, "hinge_axis")
        hn = float(np.linalg.norm(h_ax))
        if hn < 1e-8:
            raise ValueError("hinge_axis must be non-zero")
        h_ax = h_ax / hn

        rel = p_start - h_pt
        h_proj = h_pt + float(np.dot(rel, h_ax)) * h_ax
        lever = p_start - h_proj
        radius_m = float(np.linalg.norm(lever))
        if radius_m < 0.008:
            raise ValueError(f"start_xyz is too close to hinge line ({radius_m * 1000.0:.1f} mm < 8 mm)")

        if gripper_width is not None:
            rt.motion.set_gripper(arm, float(np.clip(float(gripper_width), 0.0, 1.0)), settle_steps=3, label=f"{label}_grip")

        tool_off = rt.resolve_tool_offset_flange(arm, frame=frame, tool_point_xyz=tool_point_xyz)
        fl0 = rt.target_flange_pose(
            p_start,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            quaternion=quaternion,
            frame=frame,
            arm=arm,
            tool_point_xyz=tool_point_xyz,
        )
        r0 = fl0.rotation()
        work_off_local = tool_off if tool_off is not None else (
            r0.T @ (p_start - fl0.position)
        )

        sgn = 1.0 if float(angle_deg) >= 0.0 else -1.0
        total_deg = float(angle_deg) + sgn * max(0.0, float(overfold_deg))
        n_sub = max(3, min(20, int(max(steps, math.ceil(abs(total_deg) / 18.0)))))

        sup_z = rt.support_z

        def _build_arc(corotate: bool) -> list[Pose]:
            seq: list[Pose] = []
            for k in range(1, n_sub + 1):
                th = math.radians(total_deg * (k / n_sub))
                r_arc = axis_angle_to_rot(h_ax, th)
                pt_k = h_proj + r_arc @ lever
                rk = (r_arc @ r0) if corotate else r0
                fl_pos = pt_k - rk @ work_off_local
                if sup_z is not None and math.isfinite(float(sup_z)):
                    tip_z_pred = float((fl_pos + rk[:, 0] * 0.158)[2])
                    flange_z_pred = float(fl_pos[2])
                    need_lift = max(
                        0.0,
                        (float(sup_z) + 0.001) - tip_z_pred,
                        (float(sup_z) + 0.017) - flange_z_pred,
                    )
                    if need_lift > 0.0:
                        fl_pos = fl_pos + np.array([0.0, 0.0, need_lift], dtype=np.float64)
                seq.append(Pose.from_rot_pos(rk, fl_pos))
            return seq

        # Approach start of hinged panel cleanly: stage via an elevated hover above fl0 when translating laterally
        # so the arm never sweeps horizontally through a standing unanchored panel on its way to start_xyz.
        cur_fl = rt.obs.arms[arm].ee_pose
        lat_dist_m = float(np.linalg.norm((fl0.position - cur_fl.position)[:2]))
        r_app: Optional[dict[str, Any]] = None
        if lat_dist_m > 0.045 and float(cur_fl.position[2]) < float(fl0.position[2]) + 0.035:
            fl_hover = Pose(
                np.array(
                    [fl0.position[0], fl0.position[1], max(float(cur_fl.position[2]), float(fl0.position[2])) + 0.045],
                    dtype=np.float64,
                ),
                fl0.quaternion,
            )
            pl_hov = rt.planner.plan_move(arm, cur_fl, rt.obs.arms[arm].joints, fl_hover, path="auto")
            if pl_hov.reachable:
                r_app = rt.motion.move_sequence(
                    arm,
                    [fl_hover, fl0],
                    path="auto",
                    guard_drop=False,
                    allow_contact=True,
                    allow_yaw_flip=False,
                    settle_ticks=3,
                    label=f"{label}_start",
                )
        if r_app is None:
            r_app = rt.motion.move_to(
                arm, fl0, path="auto", guard_drop=False, allow_contact=True, allow_yaw_flip=False, settle_ticks=3, label=f"{label}_start"
            )
        if r_app["status"] not in ("tracking_reached", "contact_stopped"):
            return {"status": r_app["status"], "stage": "approach", "detail": r_app}

        arc_poses = _build_arc(bool(follow_orientation))
        mv_arc = rt.motion.move_sequence(
            arm,
            arc_poses,
            path="line",
            guard_drop=False,
            allow_contact=True,
            step_m=step_m,
            settle_ticks=4,
            label=f"{label}_arc",
        )
        if mv_arc["status"] == "path_blocked" and follow_orientation:
            arc_poses = _build_arc(False)
            mv_arc = rt.motion.move_sequence(
                arm,
                arc_poses,
                path="line",
                guard_drop=False,
                allow_contact=True,
                step_m=step_m,
                settle_ticks=4,
                label=f"{label}_arc_fixed_rot",
            )

        end_work = rt.working_point(arm, frame=frame, tool_offset_flange=tool_off)
        v0 = lever / radius_m
        rel_end = end_work - h_proj
        rel_end_perp = rel_end - float(np.dot(rel_end, h_ax)) * h_ax
        rn = float(np.linalg.norm(rel_end_perp))
        swept_deg = 0.0
        if rn > 1e-5:
            v1 = rel_end_perp / rn
            swept_deg = math.degrees(
                math.atan2(float(np.dot(np.cross(v0, v1), h_ax)), float(np.clip(np.dot(v0, v1), -1.0, 1.0)))
            )

        r_ret: Optional[dict[str, Any]] = None
        if float(retract_m) > 1e-4 and mv_arc["status"] in ("tracking_reached", "contact_stopped"):
            ee_end = rt.obs.arms[arm].ee_pose
            is_downward_close = float(end_work[2]) < float(p_start[2]) - 0.025
            horiz_out = (end_work - h_proj).copy()
            horiz_out[2] = 0.0
            horiz_out = horiz_out - float(np.dot(horiz_out, h_ax)) * h_ax
            ho_norm = float(np.linalg.norm(horiz_out))
            if is_downward_close and abs(float(h_ax[2])) < 0.25 and ho_norm > 0.015:
                u_out = horiz_out / ho_norm
                # Analytical URDF link-capsule clearance: slide horizontally outside the closed edge
                # by the projected extent of the hand/jaw capsules along -u_out before lifting +Z.
                jaw_caps = rt.planner.model.jaw_link_capsules(
                    arm,
                    rt.obs.arms[arm].joints,
                    gripper_opening=float(rt.obs.arms[arm].gripper_opening),
                )
                max_inward_m = 0.0
                for _, cp0, cp1, crad in jaw_caps[3:]:
                    for cpt in (cp0, cp1):
                        inward = float(np.dot(end_work - cpt, u_out)) + float(crad)
                        if inward > max_inward_m:
                            max_inward_m = inward
                clear_out_m = float(np.clip(max_inward_m + 0.012, 0.032, 0.095))
                for cand_out_m in (clear_out_m, 0.5 * (clear_out_m + 0.032), 0.032):
                    via_clear = Pose(ee_end.position + float(cand_out_m) * u_out, ee_end.quaternion)
                    ret_pose = Pose(
                        via_clear.position + np.array([0.0, 0.0, float(retract_m)], dtype=np.float64),
                        ee_end.quaternion,
                    )
                    q_via, _, _ = rt.planner.solve_ik(arm, via_clear, seed=rt.obs.arms[arm].joints)
                    q_ret, _, _ = rt.planner.solve_ik(
                        arm, ret_pose, seed=(q_via if q_via is not None else rt.obs.arms[arm].joints)
                    )
                    if q_via is not None and q_ret is not None:
                        r_ret = rt.motion.move_sequence(
                            arm,
                            [via_clear, ret_pose],
                            path="line",
                            guard_drop=False,
                            allow_contact=True,
                            settle_ticks=3,
                            label=f"{label}_retract",
                        )
                        break
            if r_ret is None:
                ret_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64) if is_downward_close else -ee_end.rotation()[:, 0]
                if float(ret_dir[2]) < 0.15:
                    ret_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                ret_pose = Pose(ee_end.position + float(retract_m) * (ret_dir / float(np.linalg.norm(ret_dir))), ee_end.quaternion)
                r_ret = rt.motion.move_to(
                    arm,
                    ret_pose,
                    path=("line" if is_downward_close else "auto"),
                    guard_drop=False,
                    avoid_obstacles=False,
                    allow_yaw_flip=False,
                    settle_ticks=3,
                    label=f"{label}_retract",
                )

        ok_fold = mv_arc["status"] in ("tracking_reached", "contact_stopped") and abs(swept_deg) >= 0.65 * abs(float(angle_deg))
        return {
            "status": "folded" if ok_fold else ("partial_fold" if abs(swept_deg) >= 10.0 else mv_arc["status"]),
            "arm": arm,
            "requested_deg": round(float(angle_deg), 1),
            "swept_deg": round(swept_deg, 1),
            "hinge_radius_m": round(radius_m, 4),
            "end_xyz": [round(float(v), 4) for v in end_work],
            "arc": mv_arc,
            "retract": r_ret,
        }

    return {
        "advance_until": advance_until,
        "guarded_insert": guarded_insert,
        "compliant_insert": guarded_insert,
        "axial_thread_plan": axial_thread_plan,
        "axial_rotate_step": axial_rotate_step,
        "turn_in_place": turn_in_place,
        "fold_hinge": fold_hinge,
        "pivot_pour": pivot_pour,
        "push_planar": push_planar,
        "dynamic_strike": dynamic_strike,
        "rotate_planar": rotate_planar,
    }
