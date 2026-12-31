"""General manipulation motion primitives (pick, thin-wall pick, place, handover, release, homing)."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from knowin_agent.core.se3 import Pose, finite_vector, quat_from_rot, wrap180
from knowin_agent.perception import geometry as geo
from knowin_agent.robot_model.arx_x5 import ARMS, gripper_orientation
from knowin_agent.runtime.budget import DEFAULT_CLEAR_LIFT_M
from knowin_agent.runtime.engine import RobotRuntime

# Normalized jaw widening while descending clamped that means the held object is pressed onto a support.
SUPPORT_JAW_SPREAD = 0.012


def build_motion_ops(rt: RobotRuntime) -> dict[str, Callable[..., Any]]:
    """Build general manipulation primitives bound to ``rt``."""

    def look_down(
        arm: str,
        target_xyz: Any,
        *,
        height_above_m: float = 0.22,
        yaw: float = 0.0,
        pitch: float = 85.0,
    ) -> dict[str, Any]:
        """Move ``arm``'s wrist camera above ``target_xyz`` for overhead close-up inspection."""
        pt = rt.memory.resolve_xyz(target_xyz)
        flange_xyz = np.array([pt[0], pt[1], pt[2] + float(height_above_m)], dtype=np.float64)
        flange = rt.target_flange_pose(flange_xyz, yaw=yaw, pitch=pitch, frame="flange", arm=arm)
        return rt.motion.move_to(arm, flange, path="auto", label=f"look_down_{arm}")

    def observe(
        arm: str,
        target_xyz: Any,
        *,
        distance_m: float = 0.22,
        pitch: float = 65.0,
        yaw: Optional[float] = None,
    ) -> dict[str, Any]:
        """Move ``arm``'s wrist camera to a reachable vantage point aimed at ``target_xyz``."""
        tgt = rt.memory.resolve_xyz(target_xyz)
        seed = rt.obs.arms[arm].joints
        az_list = [float(yaw)] if yaw is not None else [0.0, -35.0, 35.0, -70.0, 70.0]
        pitches = [float(pitch), 55.0, 75.0, 45.0]
        for p_deg in pitches:
            for a_deg in az_list:
                rot = gripper_orientation(a_deg, p_deg, 0.0)
                flange = Pose.from_rot_pos(rot, tgt - float(distance_m) * rot[:, 0])
                sol, _, _ = rt.planner.solve_ik(arm, flange, seed=seed)
                if sol is not None:
                    res = rt.motion.move_to(arm, flange, path="auto", label=f"observe_{arm}")
                    if res.get("status") == "tracking_reached":
                        return res
        return {"status": "path_blocked", "arm": arm, "reason": "no reachable pose gives that view"}

    def pick(
        arm: str,
        xyz: Any,
        *,
        yaw: float = 0.0,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        hover_m: float = 0.08,
        lift_m: float = 0.08,
        open_width: float = 1.0,
        close_width: float = 0.0,
        settle_ticks: int = 5,
        label: str = "pick",
    ) -> dict[str, Any]:
        """Standard open -> hover -> linear descend -> close -> lift pick sequence."""
        pt = rt.memory.resolve_xyz(xyz)
        g_open = rt.motion.set_gripper(arm, open_width, settle_steps=3, label=f"{label}_open")
        hover_pt = pt + np.array([0.0, 0.0, float(hover_m)])
        lift_pt = pt + np.array([0.0, 0.0, float(lift_m)])

        flange_hover = rt.target_flange_pose(hover_pt, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="grasp", arm=arm)
        flange_grasp = rt.target_flange_pose(pt, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="grasp", arm=arm)
        flange_lift = rt.target_flange_pose(lift_pt, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="grasp", arm=arm)

        r_hov = rt.motion.move_to(
            arm, flange_hover, path="auto", guard_drop=False, settle_ticks=4, label=f"{label}_hover"
        )
        if r_hov["status"] not in ("tracking_reached",):
            return {"status": r_hov["status"], "stage": "hover", "detail": r_hov}

        r_desc = rt.motion.move_to(arm, flange_grasp, path="line", guard_drop=False, avoid_obstacles=False, precision=True, label=f"{label}_descend")
        if r_desc["status"] not in ("tracking_reached", "blocked"):
            return {"status": r_desc["status"], "stage": "descend", "detail": r_desc}

        g_close = rt.motion.set_gripper(arm, close_width, settle_steps=settle_ticks, label=f"{label}_close")
        r_lift = rt.motion.move_to(
            arm, flange_lift, path="line", guard_drop=True, avoid_obstacles=False, settle_ticks=4, label=f"{label}_lift"
        )
        hold = rt.motion.holding_state(arm)
        status = "lifted" if (r_lift["status"] == "tracking_reached" and hold["holding"] != "no") else r_lift["status"]
        if status == "tracking_reached" and hold["holding"] == "no":
            status = "missed"
        return {
            "status": status,
            "arm": arm,
            "holding": hold["holding"],
            "opening": hold["opening"],
            "open": g_open,
            "hover": r_hov,
            "descend": r_desc,
            "close": g_close,
            "lift": r_lift,
        }

    def thin_wall_pick(
        arm: str,
        center_xyz: Any,
        radius_m: float,
        *,
        rim_z: Optional[float] = None,
        azimuth_deg: Optional[float] = None,
        grasp_depth_m: float = 0.015,
        hover_m: float = 0.07,
        lift_m: float = 0.08,
        pitch: float = 90.0,
        label: str = "thin_wall_pick",
    ) -> dict[str, Any]:
        """Grasp a thin-walled hollow rim by straddling the wall radially at a reachable azimuth."""
        c = rt.memory.resolve_xyz(center_xyz)
        z_rim = float(c[2]) if rim_z is None else float(rim_z)
        z_grasp = z_rim - max(0.005, float(grasp_depth_m))
        rad = max(0.01, float(radius_m))
        # Candidate radial angles preferring the arm's natural side.
        default_az = [180.0, 150.0, 210.0, 120.0, 240.0, 90.0, 270.0, 0.0] if arm == "left" else [0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0]
        az_cands = [float(azimuth_deg)] if azimuth_deg is not None else default_az
        seed = rt.obs.arms[arm].joints
        best_choice: Optional[tuple[float, np.ndarray, float]] = None
        for az in az_cands:
            ra = math.radians(az)
            wall_pt = np.array([c[0] + rad * math.cos(ra), c[1] + rad * math.sin(ra), z_grasp], dtype=np.float64)
            # Closing axis radial to the wall (perpendicular to tangent): yaw aligns closing along radial.
            yaw_deg = wrap180(az)
            flange = rt.target_flange_pose(wall_pt, yaw=yaw_deg, pitch=pitch, frame="grasp", arm=arm)
            sol, _, _ = rt.planner.solve_ik(arm, flange, seed=seed)
            if sol is not None:
                travel = float(np.linalg.norm(sol - seed))
                if best_choice is None or travel < best_choice[0]:
                    best_choice = (travel, wall_pt, yaw_deg)
        if best_choice is None:
            return {"status": "path_blocked", "arm": arm, "reason": "no reachable azimuth on rim wall"}
        _, wall_pt, yaw_deg = best_choice
        res = pick(arm, wall_pt, yaw=yaw_deg, pitch=pitch, hover_m=hover_m, lift_m=lift_m, label=label)
        res["wall_xyz"] = [round(float(v), 4) for v in wall_pt]
        res["yaw"] = round(yaw_deg, 2)
        return res

    def place(
        arm: str,
        xyz: Any,
        *,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
        hover_m: float = 0.08,
        retreat_m: float = 0.08,
        clearance_z: Optional[float] = None,
        open_width: float = 1.0,
        settle_ticks: int = 5,
        label: str = "place",
    ) -> dict[str, Any]:
        """Standard hover -> linear descend -> open -> settle -> vertical retreat placement.

        Automatically elevates the vertical entry hover and vertical withdrawal above any enclosing
        ``SceneLedger`` container's ``top_z`` (or explicit ``clearance_z``), relaxing wrist pitch at
        the elevated apex if pure top-down orientation hits the arm's upper reach ceiling while keeping
        entry and withdrawal strictly vertical (``dx = dy = 0``).
        """
        pt = rt.memory.resolve_xyz(xyz)
        tool_off = rt.resolve_tool_offset_flange(arm, frame=frame, tool_point_xyz=tool_point_xyz)
        held_hang_m, _ = rt.motion.held_envelope(arm)
        sup_entry = rt.ledger.support_below(pt, pad_xy_m=0.035)
        container_top = (
            float(sup_entry.top_z)
            if (sup_entry is not None and float(sup_entry.top_z) > float(pt[2]) + 0.025)
            else 0.0
        )
        req_clear_z = float(clearance_z) if clearance_z is not None else 0.0
        z_hover = max(
            float(pt[2]) + float(hover_m),
            (container_top + held_hang_m + 0.025) if container_top > 0.0 else 0.0,
            (req_clear_z + held_hang_m) if req_clear_z > 0.0 else 0.0,
        )
        z_retreat = max(
            float(pt[2]) + float(retreat_m),
            (container_top + 0.030) if container_top > 0.0 else 0.0,
            req_clear_z,
        )

        flange_place = rt.target_flange_pose(
            pt, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame=frame, arm=arm, tool_point_xyz=tool_point_xyz
        )
        flange_hover = rt.solve_vertical_clearance_pose(
            arm, pt[:2], z_hover, flange_place, frame=frame, tool_offset_flange=tool_off
        )
        q_place_seed, _, _ = rt.planner.solve_ik(arm, flange_place, seed=rt.obs.arms[arm].joints)
        flange_retreat = rt.solve_vertical_clearance_pose(
            arm,
            pt[:2],
            z_retreat,
            flange_place,
            frame=frame,
            tool_offset_flange=tool_off,
            seed=(q_place_seed if q_place_seed is not None else rt.obs.arms[arm].joints),
        )

        r_hov = rt.motion.move_to(arm, flange_hover, path="auto", settle_ticks=4, label=f"{label}_hover")
        if r_hov["status"] != "tracking_reached":
            return {"status": r_hov["status"], "stage": "hover", "detail": r_hov}

        r_desc = rt.motion.move_to(
            arm, flange_place, path="line", avoid_obstacles=False, precision=True, allow_contact=True, label=f"{label}_descend"
        )
        if r_desc["status"] not in ("tracking_reached", "blocked", "contact_stopped"):
            return {"status": r_desc["status"], "stage": "descend", "detail": r_desc}

        # Guard against releasing in mid-air when descent stops >25 mm short of target pose.
        if (
            r_desc["status"] in ("blocked", "contact_stopped")
            and float(r_desc.get("position_error_mm", 0.0)) > 25.0
            and rt.motion.holding_state(arm)["holding"] != "no"
        ):
            rt.executor.sync_hold_joints(arm, rt.obs.arms[arm].joints)
            r_back = rt.motion.move_to(
                arm, flange_hover, path="line", avoid_obstacles=False, allow_yaw_flip=False, settle_ticks=3, label=f"{label}_obstructed_abort"
            )
            return {
                "status": "target_obstructed",
                "stage": "descend",
                "arm": arm,
                "unreached_mm": r_desc.get("position_error_mm"),
                "holding": rt.motion.holding_state(arm)["holding"],
                "descend": r_desc,
                "recover_hover": r_back,
            }

        rt.executor.sync_hold_joints(arm, rt.obs.arms[arm].joints)
        g_open = rt.motion.set_gripper(arm, open_width, settle_steps=settle_ticks, label=f"{label}_open")
        rt.wait(ticks=2)
        r_ret = rt.motion.move_to(
            arm, flange_retreat, path="line", guard_drop=False, avoid_obstacles=False, settle_ticks=4, label=f"{label}_retreat"
        )
        return {
            "status": "placed" if r_ret["status"] == "tracking_reached" else r_ret["status"],
            "arm": arm,
            "hover": r_hov,
            "descend": r_desc,
            "open": g_open,
            "retreat": r_ret,
        }

    def retract_along_tool(
        arm: str,
        distance_m: float = 0.04,
        *,
        path: str = "line",
        min_clearance_m: Optional[float] = None,
        label: str = "retract_tool",
    ) -> dict[str, Any]:
        """Withdraw ``arm`` strictly along ``-tool_x`` with reach-bounded partial / vertical lift fallback."""
        cur = rt.obs.arms[arm].ee_pose
        axis_x = cur.rotation()[:, 0]
        dist = float(distance_m)
        target = Pose(cur.position - dist * axis_x, cur.quaternion)
        res = rt.motion.move_to(
            arm, target, path=path, guard_drop=False, avoid_obstacles=False, min_clearance_m=min_clearance_m, label=label
        )
        if res["status"] == "path_blocked" and dist > 0.015:
            # Graceful shorter axial withdrawal if full distance leaves workspace envelope.
            short_t = Pose(cur.position - (0.55 * dist) * axis_x, cur.quaternion)
            r_short = rt.motion.move_to(
                arm, short_t, path=path, guard_drop=False, avoid_obstacles=False, min_clearance_m=min_clearance_m, label=f"{label}_short"
            )
            if r_short["status"] != "path_blocked":
                return r_short
            # Final fallback: gentle vertical lift clear of workspace edge.
            up_t = Pose(cur.position + np.array([0.0, 0.0, min(dist, 0.05)]), cur.quaternion)
            r_up = rt.motion.move_to(
                arm, up_t, path="line", guard_drop=False, avoid_obstacles=False, min_clearance_m=min_clearance_m, label=f"{label}_up"
            )
            if r_up["status"] != "path_blocked":
                return r_up
        return res

    def release_supported(
        arm: str,
        *,
        probe_support: bool = True,
        probe_dz_m: float = 0.026,
        probe_step_m: float = 0.007,
        micro_open_delta: float = 0.12,
        max_roi_mad: float = 25.0,
        withdraw_m: float = 0.04,
        settle_ticks: int = 4,
        camera: str = "head",
        abort_lift: Optional[bool] = None,
        label: str = "release_supported",
    ) -> dict[str, Any]:
        """Tactile-and-visual stability-verified release for seated or suspended objects.

        Stage 0 (when ``probe_support=True`` and arm holds an object): gently descends up to
        ``probe_dz_m`` while STILL clamped to verify physical upward reaction force
        (``z_from_below``) from the support. If the arm descends freely through empty air, it
        immediately lifts back to the pre-probe pose STILL HOLDING the object and returns
        ``status='not_supported'`` (zero drop). If the jaws were instead forced open by at least
        ``SUPPORT_JAW_SPREAD`` during the probe (held object pressed onto something below), it stays
        at the probe pose still clamped and returns ``not_supported`` with ``lifted_back=False``.
        Stage 1: micro-opens and verifies visual ROI stability before full open and axial retreat.
        Never blindly opens when the grasp ROI is unobservable/out-of-bounds.
        """
        def _extract_roi(obs_obj) -> Optional[np.ndarray]:
            if camera not in obs_obj.cameras:
                return None
            frame = obs_obj.cameras[camera]
            if frame.intrinsics is None or frame.extrinsics is None:
                return None
            gp = rt.planner.model.grasp_pose_from_flange(obs_obj.arms[arm].ee_pose).position
            uv, z = geo.project_world_points(frame.intrinsics, frame.extrinsics, gp.reshape(1, 3))
            if not np.all(np.isfinite(uv)) or float(z[0]) <= 0.05:
                return None
            u, v = int(round(float(uv[0, 0]))), int(round(float(uv[0, 1])))
            h, w = frame.shape
            half = 24
            if u - half < 0 or u + half >= w or v - half < 0 or v + half >= h:
                return None
            return frame.rgb[v - half : v + half, u - half : u + half].astype(np.float32)

        w0 = float(rt.obs.arms[arm].gripper_opening)
        patch0 = _extract_roi(rt.obs)
        if patch0 is None:
            reclamp = rt.motion.set_gripper(arm, min(w0, 0.10), settle_steps=4, label=f"{label}_reclamp_unverified")
            return {
                "status": "support_unverified",
                "arm": arm,
                "reason": "grasp_roi_unobservable",
                "roi_mad": None,
                "reclamp": reclamp,
            }

        tactile_support = False
        probe_res: Optional[dict[str, Any]] = None
        hold_now = rt.motion.holding_state(arm)
        if probe_support and float(probe_dz_m) > 1e-3 and hold_now["holding"] != "no":
            start_pose = rt.obs.arms[arm].ee_pose
            start_grasp = rt.grasp_point(arm).copy()
            probe_target = Pose(
                start_pose.position - np.array([0.0, 0.0, float(probe_dz_m)], dtype=np.float64),
                start_pose.quaternion,
            )
            probe_res = rt.motion.move_to(
                arm,
                probe_target,
                path="line",
                avoid_obstacles=False,
                allow_contact=True,
                allow_yaw_flip=False,
                guard_drop=True,
                step_m=max(0.003, float(probe_step_m)),
                settle_ticks=3,
                label=f"{label}_probe",
            )
            lag_z_mm = float((probe_res.get("lag_vector_mm") or [0.0, 0.0, 0.0])[2])
            res_ax = str(probe_res.get("resistance_axis", "none"))
            tactile_support = (
                res_ax == "z_from_below"
                or lag_z_mm <= -3.5
                or (probe_res.get("status") in ("contact_stopped", "blocked") and lag_z_mm <= -2.0)
            )
            if not tactile_support:
                probe_travel_mm = round(float(start_grasp[2] - rt.grasp_point(arm)[2]) * 1000.0, 2)
                jaw_spread = float(rt.obs.arms[arm].gripper_opening) - w0
                # Jaws forced open while descending clamped: the held object is pressed onto something
                # below even if the arm itself registered no lag. Lifting back would drag it off its seat.
                pressed = jaw_spread >= SUPPORT_JAW_SPREAD
                if pressed:
                    rt.executor.sync_hold_joints(arm, rt.obs.arms[arm].joints)
                    return {
                        "status": "not_supported",
                        "arm": arm,
                        "retained": rt.motion.holding_state(arm)["holding"] != "no",
                        "tactile_support": False,
                        "jaw_spread": round(jaw_spread, 4),
                        "lifted_back": False,
                        "probe_travel_mm": probe_travel_mm,
                        "resistance_axis": res_ax,
                        "lag_vector_mm": probe_res.get("lag_vector_mm"),
                        "probe": probe_res,
                    }

                # Check if the object/fingertips are already resting at or near the calibrated support plane
                # OR inside/on a recorded tabletop container, slot, stand, or base in SceneLedger.
                # Yanking a seated object 2.6 cm back up pulls items out of boxes, slots, racks, and bases;
                # instead, verify stability in-place via Stage 1 micro-open ROI check!
                sup_z = rt.support_z
                grasp_now = rt.grasp_point(arm)
                tip_z = float(rt.fingertip_point(arm)[2])
                grasp_z = float(grasp_now[2])
                held_hang_m, _ = rt.motion.held_envelope(arm)
                bottom_est_z = min(tip_z, grasp_z - max(float(held_hang_m), 0.020))
                tp_now = rt.tool_point(arm)
                if tp_now is not None:
                    bottom_est_z = min(bottom_est_z, float(tp_now[2]))

                near_table_support = False
                if sup_z is not None and math.isfinite(float(sup_z)):
                    near_table_support = (tip_z - float(sup_z) <= 0.035) or (bottom_est_z - float(sup_z) <= 0.022)

                support_entry = rt.ledger.support_below(grasp_now[:2], pad_xy_m=0.045)
                if support_entry is None and tp_now is not None:
                    support_entry = rt.ledger.support_below(tp_now[:2], pad_xy_m=0.045)
                near_scene_support = (
                    support_entry is not None and (bottom_est_z <= float(support_entry.top_z) + 0.045)
                )

                should_verify_in_place = (
                    (abort_lift is False)
                    or (abort_lift is None and (near_table_support or near_scene_support))
                )
                if should_verify_in_place:
                    rt.executor.sync_hold_joints(arm, rt.obs.arms[arm].joints)
                    refreshed_patch = _extract_roi(rt.obs)
                    if refreshed_patch is not None:
                        patch0 = refreshed_patch
                else:
                    rt.motion.move_to(
                        arm,
                        start_pose,
                        path="line",
                        avoid_obstacles=False,
                        allow_yaw_flip=False,
                        guard_drop=True,
                        step_m=0.012,
                        settle_ticks=2,
                        label=f"{label}_probe_abort_up",
                    )
                    return {
                        "status": "not_supported",
                        "arm": arm,
                        "retained": rt.motion.holding_state(arm)["holding"] != "no",
                        "tactile_support": False,
                        "jaw_spread": round(jaw_spread, 4),
                        "lifted_back": True,
                        "probe_travel_mm": probe_travel_mm,
                        "resistance_axis": res_ax,
                        "lag_vector_mm": probe_res.get("lag_vector_mm"),
                        "probe": probe_res,
                    }
            else:
                # Relax downward PD preload at the tactile-seated pose before opening the gripper
                # so releasing the object never snaps the arm downward into the support!
                rt.executor.sync_hold_joints(arm, rt.obs.arms[arm].joints)
                # Physical upward support is already confirmed at 0 mm drop height: open cleanly & retract
                # without wasting ~10 extra ticks on a redundant micro-crack + wait cycle.
                full_open = rt.motion.set_gripper(arm, 1.0, settle_steps=3, label=f"{label}_open")
                withdraw = retract_along_tool(arm, distance_m=float(withdraw_m), label=f"{label}_withdraw")
                return {
                    "status": "released_supported",
                    "arm": arm,
                    "tactile_support": True,
                    "roi_mad": 0.0,
                    "probe": probe_res,
                    "open": full_open,
                    "withdraw": withdraw,
                }

        crack_target = min(1.0, max(w0 + float(micro_open_delta), 0.18))
        crack_settle = max(2, min(int(settle_ticks), 3)) if tactile_support else max(2, int(settle_ticks))
        crack = rt.motion.set_gripper(arm, crack_target, settle_steps=crack_settle, label=f"{label}_crack")
        rt.wait(ticks=crack_settle)
        patch1 = _extract_roi(rt.obs)

        if patch1 is None or patch0.shape != patch1.shape:
            reclamp = rt.motion.set_gripper(arm, min(w0, 0.10), settle_steps=4, label=f"{label}_reclamp_unverified")
            return {
                "status": "support_unverified",
                "arm": arm,
                "reason": "grasp_roi_unobservable",
                "roi_mad": None,
                "tactile_support": tactile_support,
                "crack": crack,
                "reclamp": reclamp,
            }

        roi_mad = float(np.mean(np.abs(patch1 - patch0)))
        if roi_mad > float(max_roi_mad):
            reclamp = rt.motion.set_gripper(arm, 0.0, settle_steps=5, label=f"{label}_reclamp_slip")
            return {
                "status": "slipped_reclamped",
                "arm": arm,
                "roi_mad": round(roi_mad, 2),
                "tactile_support": tactile_support,
                "crack": crack,
                "reclamp": reclamp,
            }

        full_open = rt.motion.set_gripper(arm, 1.0, settle_steps=4, label=f"{label}_open")
        withdraw = retract_along_tool(arm, distance_m=float(withdraw_m), label=f"{label}_withdraw")
        return {
            "status": "released_supported",
            "arm": arm,
            "tactile_support": tactile_support,
            "roi_mad": round(roi_mad, 2),
            "probe": probe_res,
            "open": full_open,
            "withdraw": withdraw,
        }

    def handover(
        donor_arm: str,
        receiver_arm: str,
        transfer_xyz: Any,
        *,
        receiver_xyz: Optional[Any] = None,
        donor_yaw: Optional[float] = None,
        donor_pitch: float = 0.0,
        donor_roll: float = 0.0,
        receiver_yaw: Optional[float] = None,
        receiver_pitch: float = 0.0,
        receiver_roll: float = 90.0,
        approach_standoff_m: float = 0.07,
        label: str = "handover",
    ) -> dict[str, Any]:
        """Pure-geometry mid-air bimanual handover with dual-jaw clearance & receiver grip verification."""
        if donor_arm == receiver_arm or donor_arm not in ARMS or receiver_arm not in ARMS:
            raise ValueError("donor_arm and receiver_arm must be distinct valid arms")
        pt_donor = rt.memory.resolve_xyz(transfer_xyz)
        pt_recv = pt_donor if receiver_xyz is None else rt.memory.resolve_xyz(receiver_xyz)
        # In ARX-X5 convention (Rz(90 + yaw) @ Ry(pitch) @ Rx(roll)), yaw=-90 points +X (left -> right)
        # and yaw=+90 points -X (right -> left).
        d_yaw = (-90.0 if donor_arm == "left" else 90.0) if donor_yaw is None else float(donor_yaw)
        r_yaw = wrap180(d_yaw + 180.0) if receiver_yaw is None else float(receiver_yaw)

        donor_flange = rt.target_flange_pose(
            pt_donor, yaw=d_yaw, pitch=donor_pitch, roll=donor_roll, frame="grasp", arm=donor_arm
        )
        recv_rot = gripper_orientation(r_yaw, receiver_pitch, receiver_roll)
        recv_flange = rt.target_flange_pose(pt_recv, quaternion=quat_from_rot(recv_rot), frame="grasp", arm=receiver_arm)
        standoff_pt = pt_recv - recv_rot[:, 0] * float(approach_standoff_m)
        recv_standoff = rt.target_flange_pose(
            standoff_pt, quaternion=quat_from_rot(recv_rot), frame="grasp", arm=receiver_arm
        )

        # Pre-check IK feasibility of donor, receiver standoff, and receiver grasp at 0 ticks before moving!
        q_donor_goal, _, _ = rt.planner.solve_ik(donor_arm, donor_flange, seed=rt.obs.arms[donor_arm].joints)
        if q_donor_goal is None:
            chk_d = rt.planner.check_reach(donor_arm, donor_flange, seed=rt.obs.arms[donor_arm].joints, grasp_xyz=pt_donor)
            return {"status": "path_blocked", "stage": "donor_pose", "detail": chk_d}
        q_recv_pre, _, _ = rt.planner.solve_ik(receiver_arm, recv_standoff, seed=rt.obs.arms[receiver_arm].joints)
        q_recv_goal, _, _ = rt.planner.solve_ik(
            receiver_arm,
            recv_flange,
            seed=(q_recv_pre if q_recv_pre is not None else rt.obs.arms[receiver_arm].joints),
        )
        if q_recv_goal is None:
            chk_r = rt.planner.check_reach(receiver_arm, recv_flange, seed=rt.obs.arms[receiver_arm].joints, grasp_xyz=pt_recv)
            return {"status": "path_blocked", "stage": "receiver_reach_precheck", "detail": chk_r}

        # Verify that closing the receiver jaws at recv_flange will not clamp directly onto coplanar donor fingers.
        op_donor = float(rt.obs.arms[donor_arm].gripper_opening)
        op_close_est = min(max(op_donor, 0.20), 0.45)
        ql_pre, qr_pre = (
            (q_donor_goal, q_recv_goal)
            if donor_arm == "left"
            else (q_recv_goal, q_donor_goal)
        )
        lo_pre, ro_pre = (
            (op_donor, op_close_est)
            if donor_arm == "left"
            else (op_close_est, op_donor)
        )
        close_chk = rt.planner.inter_arm_clearance(
            ql_pre, qr_pre, split_jaws=True, left_opening=lo_pre, right_opening=ro_pre
        )
        if float(close_chk["jaw_clearance_m"]) < 0.0:
            return {
                "status": "path_blocked",
                "stage": "receiver_grasp_precheck",
                "reason": (
                    f"coplanar jaws would collide on close ({float(close_chk['jaw_clearance_m']) * 1000.0:.1f} mm); "
                    "rotate receiver_roll by ~90 deg relative to donor or offset receiver_xyz along the object"
                ),
                "clearance": close_chk,
            }

        # Open receiver first and move donor to transfer point (skipping redundant move if already aligned).
        rt.motion.set_gripper(receiver_arm, 1.0, settle_steps=3, label=f"{label}_recv_open")
        dp_d, da_d = rt.obs.arms[donor_arm].ee_pose.errors_to(donor_flange)
        if dp_d > 0.005 or da_d > 0.06:
            r_donor = rt.motion.move_to(
                donor_arm, donor_flange, path="auto", allow_yaw_flip=False, label=f"{label}_donor"
            )
            if r_donor["status"] != "tracking_reached":
                return {"status": r_donor["status"], "stage": "donor_pose", "detail": r_donor}

        r_pre = rt.motion.move_to(
            receiver_arm,
            recv_standoff,
            path="auto",
            guard_drop=False,
            allow_yaw_flip=False,
            min_clearance_m=0.002,
            label=f"{label}_recv_pre",
        )
        if r_pre["status"] != "tracking_reached":
            return {"status": r_pre["status"], "stage": "receiver_standoff", "detail": r_pre}

        r_in = rt.motion.move_to(
            receiver_arm,
            recv_flange,
            path="line",
            guard_drop=False,
            avoid_obstacles=False,
            slow_mode=True,
            allow_contact=True,
            allow_yaw_flip=False,
            min_clearance_m=0.002,
            label=f"{label}_recv_in",
        )
        if r_in["status"] not in ("tracking_reached", "blocked", "contact_stopped"):
            return {"status": r_in["status"], "stage": "receiver_approach", "detail": r_in}

        g_recv = rt.motion.set_gripper(receiver_arm, 0.0, settle_steps=4, label=f"{label}_recv_close")
        recv_hold = rt.motion.holding_state(receiver_arm)
        if recv_hold["holding"] == "no":
            # Receiver missed: abort transfer without releasing donor!
            rt.motion.set_gripper(receiver_arm, 1.0, settle_steps=3, label=f"{label}_recv_abort_open")
            retract_along_tool(receiver_arm, distance_m=float(approach_standoff_m), label=f"{label}_recv_abort_back")
            return {"status": "receiver_missed", "donor_retained": True, "receiver_close": g_recv}

        g_donor = rt.motion.set_gripper(donor_arm, 1.0, settle_steps=3, label=f"{label}_donor_open")
        r_back = retract_along_tool(
            donor_arm, distance_m=float(approach_standoff_m), min_clearance_m=0.002, label=f"{label}_donor_back"
        )
        return {
            "status": "transferred",
            "donor": donor_arm,
            "receiver": receiver_arm,
            "receiver_holding": rt.motion.holding_state(receiver_arm),
            "donor_open": g_donor,
            "donor_retreat": r_back,
        }

    def return_home(
        *,
        arms: Sequence[str] = ARMS,
        open_grippers: bool = False,
        clear_lift_m: float = DEFAULT_CLEAR_LIFT_M,
        label: str = "return_home",
    ) -> dict[str, Any]:
        """Safely return specified arm(s) to their episode-start ``t=0`` poses concurrently."""
        selected = [a for a in arms if a in ARMS]
        open_after_lift: dict[str, float] = {}
        if open_grippers:
            to_open = [a for a in selected if not rt.governor.gripper_fully_open(a)]
            open_before_lift: dict[str, float] = {}
            for a in to_open:
                hold = rt.motion.holding_state(a).get("holding")
                opening_now = float(rt.obs.arms[a].gripper_opening)
                # Release any held object before lifting so placed items remain seated, but keep
                # closed-empty jaws (opening <= 0.045, holding != 'yes') closed until after lifting
                # vertically clear so spreading fingers never hook under a closed cover lip.
                if hold == "yes" or opening_now > 0.045:
                    open_before_lift[a] = 1.0
                else:
                    open_after_lift[a] = 1.0
            if open_before_lift:
                rt.motion.set_grippers(open_before_lift, settle_steps=4, label=f"{label}_open")

        # Gentle clearance lift for any arm currently low near the support surface or behind a ledger obstacle.
        # Skip straight +Z Cartesian lifting if an arm was forced BELOW support_z (e.g. under a table lip),
        # so we don't drive upward into the underside of the support plane before un-wedging in joint space.
        ws_top_z = float(rt.profile.workspace_max[2]) - 0.03
        sup_z_now = rt.support_z
        if clear_lift_m > 0.0:
            for a in selected:
                dist = rt.governor.origin_distance()[a]["position_m"]
                if dist <= 0.04:
                    continue
                cur = rt.obs.arms[a].ee_pose
                cur_grasp = rt.grasp_point(a)
                cur_tip_z = float(rt.fingertip_point(a)[2])
                if sup_z_now is not None and math.isfinite(float(sup_z_now)) and cur_tip_z < float(sup_z_now) - 0.012:
                    continue
                home_grasp = rt.planner.model.grasp_pose_from_flange(rt.governor.origin[a]).position
                req_grasp_z = rt.ledger.required_transit_z(cur_grasp, home_grasp)
                need_lift = rt.governor.support_clearance_lift_m(cur, clear_lift_m=clear_lift_m)
                if req_grasp_z is not None and req_grasp_z > float(cur_grasp[2]) + 0.01:
                    need_lift = max(need_lift, min(0.28, float(req_grasp_z - cur_grasp[2])))
                if sup_z_now is not None and math.isfinite(float(sup_z_now)) and float(cur.rotation()[2, 0]) < -0.25:
                    ledger_max_top = max(
                        (float(e.top_z) for e in getattr(rt.ledger, "_entries", {}).values()),
                        default=float(sup_z_now),
                    )
                    safe_high_grasp_z = max(
                        float(sup_z_now) + 0.25,
                        min(float(sup_z_now) + 0.32, ledger_max_top + 0.04),
                    )
                    if float(cur_grasp[2]) < safe_high_grasp_z - 0.01:
                        for cand_grasp_z in (
                            safe_high_grasp_z,
                            float(sup_z_now) + 0.20,
                            float(cur_grasp[2]) + need_lift,
                        ):
                            cand_need = cand_grasp_z - float(cur_grasp[2])
                            if cand_need <= need_lift + 1e-4:
                                break
                            cand_flange_z = min(ws_top_z, float(cur.position[2]) + cand_need)
                            cand_pose = Pose(
                                np.array([cur.position[0], cur.position[1], cand_flange_z]),
                                cur.quaternion,
                            )
                            q_cand, _, _ = rt.planner.solve_ik(a, cand_pose, seed=rt.obs.arms[a].joints)
                            if q_cand is not None:
                                need_lift = cand_flange_z - float(cur.position[2])
                                break
                            # Near pure top-down orientation, the flange sits above the grasp point and can hit
                            # the upper reach envelope; relaxing wrist pitch slightly while keeping grasp XY
                            # strictly vertical (dx=dy=0) extends vertical grasp clearance cleanly.
                            ca, sa = math.cos(math.radians(-25.0)), math.sin(math.radians(-25.0))
                            ry_relax = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)
                            r_relax = cur.rotation() @ ry_relax
                            grasp_up = Pose.from_rot_pos(
                                r_relax,
                                np.array([float(cur_grasp[0]), float(cur_grasp[1]), float(cand_grasp_z)]),
                            )
                            fl_relax = rt.planner.model.flange_pose_from_grasp(grasp_up)
                            if float(fl_relax.position[2]) <= ws_top_z:
                                q_rel, _, _ = rt.planner.solve_ik(a, fl_relax, seed=rt.obs.arms[a].joints)
                                if q_rel is not None:
                                    rt.motion.move_to(
                                        a,
                                        fl_relax,
                                        path="line",
                                        final=True,
                                        guard_drop=False,
                                        avoid_obstacles=False,
                                        label=f"{label}_{a}_lift",
                                    )
                                    need_lift = 0.0
                                    break
                if need_lift > 0.01:
                    tgt_z = min(ws_top_z, float(cur.position[2]) + need_lift)
                    if tgt_z > float(cur.position[2]) + 0.01:
                        lifted = Pose(np.array([cur.position[0], cur.position[1], tgt_z]), cur.quaternion)
                        rt.motion.move_to(
                            a,
                            lifted,
                            path="line",
                            final=True,
                            guard_drop=False,
                            avoid_obstacles=False,
                            label=f"{label}_{a}_lift",
                        )

        if open_after_lift:
            rt.motion.set_grippers(open_after_lift, settle_steps=4, label=f"{label}_open_clear")

        targets = {a: rt.governor.origin[a] for a in selected}
        if len(targets) == 2:
            res = rt.motion.move_both(targets, paths={"left": "joint", "right": "joint"}, final=True, label=label)
            if res["status"] == "tracking_reached" and rt.governor.at_origin():
                return {"status": "at_initial_pose", "at_origin": True, "detail": res}

        # Per-arm sequential fallback (obstacle-aware arc -> joint -> closed-loop table-clearing joint recovery).
        per_arm: dict[str, Any] = {}
        for a in selected:
            r = rt.motion.move_to(a, rt.governor.origin[a], path="auto", final=True, guard_drop=False, avoid_obstacles=True, label=f"{label}_{a}")
            if r["status"] != "tracking_reached":
                r = rt.motion.move_to(a, rt.governor.origin[a], path="joint", final=True, guard_drop=False, avoid_obstacles=False, label=f"{label}_{a}_j")
            if r["status"] != "tracking_reached":
                # Closed-loop direct joint convergence toward exact episode-start joint vector (with out-of-bound /
                # under-surface un-wedge via outward base yaw before folding shoulder/elbow above support_z).
                from knowin_agent.backends.base import ArmCommand
                from knowin_agent.backends.robodojo.kinematics import unwrap_physx_joints
                from knowin_agent.robot_model.arx_x5 import LOWER_LIMITS, UPPER_LIMITS

                q_cur = rt.obs.arms[a].joints.copy()
                q_cur_canon, branch_off = unwrap_physx_joints(q_cur)
                q_home_canon, _ = unwrap_physx_joints(rt.governor.origin_joints[a])
                stages_canon: list[np.ndarray] = []
                if sup_z_now is not None and math.isfinite(float(sup_z_now)):
                    _, origs, _ = rt.planner.model.fk_frames(a, q_cur_canon)
                    tip_z_cur = float(rt.fingertip_point(a)[2])
                    if tip_z_cur < float(sup_z_now) - 0.010 or any(float(o[2]) < float(sup_z_now) for o in origs[1:]):
                        j0_out, q_unwrap = rt.planner.model.safe_retract_joints(a, q_cur_canon)
                        q_swing = np.clip(q_cur_canon.copy(), LOWER_LIMITS - 1.2, UPPER_LIMITS + 1.2)
                        q_swing[0] = j0_out
                        stages_canon.extend([q_swing, q_unwrap])
                stages_canon.append(q_home_canon)

                obs = rt.obs
                q_hold = {arm_k: rt.executor.hold_joints(arm_k) for arm_k in ARMS}
                q_from = q_cur
                ticks_home = 0
                for q_to_canon in stages_canon:
                    _, active_branch = unwrap_physx_joints(q_from)
                    q_to = q_to_canon + active_branch
                    dq = q_to - q_from
                    n = min(48, max(1, int(math.ceil(float(np.max(np.abs(dq))) / 0.085))))
                    for k in range(1, n + 1):
                        q_step = q_from + (k / n) * dq
                        cmds = {
                            arm_k: ArmCommand(
                                ee_pose=None,
                                gripper=obs.arms[arm_k].gripper_command,
                                joints=(q_step if arm_k == a else q_hold[arm_k]),
                            )
                            for arm_k in ARMS
                        }
                        obs = rt.executor.step(cmds)
                        ticks_home += 1
                        rt.note_motion(obs.tick)
                    q_from = obs.arms[a].joints.copy()

                # Closed-loop terminal convergence settle at q_home on active 2*pi branch.
                _, final_branch = unwrap_physx_joints(obs.arms[a].joints)
                q_home = q_home_canon + final_branch
                dp, da = obs.arms[a].ee_pose.errors_to(rt.governor.origin[a])
                for _ in range(14):
                    if dp <= 0.012 and da <= 0.06:
                        break
                    cmds = {
                        arm_k: ArmCommand(
                            ee_pose=None,
                            gripper=obs.arms[arm_k].gripper_command,
                            joints=(q_home if arm_k == a else q_hold[arm_k]),
                        )
                        for arm_k in ARMS
                    }
                    obs = rt.executor.step(cmds)
                    ticks_home += 1
                    rt.note_motion(obs.tick)
                    dp, da = obs.arms[a].ee_pose.errors_to(rt.governor.origin[a])
                q_obs_can, q_obs_br = unwrap_physx_joints(obs.arms[a].joints)
                rt.executor.sync_hold_joints(
                    a, q_home if dp <= 0.02 else (q_obs_br + np.clip(q_obs_can, LOWER_LIMITS, UPPER_LIMITS))
                )
                r = {
                    "status": "tracking_reached" if dp <= 0.02 else "blocked",
                    "ticks": ticks_home,
                    "position_error_mm": round(dp * 1000.0, 2),
                    "rotation_error_deg": round(math.degrees(da), 2),
                    "path": "direct_joint_home",
                }
            per_arm[a] = r
        rows_now = rt.governor.origin_distance()
        at_init = rt.governor.at_origin(rows_now)
        selected_rows = {a: r for a, r in rows_now.items() if a in selected}
        selected_at_init = bool(selected_rows) and rt.governor.at_origin(selected_rows)
        return {
            "status": (
                "at_initial_pose"
                if at_init
                else ("selected_at_initial_pose" if selected_at_init else "origin_unverified")
            ),
            "at_origin": at_init,
            "selected_at_origin": selected_at_init,
            "moves": per_arm,
            "origin_distance": rows_now,
        }

    def dither_insert(
        arm: str,
        axis: Sequence[float],
        depth_m: float,
        *,
        entry_xyz: Optional[Any] = None,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float]] = None,
        max_offset_m: float = 0.0045,
        retract_m: float = 0.004,
        max_attempts: int = 6,
        final: bool = False,
        label: str = "dither_insert",
    ) -> dict[str, Any]:
        """Classic chamfer-guided micro-dithered axial insertion along unit 3D vector ``axis``.

        When ``entry_xyz`` is supplied, aligns the chosen working point (e.g. ``frame='tool'`` for an
        offset held tip or shaft) directly onto ``entry_xyz`` before advancing smoothly with
        ``slow_mode=True, allow_contact=True`` and micro-dithering transverse offsets on rim catch.
        """
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        d = finite_vector(axis, 3, "axis")
        dn = float(np.linalg.norm(d))
        if dn < 1e-8:
            raise ValueError("axis must be non-zero")
        d = d / dn
        target_depth = max(0.004, float(depth_m))

        total_ticks = 0
        if entry_xyz is not None:
            fl_entry = rt.target_flange_pose(
                entry_xyz,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                quaternion=quaternion,
                frame=frame,
                arm=arm,
                tool_point_xyz=tool_point_xyz,
            )
            r_ent = rt.motion.move_to(
                arm,
                fl_entry,
                path="auto",
                guard_drop=False,
                avoid_obstacles=False,
                slow_mode=True,
                allow_contact=True,
                allow_yaw_flip=False,
                settle_ticks=3,
                label=f"{label}_align",
            )
            total_ticks += int(r_ent.get("ticks", 0))
            if r_ent["status"] not in ("tracking_reached", "contact_stopped"):
                return {"status": r_ent["status"], "stage": "align", "detail": r_ent}

        # Construct orthonormal transverse basis (u_ax, v_ax) perpendicular to insertion axis.
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(d[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(d, ref)
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-9)
        v_ax = np.cross(d, u_ax)

        start_pose = rt.obs.arms[arm].ee_pose
        start_pos = start_pose.position.copy()
        start_quat = start_pose.quaternion.copy()

        r1 = min(float(max_offset_m), 0.0028)
        r2 = float(max_offset_m)
        pattern: list[tuple[float, float]] = [(0.0, 0.0), (r1, 0.0), (-r1, 0.0), (0.0, r1), (0.0, -r1)]
        if r2 > r1 + 0.0006:
            pattern.extend([(r2, r2), (-r2, -r2), (r2, -r2), (-r2, r2)])
        pattern = pattern[: max(1, int(max_attempts) + 1)]

        best_adv = 0.0
        best_off = (0.0, 0.0)
        attempts_log: list[dict[str, Any]] = []

        for idx, (ou, ov) in enumerate(pattern):
            lat = u_ax * ou + v_ax * ov
            if idx > 0:
                # Gently back up and shift laterally before retrying axial advance.
                cur_p = rt.obs.arms[arm].ee_pose.position
                cur_adv = float(np.dot(cur_p - start_pos, d))
                back_adv = max(0.0, cur_adv - float(retract_m))
                prep_pose = Pose(start_pos + d * back_adv + lat, start_quat)
                rp = rt.motion.move_to(
                    arm,
                    prep_pose,
                    path="line",
                    final=final,
                    guard_drop=False,
                    avoid_obstacles=False,
                    slow_mode=True,
                    allow_contact=True,
                    allow_yaw_flip=False,
                    label=f"{label}_shift_{idx}",
                )
                total_ticks += int(rp.get("ticks", 0))

            goal_pose = Pose(start_pos + d * target_depth + lat, start_quat)
            res = rt.motion.move_to(
                arm,
                goal_pose,
                path="line",
                final=final,
                guard_drop=False,
                avoid_obstacles=False,
                slow_mode=True,
                allow_contact=True,
                allow_yaw_flip=False,
                label=f"{label}_push_{idx}",
            )
            total_ticks += int(res.get("ticks", 0))
            reached_p = rt.obs.arms[arm].ee_pose.position
            adv = float(np.dot(reached_p - start_pos, d))
            if adv > best_adv:
                best_adv = adv
                best_off = (ou, ov)
            attempts_log.append(
                {
                    "attempt": idx,
                    "offset_mm": [round(ou * 1000.0, 2), round(ov * 1000.0, 2)],
                    "advance_mm": round(adv * 1000.0, 2),
                    "status": res["status"],
                    "resistance_axis": res.get("resistance_axis"),
                }
            )
            if adv >= target_depth - 0.0035:
                return {
                    "status": "inserted",
                    "arm": arm,
                    "advance_m": round(adv, 4),
                    "target_depth_m": round(target_depth, 4),
                    "offset_mm": [round(ou * 1000.0, 2), round(ov * 1000.0, 2)],
                    "attempts": len(attempts_log),
                    "ticks": total_ticks,
                    "log": attempts_log,
                }

        return {
            "status": "partial_insert" if best_adv >= 0.5 * target_depth else "blocked",
            "arm": arm,
            "advance_m": round(best_adv, 4),
            "target_depth_m": round(target_depth, 4),
            "best_offset_mm": [round(best_off[0] * 1000.0, 2), round(best_off[1] * 1000.0, 2)],
            "attempts": len(attempts_log),
            "ticks": total_ticks,
            "log": attempts_log,
        }

    return {
        "look_down": look_down,
        "observe": observe,
        "pick": pick,
        "thin_wall_pick": thin_wall_pick,
        "rim_wall_pick": thin_wall_pick,
        "place": place,
        "retract_along_tool": retract_along_tool,
        "retreat_reverse_tool": retract_along_tool,
        "release_supported": release_supported,
        "handover": handover,
        "dither_insert": dither_insert,
        "return_home": return_home,
    }
