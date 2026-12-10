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

        r_hov = rt.motion.move_to(arm, flange_hover, path="auto", guard_drop=False, label=f"{label}_hover")
        if r_hov["status"] not in ("tracking_reached",):
            return {"status": r_hov["status"], "stage": "hover", "detail": r_hov}

        r_desc = rt.motion.move_to(arm, flange_grasp, path="line", guard_drop=False, avoid_obstacles=False, precision=True, label=f"{label}_descend")
        if r_desc["status"] not in ("tracking_reached", "blocked"):
            return {"status": r_desc["status"], "stage": "descend", "detail": r_desc}

        g_close = rt.motion.set_gripper(arm, close_width, settle_steps=settle_ticks, label=f"{label}_close")
        r_lift = rt.motion.move_to(arm, flange_lift, path="line", guard_drop=True, avoid_obstacles=False, label=f"{label}_lift")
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
        hover_m: float = 0.08,
        retreat_m: float = 0.08,
        open_width: float = 1.0,
        settle_ticks: int = 5,
        label: str = "place",
    ) -> dict[str, Any]:
        """Standard hover -> linear descend -> open -> settle -> vertical retreat placement."""
        pt = rt.memory.resolve_xyz(xyz)
        hover_pt = pt + np.array([0.0, 0.0, float(hover_m)])
        retreat_pt = pt + np.array([0.0, 0.0, float(retreat_m)])

        flange_hover = rt.target_flange_pose(hover_pt, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="grasp", arm=arm)
        flange_place = rt.target_flange_pose(pt, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="grasp", arm=arm)
        flange_retreat = rt.target_flange_pose(retreat_pt, yaw=yaw, pitch=pitch, roll=roll, quaternion=quaternion, frame="grasp", arm=arm)

        r_hov = rt.motion.move_to(arm, flange_hover, path="auto", label=f"{label}_hover")
        if r_hov["status"] != "tracking_reached":
            return {"status": r_hov["status"], "stage": "hover", "detail": r_hov}

        r_desc = rt.motion.move_to(
            arm, flange_place, path="line", avoid_obstacles=False, precision=True, allow_contact=True, label=f"{label}_descend"
        )
        if r_desc["status"] not in ("tracking_reached", "blocked", "contact_stopped"):
            return {"status": r_desc["status"], "stage": "descend", "detail": r_desc}

        g_open = rt.motion.set_gripper(arm, open_width, settle_steps=settle_ticks, label=f"{label}_open")
        rt.wait(ticks=3)
        r_ret = rt.motion.move_to(arm, flange_retreat, path="line", guard_drop=False, avoid_obstacles=False, label=f"{label}_retreat")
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
                or (probe_res.get("status") == "contact_stopped" and lag_z_mm <= -2.5)
            )
            if not tactile_support:
                probe_travel_mm = round(float(start_grasp[2] - rt.grasp_point(arm)[2]) * 1000.0, 2)
                jaw_spread = float(rt.obs.arms[arm].gripper_opening) - w0
                # Jaws forced open while descending clamped: the held object is pressed onto something
                # below even if the arm itself registered no lag. Lifting back would drag it off its seat.
                pressed = jaw_spread >= SUPPORT_JAW_SPREAD
                if pressed:
                    rt.executor.sync_hold_joints(arm, rt.obs.arms[arm].joints)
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
                    "lifted_back": not pressed,
                    "probe_travel_mm": probe_travel_mm,
                    "resistance_axis": res_ax,
                    "lag_vector_mm": probe_res.get("lag_vector_mm"),
                    "probe": probe_res,
                }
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
        donor_yaw: Optional[float] = None,
        donor_pitch: float = 0.0,
        donor_roll: float = 0.0,
        receiver_yaw: Optional[float] = None,
        receiver_pitch: float = 0.0,
        receiver_roll: float = 90.0,
        approach_standoff_m: float = 0.07,
        label: str = "handover",
    ) -> dict[str, Any]:
        """Pure-geometry mid-air bimanual handover with positive receiver grip verification."""
        if donor_arm == receiver_arm or donor_arm not in ARMS or receiver_arm not in ARMS:
            raise ValueError("donor_arm and receiver_arm must be distinct valid arms")
        pt = rt.memory.resolve_xyz(transfer_xyz)
        d_yaw = (0.0 if donor_arm == "left" else 180.0) if donor_yaw is None else float(donor_yaw)
        r_yaw = wrap180(d_yaw + 180.0) if receiver_yaw is None else float(receiver_yaw)

        donor_flange = rt.target_flange_pose(pt, yaw=d_yaw, pitch=donor_pitch, roll=donor_roll, frame="grasp", arm=donor_arm)
        recv_rot = gripper_orientation(r_yaw, receiver_pitch, receiver_roll)
        recv_flange = rt.target_flange_pose(pt, quaternion=quat_from_rot(recv_rot), frame="grasp", arm=receiver_arm)
        standoff_pt = pt - recv_rot[:, 0] * float(approach_standoff_m)
        recv_standoff = rt.target_flange_pose(standoff_pt, quaternion=quat_from_rot(recv_rot), frame="grasp", arm=receiver_arm)

        # Open receiver first and move donor to transfer point.
        rt.motion.set_gripper(receiver_arm, 1.0, settle_steps=3, label=f"{label}_recv_open")
        r_donor = rt.motion.move_to(donor_arm, donor_flange, path="auto", label=f"{label}_donor")
        if r_donor["status"] != "tracking_reached":
            return {"status": r_donor["status"], "stage": "donor_pose", "detail": r_donor}

        r_pre = rt.motion.move_to(
            receiver_arm, recv_standoff, path="auto", guard_drop=False, min_clearance_m=0.002, label=f"{label}_recv_pre"
        )
        if r_pre["status"] != "tracking_reached":
            return {"status": r_pre["status"], "stage": "receiver_standoff", "detail": r_pre}

        r_in = rt.motion.move_to(
            receiver_arm,
            recv_flange,
            path="line",
            guard_drop=False,
            avoid_obstacles=False,
            min_clearance_m=0.002,
            label=f"{label}_recv_in",
        )
        if r_in["status"] not in ("tracking_reached", "blocked"):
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
        if open_grippers:
            to_open = {a: 1.0 for a in selected if not rt.governor.gripper_fully_open(a)}
            if to_open:
                rt.motion.set_grippers(to_open, settle_steps=4, label=f"{label}_open")

        # Gentle clearance lift for any arm currently low near the support surface or behind a ledger obstacle.
        ws_top_z = float(rt.profile.workspace_max[2]) - 0.03
        if clear_lift_m > 0.0:
            for a in selected:
                dist = rt.governor.origin_distance()[a]["position_m"]
                if dist <= 0.04:
                    continue
                cur = rt.obs.arms[a].ee_pose
                cur_grasp = rt.grasp_point(a)
                home_grasp = rt.planner.model.grasp_pose_from_flange(rt.governor.origin[a]).position
                req_grasp_z = rt.ledger.required_transit_z(cur_grasp, home_grasp)
                need_lift = rt.governor.support_clearance_lift_m(cur, clear_lift_m=clear_lift_m)
                if req_grasp_z is not None and req_grasp_z > float(cur_grasp[2]) + 0.01:
                    need_lift = max(need_lift, min(0.16, float(req_grasp_z - cur_grasp[2])))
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

        targets = {a: rt.governor.origin[a] for a in selected}
        if len(targets) == 2:
            res = rt.motion.move_both(targets, paths={"left": "joint", "right": "joint"}, final=True, label=label)
            if res["status"] == "tracking_reached" and rt.governor.at_origin():
                return {"status": "at_initial_pose", "at_origin": True, "detail": res}

        # Per-arm sequential fallback (obstacle-aware arc -> joint -> direct joint-space interpolation).
        per_arm: dict[str, Any] = {}
        for a in selected:
            r = rt.motion.move_to(a, rt.governor.origin[a], path="auto", final=True, guard_drop=False, avoid_obstacles=True, label=f"{label}_{a}")
            if r["status"] != "tracking_reached":
                r = rt.motion.move_to(a, rt.governor.origin[a], path="joint", final=True, guard_drop=False, avoid_obstacles=False, label=f"{label}_{a}_j")
            if r["status"] != "tracking_reached":
                # Direct joint convergence toward exact episode-start joint vector.
                q_cur = rt.obs.arms[a].joints.copy()
                q_home = rt.governor.origin_joints[a]
                dq = q_home - q_cur
                n = max(1, int(math.ceil(float(np.max(np.abs(dq))) / 0.20)))
                from knowin_agent.backends.base import ArmCommand

                obs = rt.obs
                q_hold = {arm_k: rt.executor.hold_joints(arm_k) for arm_k in ARMS}
                for k in range(1, n + 1):
                    q_step = q_cur + (k / n) * dq
                    cmds = {
                        arm_k: ArmCommand(ee_pose=None, gripper=obs.arms[arm_k].gripper_command, joints=(q_step if arm_k == a else q_hold[arm_k]))
                        for arm_k in ARMS
                    }
                    obs = rt.executor.step(cmds)
                    rt.note_motion(obs.tick)
                dp, da = obs.arms[a].ee_pose.errors_to(rt.governor.origin[a])
                r = {
                    "status": "tracking_reached" if dp <= 0.02 else "blocked",
                    "position_error_mm": round(dp * 1000.0, 2),
                    "rotation_error_deg": round(math.degrees(da), 2),
                    "path": "direct_joint_home",
                }
            per_arm[a] = r
        at_init = rt.governor.at_origin()
        return {
            "status": "at_initial_pose" if at_init else "origin_unverified",
            "at_origin": at_init,
            "moves": per_arm,
            "origin_distance": rt.governor.origin_distance(),
        }

    def dither_insert(
        arm: str,
        axis: Sequence[float],
        depth_m: float,
        *,
        max_offset_m: float = 0.0045,
        retract_m: float = 0.004,
        max_attempts: int = 6,
        final: bool = False,
        label: str = "dither_insert",
    ) -> dict[str, Any]:
        """Classic chamfer-guided micro-dithered axial insertion along unit 3D vector ``axis``.

        Advances smoothly with ``slow_mode=True, allow_contact=True``; if blocked early by a rim or
        wall mismatch, backs up slightly and searches tiny transverse offsets perpendicular to ``axis``.
        """
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        d = finite_vector(axis, 3, "axis")
        dn = float(np.linalg.norm(d))
        if dn < 1e-8:
            raise ValueError("axis must be non-zero")
        d = d / dn
        target_depth = max(0.004, float(depth_m))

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
        total_ticks = 0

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
