"""Extracted RoboDojo ARX-X5 manipulation primitive handlers (press, tilt, pour, push)."""

from __future__ import annotations

import asyncio
import math
from typing import Any, Optional

import numpy as np

from ..runtime.evidence import (
    AdmittedAction,
    _RECEPTACLE_TOKENS,
    _is_rim_grasp_label,
    _label_tokens,
)
from ..types import ActionReceipt
from .robodojo_constants import (
    _CLOSE_CMD_MAX,
    _CONTACT_ARRIVAL_ANG_DEG,
    _CONTACT_ARRIVAL_POS_MM,
    _CUROBO_MAX_POS_MM,
    _CUROBO_MAX_ROT_DEG,
    _CUROBO_MAX_STEP_JUMP_RAD,
    _EMPTY_GRIP_NORM,
    _FREE_ARM_CRUISE_RAD,
    _FREE_ARM_STEP_RAD,
    _FREE_ARRIVAL_ANG_DEG,
    _FREE_ARRIVAL_POS_MM,
    _FULL_JAW_WIDTH_M,
    _LOADED_ARM_CRUISE_RAD,
    _LOADED_ARM_STEP_RAD,
    _MAX_SEG_STEPS,
    _MIN_LOW_GRASP_Z,
    _SLOW_ARM_CRUISE_RAD,
    _SLOW_ARM_STEP_RAD,
    _TRACKED_ARM_STEP_RAD,
    _TRAP_RAMP_STEPS,
)
from .robodojo_kinematics import (
    ARM_BASE_ORIGIN,
    TABLE_SURFACE_Z,
    TIP_OFFSET_M,
    X5A_JOINT_LIMITS,
    X5ArmKinematics,
    flange_pose_to_grasp_values,
    grasp_values_to_flange_pose,
    j6_pour_spout_dir,
    matrix_to_quat_wxyz,
    orientation_error_deg,
    panda_radial_yaw_to_x5_yaw,
    preflight_arm_chain,
    preflight_arm_chain_cone,
    quat_wxyz_to_matrix,
    resample_joint_polyline,
    resample_path_fixed_steps,
    resample_path_trapezoidal,
    trapezoidal_step_count,
)
from .robodojo_perception import (
    HEAD_CAM,
    IMG_H,
    IMG_W,
    compute_rim_grasp_pose,
    compute_side_grasp_pose,
    ee_pose_to_wrist_cam,
    encode_png,
    ground_wrist_target,
    make_zoom_crop_png,
    stereo_refine_object,
    world_to_pixel,
    wrap180,
)


class RoboDojoToolPrimitivesMixin:
    async def _exec_press(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        assert admitted.target_xyz is not None
        tx, ty, z_top = admitted.target_xyz
        count = max(1, min(9, int(a.get("count", 1))))
        arm = self._select_arm_for_target((tx, ty), allow_switch=not self._arm_held[self._active_arm])
        if self._arm_held[arm]:
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=0,
                finished_t=self.clock.now(),
                fault_code="arm_busy",
                detail=f"{arm} arm is holding {self._held_ref}; release before pressing",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        await self._retract_other_arm_if_blocking(arm, (tx, ty), cancel_ev)
        if cancel_ev.is_set() or self.is_episode_end():
            return ActionReceipt(
                ok=self.is_episode_end(),
                status="episode_end" if self.is_episode_end() else "preempted",
                steps_executed=0,
                finished_t=self.clock.now(),
                end_proprio=self._last_proprio,
                task_success=False,
            )
        if arm != self._active_arm:
            self._active_arm = arm
            self._push_frame()

        other = "right" if arm == "left" else "left"
        steps_total = 0
        t_onset: Optional[float] = None
        yaw_deg = 0.0
        self._arm_yaw_deg[arm] = yaw_deg

        # 1. Close jaws cleanly into a compact poker (NEVER claiming _arm_held or empty_grasp)
        if self._latched_grip[arm] > _CLOSE_CMD_MAX:
            q_arm = self._arm_joints(arm).astype(np.float32)
            q_other = self._arm_joints(other).astype(np.float32)
            n_close = 6
            for _ in range(n_close):
                if cancel_ev.is_set() or self.is_episode_end():
                    break
                if t_onset is None:
                    t_onset = self.clock.now()
                await self._step_official_action_async(
                    {
                        f"{arm}_arm_joint_state": q_arm.copy(),
                        f"{other}_arm_joint_state": q_other.copy(),
                        f"{arm}_ee_joint_state": np.asarray([0.0], dtype=np.float32),
                        f"{other}_ee_joint_state": np.asarray([self._latched_grip[other]], dtype=np.float32),
                    }
                )
                steps_total += 1
                await asyncio.sleep(0)
            self._latched_grip[arm] = 0.0
            self._arm_held[arm] = False

        hover_z = float(min(0.95, max(z_top + 0.055, TABLE_SURFACE_Z + 0.095)))
        contact_z = float(max(_MIN_LOW_GRASP_Z + 0.018, z_top + 0.022))
        depress_z = float(max(_MIN_LOW_GRASP_Z, z_top - 0.028))
        completed_presses = 0
        press_oid = int(a["obj_id"]) if a.get("obj_id") is not None else None
        press_fault_code: Optional[str] = None
        press_fault_detail = ""

        for k in range(count):
            if cancel_ev.is_set() or self.is_episode_end() or self.is_episode_end():
                if not self.is_episode_end():
                    press_fault_code = "preempted" if cancel_ev.is_set() else ("episode_end" if self.is_episode_end() else "budget")
                    press_fault_detail = f"press interrupted before cycle {k+1}/{count}"
                break
            # Hover above button (skip if already aligned above it from previous press)
            gv_now = self._grasp_values(arm)
            need_hover = (
                gv_now is None
                or math.hypot(gv_now["x"] - tx, gv_now["y"] - ty) > 0.015
                or abs(gv_now["z"] - hover_z) > 0.020
            )
            if need_hover:
                path_h, tp_h, _, err_h = await self._plan_arm_hybrid_async(
                    arm, (tx, ty, hover_z), pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg, strict_contact=False, allow_radial_tilt=False
                )
                if err_h is not None or path_h is None:
                    press_fault_code = "ik_plan_fail"
                    press_fault_detail = f"press hover failed ({err_h}) after {completed_presses}/{count}"
                    break
                s_h, t_h, f_h = await self._play_joint_path(
                    arm, path_h, grip_target=0.0, profile="normal", cancel_ev=cancel_ev
                )
                steps_total += s_h
                t_onset = t_onset or t_h
                if f_h is not None:
                    press_fault_code = f_h
                    press_fault_detail = f"press hover stopped ({f_h}) after {completed_presses}/{count}"
                    break
                arr_h, _, _, arr_hs = self._check_arrival(arm, tp_h, strict=False)
                if not arr_h:
                    press_fault_code = "arrival_error"
                    press_fault_detail = f"press hover arrival failed ({arr_hs}) after {completed_presses}/{count}"
                    break
                if k == 0 and self.enable_stereo_rebind and self.sam3_url and press_oid is not None:
                    if self._try_stereo_refine(press_oid):
                        ref_el = self.scene_mgr.current().by_obj_id(press_oid)
                        if ref_el is not None:
                            tx, ty, _ = ref_el.center_xyz
                            z_top = float(ref_el.z_top)
                            hover_z = float(min(0.95, max(z_top + 0.055, TABLE_SURFACE_Z + 0.095)))
                            contact_z = float(max(_MIN_LOW_GRASP_Z + 0.018, z_top + 0.022))
                            depress_z = float(max(_MIN_LOW_GRASP_Z, z_top - 0.028))

            # Stage 1: strict straight Cartesian descent to contact top, then Stage 2: bounded local depression
            contact_meas_z: Optional[float] = None
            for stage_name, stage_z, prof in (("contact", contact_z, "normal"), ("depress", depress_z, "slow")):
                path_d, tp_d, err_d = None, None, None
                if stage_name == "depress":
                    # Stay strictly in the current elbow configuration for the short 1-5cm downward press
                    # so multi-seed/CuRobo planners never elbow-flip away from the button surface.
                    q_cur = self._arm_joints(arm)
                    kin_p = self._kin_map[arm]
                    fp_dep = grasp_values_to_flange_pose(tx, ty, stage_z, pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg)
                    sol_dep = kin_p.solve_ik(
                        np.array(fp_dep[:3], dtype=np.float64),
                        quat_wxyz_to_matrix(fp_dep[3:7]),
                        q_cur,
                    )
                    if sol_dep.ok and sol_dep.clearance_ok and float(np.max(np.abs(sol_dep.q - q_cur))) <= 0.65:
                        path_d = resample_joint_polyline([q_cur, sol_dep.q], 0.045)
                        tp_d = fp_dep
                if path_d is None:
                    path_d, tp_d, _, err_d = await self._plan_arm_hybrid_async(
                        arm, (tx, ty, stage_z), pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg, strict_contact=True, allow_radial_tilt=False
                    )
                    if stage_name == "depress" and path_d is not None and len(path_d) > 0:
                        q_cur = self._arm_joints(arm)
                        if float(np.max(np.abs(np.asarray(path_d[-1]) - q_cur))) > 0.85:
                            err_d = "depress_elbow_flip_rejected"
                            path_d = None
                if err_d is not None or path_d is None:
                    press_fault_code = "ik_plan_fail"
                    press_fault_detail = f"press {stage_name} strict IK failed ({err_d}) after {completed_presses}/{count}"
                    break
                s_d, t_d, f_d = await self._play_joint_path(
                    arm, path_d, grip_target=0.0, profile=prof, cancel_ev=cancel_ev
                )
                steps_total += s_d
                t_onset = t_onset or t_d
                if f_d is not None:
                    press_fault_code = f_d
                    press_fault_detail = f"press {stage_name} stopped ({f_d}) after {completed_presses}/{count}"
                    break
                if stage_name == "contact":
                    arr_d, _, _, arr_ds = self._check_arrival(arm, tp_d, strict=True)
                    if not arr_d:
                        press_fault_code = "arrival_error"
                        press_fault_detail = f"press {stage_name} arrival failed ({arr_ds}) after {completed_presses}/{count}"
                        break
                    gv_c = self._grasp_values(arm)
                    contact_meas_z = float(gv_c["z"]) if gv_c is not None else contact_z
                else:
                    # Spring-loaded button intentionally resists vertical Z penetration on depress:
                    # require tight XY (<=25mm) & orientation (<=18deg) + genuine measured downward travel
                    # from contact_meas_z (above noise) or verified physical resistance after downward progress.
                    gv_dep = self._grasp_values(arm)
                    fl_dep = self._ee_pose(arm)
                    if gv_dep is not None and fl_dep is not None:
                        xy_mm = math.hypot(float(gv_dep["x"]) - tx, float(gv_dep["y"]) - ty) * 1000.0
                        ang_deg = orientation_error_deg(fl_dep[3:7], tp_d[3:7])
                        R_fl_dep = quat_wxyz_to_matrix(fl_dep[3:7])
                        tip_z = float(fl_dep[2]) + float(TIP_OFFSET_M) * float(R_fl_dep[2, 0])
                        ref_z = contact_meas_z if contact_meas_z is not None else z_top
                        meas_drop = float(ref_z) - float(gv_dep["z"])
                        planned_drop = max(0.0, contact_z - depress_z)
                        z_resisted = bool(self._last_path_z_resisted.get(arm, False))
                        z_blocked = z_resisted or ((float(gv_dep["z"]) - depress_z) >= 0.008)
                        if planned_drop >= 0.008:
                            depressed_ok = (
                                (
                                    xy_mm <= 22.0
                                    and ang_deg <= 12.0
                                    and meas_drop >= 0.0055
                                    and float(gv_dep["z"]) <= hover_z - 0.035
                                    and (
                                        (tip_z <= z_top - 0.002)
                                        or (z_blocked and tip_z <= z_top + 0.012)
                                    )
                                )
                                or self.is_episode_end()
                            )
                        else:
                            depressed_ok = float(gv_dep["z"]) <= depress_z + 0.006 or self.is_episode_end()
                        arr_d = (xy_mm <= 25.0) and (ang_deg <= 18.0) and depressed_ok
                        warn_note = (
                            "; button may already have actuated — inspect before pressing again"
                            if (not arr_d and meas_drop >= 0.003 and xy_mm <= 25.0)
                            else ""
                        )
                        arr_ds = (
                            f"depress_xy={xy_mm:.0f}mm,ang={ang_deg:.0f}deg,"
                            f"tip_z={tip_z:.3f}m,z={gv_dep['z']:.3f}m(contact={ref_z:.3f}m,drop={meas_drop*1000:.1f}mm,res={int(z_resisted)},blk={int(z_blocked)}){warn_note}"
                        )
                    else:
                        arr_d, _, _, arr_ds = self._check_arrival(arm, tp_d, strict=False)
                    if not arr_d:
                        press_fault_code = "arrival_error"
                        press_fault_detail = f"press {stage_name} arrival failed ({arr_ds}) after {completed_presses}/{count}"
                        break
                    s_dw, t_dw, f_dw = await self._dwell_gripper(arm, 0.0, 4, cancel_ev)
                    steps_total += s_dw
                    t_onset = t_onset or t_dw
                    if f_dw is not None and not self.is_episode_end():
                        press_fault_code = f_dw
                        press_fault_detail = f"press dwell stopped ({f_dw}) after {completed_presses}/{count}"
                        break
            if press_fault_code is not None:
                break

            # Stage 3: strict straight vertical retraction so spring button releases above 95%
            path_u, tp_u, _, err_u = await self._plan_arm_hybrid_async(
                arm, (tx, ty, hover_z), pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg, strict_contact=True, allow_radial_tilt=False
            )
            if err_u is not None or path_u is None:
                press_fault_code = "ik_plan_fail"
                press_fault_detail = f"press retract strict IK failed ({err_u}) after {completed_presses}/{count}"
                break
            s_u, t_u, f_u = await self._play_joint_path(
                arm, path_u, grip_target=0.0, profile="normal", cancel_ev=cancel_ev
            )
            steps_total += s_u
            t_onset = t_onset or t_u
            if f_u is not None and not self.is_episode_end():
                press_fault_code = f_u
                press_fault_detail = f"press retract stopped ({f_u}) after {completed_presses}/{count}"
                break
            arr_u, _, _, arr_us = self._check_arrival(arm, tp_u, strict=False)
            if not arr_u and not self.is_episode_end():
                press_fault_code = "arrival_error"
                press_fault_detail = f"press retract arrival failed ({arr_us}) after {completed_presses}/{count}"
                break
            completed_presses += 1

        self._push_frame()
        if completed_presses > 0:
            self._completed_ops.append(f"pressed {a.get('ref')} {completed_presses}x")
        if self.is_episode_end():
            return ActionReceipt(
                ok=True,
                status="task_done",
                steps_executed=steps_total,
                phys_onset_t=t_onset or self.clock.now(),
                finished_t=self.clock.now(),
                detail=f"{arm} pressed {a.get('ref')} {completed_presses}/{count}x",
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=True,
            )
        if press_fault_code is not None:
            return ActionReceipt(
                ok=False,
                status="preempted" if press_fault_code == "preempted" else ("budget" if press_fault_code == "budget" else "fault"),
                steps_executed=steps_total,
                phys_onset_t=t_onset or self.clock.now(),
                finished_t=self.clock.now(),
                fault_code=press_fault_code,
                detail=press_fault_detail,
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        return ActionReceipt(
            ok=True,
            status="completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"{arm} pressed {a.get('ref')} {completed_presses}/{count}x",
            rebound_drift_m=admitted.rebound_drift_m,
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_tilt(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        arm = self._active_arm
        gv = self._grasp_values(arm)
        if gv is None:
            return ActionReceipt(ok=False, status="fault", fault_code="no_proprio", detail="missing ee_pose")
        req_p = float(a["pitch_deg"])
        req_r = float(a["roll_deg"])
        prof = str(a.get("profile", "normal"))
        target_xyz = (gv["x"], gv["y"], max(TABLE_SURFACE_Z + 0.025, gv["z"]))
        yaw_deg = float(self._arm_yaw_deg[arm])
        path, tp_ach, pnote, err = await self._plan_arm_hybrid_async(
            arm, target_xyz, pitch_deg=req_p, roll_deg=req_r, yaw_deg=yaw_deg, allow_radial_tilt=False
        )
        if err is not None or path is None:
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=0,
                finished_t=self.clock.now(),
                fault_code="ik_plan_fail",
                detail=f"tilt ({req_p:.0f},{req_r:.0f}) unreachable on {arm} arm ({err})",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        # M4-C: Upgrade large free-air wrist reorientations (>=30deg) from slow->normal ONLY when
        # well above table and nearby static scene obstacles AND every waypoint passes clearance checks.
        if (
            prof == "slow"
            and float(gv["z"]) >= TABLE_SURFACE_Z + 0.10
            and (
                abs(req_p - float(self._arm_pitch_deg[arm])) >= 30.0
                or abs(req_r - float(self._arm_roll_deg[arm])) >= 30.0
            )
        ):
            snap_t = self.scene_mgr.current()
            max_near_z = max(
                (
                    float(el.z_top)
                    for el in snap_t.elements.values()
                    if el.visible
                    and not el.attached
                    and math.hypot(float(el.center_xyz[0]) - float(gv["x"]), float(el.center_xyz[1]) - float(gv["y"])) <= 0.16
                ),
                default=TABLE_SURFACE_Z,
            )
            if float(gv["z"]) >= max_near_z + 0.04:
                kin_t = self._kin_map[arm]
                other_t = "right" if arm == "left" else "left"
                other_pts_t = self._kin_map[other_t].centerline_points(self._arm_joints(other_t))
                tz_t = TABLE_SURFACE_Z + (min(0.06, 0.5 * self._arm_held_extent_z[arm]) if self._arm_held[arm] else 0.0)
                if all(
                    kin_t.check_table_clearance(qw, table_z=tz_t)
                    and kin_t.arm_gap_to_points(qw, other_pts_t) >= 0.075
                    for qw in path
                ):
                    prof = "normal"
        steps, t_onset, fault = await self._play_joint_path(
            arm, path, grip_target=None, profile=prof, cancel_ev=cancel_ev
        )
        if fault is not None:
            return ActionReceipt(
                ok=False,
                status="fault" if fault != "budget" else "budget",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code=fault,
                detail=f"tilt interrupted ({fault})",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        self._arm_pitch_deg[arm] = req_p
        self._arm_roll_deg[arm] = req_r
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"{arm} tilted pitch={req_p:.0f} roll={req_r:.0f} ({pnote})",
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_pour(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        arm = self._active_arm
        if not self._arm_held[arm]:
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=0,
                finished_t=self.clock.now(),
                fault_code="not_holding",
                detail=f"{arm} arm is not holding a container to pour",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        assert admitted.target_xyz is not None
        tx, ty, z_top = admitted.target_xyz
        deg = float(min(155.0, max(45.0, float(a.get("deg", 140.0)))))
        await self._retract_other_arm_if_blocking(arm, (tx, ty), cancel_ev)

        # Offset pour start slightly toward active arm side of the target rim so lip arcs over center
        side_sign = -1.0 if arm == "left" else 1.0
        px = float(np.clip(tx + side_sign * 0.055, -0.60, 0.60))
        py = float(np.clip(ty - 0.025, -0.35, 0.35))
        pz = float(min(1.06, max(z_top + 0.14, TABLE_SURFACE_Z + 0.20)))
        kin = self._kin_map[arm]

        # Choose kinematics-verified pour trajectory BEFORE moving:
        # Mode A: if already side-grasped (pitch >= 55), approach side-held and roll joint 6 toward target (+X or -X)
        # Mode B: from top-down grasp, aim wrist pitch (+deg, verified reachable on both X5 arms) toward target rim
        use_j6_pour = self._arm_pitch_deg[arm] >= 55.0
        pour_yaw = math.degrees(math.atan2(ty - py, tx - px)) - 90.0
        while pour_yaw > 180.0:
            pour_yaw -= 360.0
        while pour_yaw < -180.0:
            pour_yaw += 360.0

        if use_j6_pour:
            grasp_pitch = float(self._arm_pitch_deg[arm])
            grasp_yaw = float(self._arm_yaw_deg[arm]) if abs(float(self._arm_yaw_deg[arm])) <= 45.0 else 0.0
            j6_dir = -1.0 if arm == "right" else 1.0
            target_j6_deg = float(deg)
            if deg >= 120.0:
                # For angled side-grasps (e.g. pitch=70deg), solve smallest J6 roll achieving
                # a true >=43deg downward mouth angle (d_z <= -0.68) so narrow-neck bottles drain completely.
                for cand_d in range(int(math.ceil(deg)), 162, 2):
                    if float(j6_pour_spout_dir(grasp_pitch, j6_dir * math.radians(cand_d), grasp_yaw)[2]) <= -0.68:
                        target_j6_deg = float(cand_d)
                        break
            d_flow = j6_pour_spout_dir(grasp_pitch, j6_dir * math.radians(target_j6_deg), grasp_yaw)
            mid_deg = 0.5 * (min(110.0, target_j6_deg) + target_j6_deg)
            d_mid = j6_pour_spout_dir(grasp_pitch, j6_dir * math.radians(mid_deg), grasp_yaw)
            raw_ext_z = float(self._arm_held_extent_z[arm])
            req_l_mouth = a.get("l_mouth")
            if req_l_mouth is not None:
                l_mouth = float(np.clip(float(req_l_mouth), 0.03, 0.14))
            elif raw_ext_z > 0.02:
                l_mouth = float(np.clip(0.5 * raw_ext_z, 0.05, 0.11))
            else:
                l_mouth = 0.075
            r_cup_clear = 0.030 * math.hypot(float(d_flow[0]), float(d_flow[1]))
            z_mouth_target = float(z_top) + 0.042 + r_cup_clear
            px_c = float(np.clip(tx - l_mouth * float(d_mid[0]), -0.60, 0.60))
            py_c = float(np.clip(ty - l_mouth * float(d_mid[1]), -0.35, 0.35))
            pz_c = float(min(1.06, max(z_mouth_target - l_mouth * float(d_flow[2]), float(z_top) + l_mouth + 0.030, TABLE_SURFACE_Z + 0.15)))
            path_app, _, pnote, err_app = await self._plan_arm_hybrid_async(
                arm, (px_c, py_c, pz_c), pitch_deg=grasp_pitch, roll_deg=0.0, yaw_deg=grasp_yaw, allow_radial_tilt=False
            )
            if err_app is not None or path_app is None:
                # Clean IK fallback to uncompensated side offset at y=ty (never behind target!)
                px_fb = float(np.clip(tx + side_sign * 0.065, -0.60, 0.60))
                py_fb = float(np.clip(ty, -0.35, 0.35))
                pz_fb = float(min(1.06, max(float(z_top) + 0.12, TABLE_SURFACE_Z + 0.18)))
                path_app, _, pnote, err_app = await self._plan_arm_hybrid_async(
                    arm, (px_fb, py_fb, pz_fb), pitch_deg=grasp_pitch, roll_deg=0.0, yaw_deg=0.0, allow_radial_tilt=False
                )
            if err_app is not None or path_app is None:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="ik_plan_fail",
                    detail=f"pour side-approach failed ({err_app}) at ({px_c:.2f},{py_c:.2f},{pz_c:.2f})",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            q_base = path_app[-1].copy()
            q5_lim = X5A_JOINT_LIMITS[5][1] if j6_dir > 0.0 else X5A_JOINT_LIMITS[5][0]
            max_j6_rad = max(0.0, abs(float(q5_lim) - float(q_base[5])) - 0.02)
            eff_j6_rad = min(math.radians(target_j6_deg), max_j6_rad)
            deg = math.degrees(eff_j6_rad)
            q_pour = q_base.copy()
            q_pour[5] = float(np.clip(q_base[5] + j6_dir * eff_j6_rad, X5A_JOINT_LIMITS[5][0], X5A_JOINT_LIMITS[5][1]))
            if deg > 115.0:
                q_s1 = q_base.copy()
                q_s1[5] = float(np.clip(q_base[5] + j6_dir * math.radians(105.0), X5A_JOINT_LIMITS[5][0], X5A_JOINT_LIMITS[5][1]))
                pour_stages = [
                    (resample_joint_polyline([q_base, q_s1], 0.085), 10),
                    (resample_joint_polyline([q_s1, q_pour], 0.070), 32),
                ]
            else:
                pour_stages = [(resample_joint_polyline([q_base, q_pour], 0.080), 32)]
            ret_waypoints = [resample_joint_polyline([q_pour, q_base], 0.11)]
        else:
            # Pre-validate approach + multi-step pitch arc (45 -> 75 -> deg) + return upright via IK
            path_app, _, pnote, err_app = await self._plan_arm_hybrid_async(
                arm, (px, py, pz), pitch_deg=0.0, roll_deg=0.0, yaw_deg=pour_yaw, allow_radial_tilt=True
            )
            if err_app is not None or path_app is None:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="ik_plan_fail",
                    detail=f"pour approach failed ({err_app}) at ({px:.2f},{py:.2f},{pz:.2f})",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            q_cur = path_app[-1].copy()
            arc_qs = [q_cur]
            final_cands = [cand for cand in (deg, 130.0, 118.0, 105.0) if cand <= deg + 1e-6]
            if not final_cands:
                final_cands = [deg]
            # Deduplicate preserving descending order
            final_cands = list(dict.fromkeys(round(c, 2) for c in final_cands))
            for pd in (55.0, 95.0):
                if pd >= deg - 5.0:
                    continue
                fp_w = grasp_values_to_flange_pose(px, py, pz, pitch_deg=pd, roll_deg=0.0, yaw_deg=pour_yaw)
                sol = kin.solve_ik(np.array([px, py, pz], dtype=np.float64), quat_wxyz_to_matrix(fp_w[3:7]), q_cur)
                if not sol.ok or not sol.clearance_ok:
                    fp_w2 = grasp_values_to_flange_pose(tx, max(-0.35, ty - 0.055), pz, pitch_deg=pd, roll_deg=0.0, yaw_deg=0.0)
                    sol = kin.solve_ik(
                        np.array([tx, max(-0.35, ty - 0.055), pz], dtype=np.float64),
                        quat_wxyz_to_matrix(fp_w2[3:7]),
                        q_cur,
                    )
                    if not sol.ok or not sol.clearance_ok:
                        return ActionReceipt(
                            ok=False, status="fault", fault_code="ik_plan_fail",
                            detail=f"pour tilt waypoint pitch={pd:.0f}deg unreachable on {arm} arm",
                            held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                        )
                q_cur = sol.q
                arc_qs.append(q_cur)
            final_sol = None
            for pd_fin in final_cands:
                fp_w = grasp_values_to_flange_pose(px, py, pz, pitch_deg=pd_fin, roll_deg=0.0, yaw_deg=pour_yaw)
                sol = kin.solve_ik(np.array([px, py, pz], dtype=np.float64), quat_wxyz_to_matrix(fp_w[3:7]), q_cur)
                if not sol.ok or not sol.clearance_ok:
                    fp_w2 = grasp_values_to_flange_pose(tx, max(-0.35, ty - 0.055), pz, pitch_deg=pd_fin, roll_deg=0.0, yaw_deg=0.0)
                    sol = kin.solve_ik(
                        np.array([tx, max(-0.35, ty - 0.055), pz], dtype=np.float64),
                        quat_wxyz_to_matrix(fp_w2[3:7]),
                        q_cur,
                    )
                if sol.ok and sol.clearance_ok:
                    final_sol = sol
                    deg = float(pd_fin)
                    break
            if final_sol is None:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="ik_plan_fail",
                    detail=f"pour final tilt waypoint (<= {deg:.0f}deg) unreachable on {arm} arm",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            arc_qs.append(final_sol.q)
            pour_stages = [(resample_joint_polyline(arc_qs, 0.04), 50)]
            ret_waypoints = [resample_joint_polyline(list(reversed(arc_qs)), 0.045)]

        steps_total = 0
        t_onset: Optional[float] = None
        s1, t1, f1 = await self._play_joint_path(arm, path_app, grip_target=None, profile="normal", cancel_ev=cancel_ev)
        steps_total += s1
        t_onset = t_onset or t1
        if f1 is not None or cancel_ev.is_set() or self.is_episode_end():
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("fault" if f1 else "preempted"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f1 or "", detail=f"pour approach stopped ({f1 or 'preempted'})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        other = "right" if arm == "left" else "left"
        pour_fault: Optional[str] = None
        for seg, hold_cap in pour_stages:
            s2, t2, f2 = await self._play_joint_path(arm, seg, grip_target=None, profile="slow", cancel_ev=cancel_ev)
            steps_total += s2
            t_onset = t_onset or t2
            if f2 is not None or cancel_ev.is_set() or self.is_episode_end():
                pour_fault = f2
                break
            # Hold tilted at this stage for gentle onset / complete draining (budget & slip aware)
            q_hold = self._arm_joints(arm).astype(np.float32)
            q_oth = self._arm_joints(other).astype(np.float32)
            rem_after_ret = max(0, 100 - (25 if self.requires_home else 10))
            n_pour_hold = min(int(hold_cap), max(6, rem_after_ret), 100)
            slipped_hold = False
            for _ in range(n_pour_hold):
                if cancel_ev.is_set() or self.is_episode_end():
                    break
                if self._arm_held[arm] and not self._arm_zero_echo_hold[arm] and self._measured_grip_norm(arm) <= _EMPTY_GRIP_NORM:
                    slipped_hold = True
                    pour_fault = "proprio_slip"
                    break
                await self._step_official_action_async(
                    {
                        f"{arm}_arm_joint_state": q_hold.copy(),
                        f"{other}_arm_joint_state": q_oth.copy(),
                        f"{arm}_ee_joint_state": np.asarray([self._latched_grip[arm]], dtype=np.float32),
                        f"{other}_ee_joint_state": np.asarray([self._latched_grip[other]], dtype=np.float32),
                    }
                )
                steps_total += 1
                await asyncio.sleep(0)
            if slipped_hold or cancel_ev.is_set() or self.is_episode_end():
                break
        # Smoothly return container upright
        for seg in ret_waypoints:
            if cancel_ev.is_set() or self.is_episode_end():
                break
            s3, t3, _ = await self._play_joint_path(arm, seg, grip_target=None, profile="normal", cancel_ev=cancel_ev)
            steps_total += s3
            t_onset = t_onset or t3
        if not use_j6_pour:
            self._arm_pitch_deg[arm] = 0.0
            self._arm_roll_deg[arm] = 0.0
        self._push_frame()
        if pour_fault is not None:
            return ActionReceipt(
                ok=self.is_episode_end(),
                status="episode_end" if self.is_episode_end() else "fault",
                steps_executed=steps_total,
                phys_onset_t=t_onset or self.clock.now(),
                finished_t=self.clock.now(),
                fault_code=pour_fault,
                detail=f"{arm} pour stopped ({pour_fault}) at {deg:.0f}deg",
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        self._completed_ops.append(f"poured into {a.get('ref')}")
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"{arm} poured into {a.get('ref')} ({deg:.0f}deg, upright restored)",
            rebound_drift_m=admitted.rebound_drift_m,
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_push(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        x1, y1 = float(a["x1"]), float(a["y1"])
        x2, y2 = float(a["x2"]), float(a["y2"])
        pz = float(a["z"]) if a.get("z") is not None else (TABLE_SURFACE_Z + 0.025)
        pz = max(TABLE_SURFACE_Z + 0.012, min(1.05, pz))
        hover_z = min(1.08, pz + 0.08)

        # Choose nearest free arm unless active arm already holds a pushing tool (broom/set-square)
        allow_switch = not self._arm_held[self._active_arm]
        arm = self._select_arm_for_target((0.5 * (x1 + x2), 0.5 * (y1 + y2)), allow_switch=allow_switch)
        await self._retract_other_arm_if_blocking(arm, (x1, y1), cancel_ev)
        await self._retract_other_arm_if_blocking(arm, (x2, y2), cancel_ev)
        if arm != self._active_arm:
            self._active_arm = arm
            self._push_frame()

        yaw_deg = float(self._arm_yaw_deg[arm]) if self._arm_held[arm] else 0.0
        pitch_deg = float(self._arm_pitch_deg[arm]) if self._arm_held[arm] else 0.0
        roll_deg = float(self._arm_roll_deg[arm]) if self._arm_held[arm] else 0.0
        use_rt = abs(pitch_deg) < 1e-3 and abs(roll_deg) < 1e-3

        # Pre-validate approach, descend, interpolated linear sweep, and retract IK BEFORE moving
        path_app, _, _, err_app = await self._plan_arm_hybrid_async(
            arm, (x1, y1, hover_z), pitch_deg=pitch_deg, roll_deg=roll_deg, yaw_deg=yaw_deg, allow_radial_tilt=use_rt
        )
        if err_app is not None or path_app is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                detail=f"push approach failed ({err_app}) at ({x1:.2f},{y1:.2f},{hover_z:.2f})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        kin = self._kin_map[arm]
        q_prev = path_app[-1].copy()
        sweep_dist = math.hypot(x2 - x1, y2 - y1)
        n_seg = max(4, min(24, int(math.ceil(sweep_dist / 0.015))))
        pts_xyz = [(x1, y1, pz)] + [
            (x1 + (x2 - x1) * (k / n_seg), y1 + (y2 - y1) * (k / n_seg), pz) for k in range(1, n_seg + 1)
        ] + [(x2, y2, hover_z)]
        sweep_qs = [q_prev]
        for wx, wy, wz in pts_xyz:
            fp_w = grasp_values_to_flange_pose(wx, wy, wz, pitch_deg=pitch_deg, roll_deg=roll_deg, yaw_deg=yaw_deg)
            R_w = quat_wxyz_to_matrix(fp_w[3:7])
            sol = (
                kin.solve_ik_with_radial_tilt(np.array([wx, wy, wz], dtype=np.float64), R_w, q_prev)
                if use_rt
                else kin.solve_ik(np.array([wx, wy, wz], dtype=np.float64), R_w, q_prev)
            )
            if not sol.ok or not sol.clearance_ok:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="ik_plan_fail",
                    detail=f"push waypoint ({wx:.2f},{wy:.2f},{wz:.2f}) unreachable/clearance fail on {arm} arm",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            q_prev = sol.q
            sweep_qs.append(q_prev)

        steps_total = 0
        t_onset: Optional[float] = None
        grip_cmd: Optional[float] = None if self._arm_held[arm] else 0.0
        s1, t1, f1 = await self._play_joint_path(arm, path_app, grip_target=grip_cmd, profile="normal", cancel_ev=cancel_ev)
        steps_total += s1
        t_onset = t_onset or t1
        if f1 is None and not cancel_ev.is_set() and not self.is_episode_end():
            # Descend -> flat linear sweep -> retract (never lifting while in contact!)
            desc_traj = resample_joint_polyline(sweep_qs[:2], 0.045)
            sweep_traj = resample_joint_polyline(sweep_qs[1:-1], 0.04)
            ret_traj = resample_joint_polyline(sweep_qs[-2:], 0.05)
            for traj, prof in ((desc_traj, "slow"), (sweep_traj, "slow"), (ret_traj, "normal")):
                if cancel_ev.is_set() or self.is_episode_end():
                    break
                sk, tk, fk = await self._play_joint_path(arm, traj, grip_target=grip_cmd, profile=prof, cancel_ev=cancel_ev)
                steps_total += sk
                t_onset = t_onset or tk
                if fk is not None:
                    f1 = fk
                    break
        self._push_frame()
        if f1 is not None:
            return ActionReceipt(
                ok=False, status="fault" if f1 != "budget" else "budget",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f1, detail=f"push stopped ({f1})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"{arm} pushed ({x1:.2f},{y1:.2f})->({x2:.2f},{y2:.2f}) at z={pz:.3f}",
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

