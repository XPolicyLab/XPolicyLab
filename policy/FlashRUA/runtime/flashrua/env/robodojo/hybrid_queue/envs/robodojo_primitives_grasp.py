"""Extracted RoboDojo ARX-X5 manipulation primitive handlers (pick, pick_rim, pick_side, place, handover)."""

from __future__ import annotations

import asyncio
import math
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ..runtime.evidence import (
    AdmittedAction,
    _RECEPTACLE_TOKENS,
    _is_rim_grasp_label,
    _label_tokens,
    resolve_affordance_pose,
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


class RoboDojoGraspPrimitivesMixin:
    async def _exec_pick(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        oid = a.get("obj_id")
        el = self.scene_mgr.current().by_obj_id(int(oid)) if oid is not None else None
        coord_pick = (oid is None) and (v == "pick") and (admitted.target_xyz is not None)
        if el is None and not coord_pick:
            return ActionReceipt(ok=False, status="fault", fault_code="stale_target", detail=f"{a.get('ref')} missing")
        if el is not None:
            el_toks = _label_tokens(el.label)
            el_min_span = min(
                max(0.0, float(el.bbox_max[0]) - float(el.bbox_min[0])),
                max(0.0, float(el.bbox_max[1]) - float(el.bbox_min[1])),
            )
            # Explicit `pick_rim` always uses rim grasp. Auto-rim on `pick` fires for wide vessels (bowls/baskets/pots)
            # or wide cups/mugs exceeding jaw span (>8.2cm), while narrow/upside-down cups (<=8.2cm) default to top body grasp.
            is_narrow_cup = bool(el_toks & {"cup", "mug", "glass"}) and not bool(
                el_toks & {"bowl", "basket", "bucket", "pot", "pan", "plate"}
            )
            use_rim = (v == "pick_rim") or (
                _is_rim_grasp_label(el.label) and ((not is_narrow_cup) or el_min_span > 0.082)
            )
            do_servo = bool(a.get("servo", False)) and not use_rim
            tx_c, ty_c = float(el.center_xyz[0]), float(el.center_xyz[1])
            tgt_tag = el.ref
        else:
            assert admitted.target_xyz is not None
            use_rim = False
            do_servo = False
            tx_c, ty_c = float(admitted.target_xyz[0]), float(admitted.target_xyz[1])
            tgt_tag = f"({tx_c:.3f},{ty_c:.3f},{float(admitted.target_xyz[2]):.3f})"
        had_explicit_arm = self._explicit_arm is not None
        primary_arm, busy_err = self._select_free_arm_for_pick((tx_c, ty_c), consume_explicit=False)
        if primary_arm is None:
            self._explicit_arm = None
            return ActionReceipt(
                ok=False, status="fault", fault_code="arm_busy", detail=busy_err or "all arms busy",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        if use_rim:
            if a.get("radius_m") is not None:
                r_rim = float(a["radius_m"])
            else:
                dx_b = max(0.0, float(el.bbox_max[0]) - float(el.bbox_min[0]))
                dy_b = max(0.0, float(el.bbox_max[1]) - float(el.bbox_min[1]))
                r_rim = 0.42 * min(dx_b, dy_b)
            if not (0.02 <= r_rim <= 0.12):
                return ActionReceipt(
                    ok=False, status="fault", fault_code="bad_rim_geometry",
                    detail=f"implausible rim radius {r_rim:.3f}m for {el.ref}({el.label}); inspect or specify radius",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )

        def _preflight_pick_arm(
            cand_arm: str, *, apply_reach_gate: bool
        ) -> Tuple[Optional[Tuple[dict[str, float], dict[str, float], dict[str, float]]], str]:
            """Side-effect-free full-chain bounded-cone preflight for one candidate free arm."""
            cand_other = "right" if cand_arm == "left" else "left"
            cand_kin = self._kin_map[cand_arm]
            cand_other_pts = self._kin_map[cand_other].centerline_points(self._arm_joints(cand_other))
            cand_q = self._arm_joints(cand_arm)
            if use_rim:
                rim_info = compute_rim_grasp_pose(
                    x=tx_c,
                    y=ty_c,
                    z_rim=float(el.z_top),
                    radius_m=r_rim,
                    base_xy=self._arm_base_xy(cand_arm),
                    rim_inset_m=0.006,
                    min_grasp_z=_MIN_LOW_GRASP_Z,
                )
                c_gx, c_gy, c_gz = rim_info["x"], rim_info["y"], rim_info["z"]
                c_yaw_cands = list(rim_info["yaw_candidates"])
                c_hdz = (0.10, 0.07, 0.05)
                c_ldz = (0.12, 0.08, 0.05)
            else:
                assert admitted.target_xyz is not None
                c_gx, c_gy, c_gz_raw = admitted.target_xyz
                if el is not None:
                    c_gz = self._robodojo_top_grasp_z(el, float(c_gz_raw))
                    yaw0 = wrap180(
                        float(a["yaw_deg"]) if a.get("yaw_deg") is not None else float(self._obj_yaw_deg.get(el.obj_id, 0.0))
                    )
                else:
                    c_gz = max(_MIN_LOW_GRASP_Z, float(c_gz_raw))
                    yaw0 = wrap180(float(a["yaw_deg"])) if a.get("yaw_deg") is not None else 0.0
                if a.get("yaw_deg") is not None:
                    c_yaw_cands = [yaw0, wrap180(yaw0 + 180.0)]
                else:
                    c_yaw_cands = [yaw0, wrap180(yaw0 + 180.0), wrap180(yaw0 + 90.0), wrap180(yaw0 - 90.0)]
                c_hdz = (0.11, 0.08, 0.06, 0.04)
                c_ldz = (0.12, 0.08, 0.05)
            if apply_reach_gate:
                bx_c, by_c = self._arm_base_xy(cand_arm)
                if math.hypot(float(c_gx) - float(bx_c), float(c_gy) - float(by_c)) > 0.56:
                    return None, "alt_arm_out_of_reach"
            c_best_cfg: Optional[Tuple[dict[str, float], dict[str, float], dict[str, float]]] = None
            c_best_cost = float("inf")
            c_best_tilt = float("inf")
            c_why = "no_candidate"
            for yaw_c in c_yaw_cands:
                found_for_yaw = False
                for hdz in c_hdz:
                    hz = min(0.98, max(c_gz + 0.03, c_gz + hdz))
                    for ldz in c_ldz:
                        lz = min(0.98, max(c_gz + 0.04, c_gz + ldz))
                        p_hov_c = {"x": c_gx, "y": c_gy, "z": hz, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": yaw_c}
                        p_gr_c = {"x": c_gx, "y": c_gy, "z": c_gz, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": yaw_c}
                        p_lf_c = {"x": c_gx, "y": c_gy, "z": lz, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": yaw_c}
                        ok_c, cost_c, wps_c, tilt_c, why_c = preflight_arm_chain_cone(
                            cand_kin, cand_q, [(p_hov_c, False), (p_gr_c, True), (p_lf_c, True)], cand_other_pts,
                            contact_idx=1, tilt_angles_deg=(0.0, 6.0, 10.0, 14.0, 18.0),
                        )
                        if ok_c:
                            if (tilt_c, cost_c) < (c_best_tilt, c_best_cost):
                                c_best_tilt = tilt_c
                                c_best_cost = cost_c
                                c_best_cfg = (wps_c[0], wps_c[1], wps_c[2])
                            found_for_yaw = True
                            break
                        c_why = why_c
                    if found_for_yaw:
                        break
            return c_best_cfg, c_why

        # Side-effect-free preflight on primary arm first.
        # If the planner explicitly requested an arm (`arm left|right`) and the free opposing arm is blocking it,
        # retract the blocking arm and retry the requested arm BEFORE ever falling back to the opposing arm!
        arm = primary_arm
        best_cfg, last_reason = _preflight_pick_arm(primary_arm, apply_reach_gate=False)
        alt_arm = "right" if primary_arm == "left" else "left"
        if best_cfg is None and not self._arm_held[alt_arm]:
            gv_alt = self._grasp_values(alt_arm)
            alt_blocking = gv_alt is not None and math.hypot(float(gv_alt["x"]) - tx_c, float(gv_alt["y"]) - ty_c) <= 0.28
            if had_explicit_arm and alt_blocking:
                await self._retract_other_arm_if_blocking(primary_arm, (tx_c, ty_c), cancel_ev)
                if cancel_ev.is_set() or self.is_episode_end():
                    return ActionReceipt(
                        ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "preempted",
                        steps_executed=0, finished_t=self.clock.now(), held_ref=self._held_ref,
                        end_proprio=self._last_proprio, task_success=False,
                    )
                best_cfg, last_reason = _preflight_pick_arm(primary_arm, apply_reach_gate=False)
            if best_cfg is None:
                alt_cfg, alt_why = _preflight_pick_arm(alt_arm, apply_reach_gate=True)
                if alt_cfg is not None:
                    arm = alt_arm
                    best_cfg = alt_cfg
                elif (not had_explicit_arm) and alt_blocking:
                    await self._retract_other_arm_if_blocking(primary_arm, (tx_c, ty_c), cancel_ev)
                    if cancel_ev.is_set() or self.is_episode_end():
                        return ActionReceipt(
                            ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "preempted",
                            steps_executed=0, finished_t=self.clock.now(), held_ref=self._held_ref,
                            end_proprio=self._last_proprio, task_success=False,
                        )
                    best_cfg, last_reason = _preflight_pick_arm(primary_arm, apply_reach_gate=False)

        # Consume one-shot explicit arm preference now that preflight selection is decided
        self._explicit_arm = None
        if best_cfg is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                detail=f"{v} {tgt_tag} full-chain preflight failed on {arm} ({last_reason})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        p_hov, p_gr, p_lf = best_cfg
        # Retract blocking FREE opposing arm only for the winning arm (never retracts a held arm)
        await self._retract_other_arm_if_blocking(arm, (float(p_gr["x"]), float(p_gr["y"])), cancel_ev)
        if cancel_ev.is_set() or self.is_episode_end():
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "preempted",
                steps_executed=0, finished_t=self.clock.now(), held_ref=self._held_ref,
                end_proprio=self._last_proprio, task_success=False,
            )
        if arm != self._active_arm:
            self._active_arm = arm
            self._push_frame()
        kin = self._kin_map[arm]
        other = "right" if arm == "left" else "left"
        p_eff = float(p_gr["pitch_deg"])
        r_eff = float(p_gr["roll_deg"])
        y_eff = float(p_gr["yaw_deg"])
        self._arm_pitch_deg[arm] = p_eff
        self._arm_roll_deg[arm] = r_eff
        self._arm_yaw_deg[arm] = y_eff
        steps_total = 0
        t_onset: Optional[float] = None

        # Phase 1: Open & move to hover preserving exact preflighted orientation (p_eff, r_eff, y_eff)
        path_h, tp_h, _, err_h = await self._plan_arm_hybrid_async(
            arm, (p_hov["x"], p_hov["y"], p_hov["z"]), pitch_deg=p_eff, roll_deg=r_eff, yaw_deg=y_eff,
            strict_contact=False, allow_radial_tilt=False,
        )
        if err_h is not None or path_h is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail", detail=f"{v} hover plan failed ({err_h})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        s_h, t_h, f_h = await self._play_joint_path(arm, path_h, grip_target=1.0, profile="normal", cancel_ev=cancel_ev)
        steps_total += s_h
        t_onset = t_onset or t_h
        if f_h is not None:
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("preempted" if f_h == "preempted" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_h, detail=f"{v} hover stopped ({f_h})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        arr_h, _, _, arr_hs = self._check_arrival(arm, tp_h, strict=False)
        if not arr_h:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arrival_error", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"{v} hover arrival failed ({arr_hs})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Phase 1.5: Decoupled post-hover stereo Z-calibration AND optional wrist XY servo!
        revalidated_target = False
        if el is not None and self.enable_stereo_rebind and self.sam3_url and self._try_stereo_refine(el.obj_id):
            self._push_frame()
            upd_el = self.scene_mgr.current().by_obj_id(el.obj_id)
            if upd_el is not None:
                if use_rim:
                    dx_b = max(0.0, float(upd_el.bbox_max[0]) - float(upd_el.bbox_min[0]))
                    dy_b = max(0.0, float(upd_el.bbox_max[1]) - float(upd_el.bbox_min[1]))
                    r_new = float(a["radius_m"]) if a.get("radius_m") is not None else float(np.clip(0.42 * min(dx_b, dy_b), 0.025, 0.095))
                    ri = compute_rim_grasp_pose(
                        upd_el.center_xyz[0], upd_el.center_xyz[1], float(upd_el.z_top), r_new,
                        self._arm_base_xy(arm), rim_inset_m=0.006, min_grasp_z=_MIN_LOW_GRASP_Z,
                    )
                    p_gr["x"], p_gr["y"], p_gr["z"] = ri["x"], ri["y"], ri["z"]
                    p_lf["x"], p_lf["y"], p_lf["z"] = ri["x"], ri["y"], min(0.98, ri["z"] + 0.10)
                else:
                    g_xyz, _ = resolve_affordance_pose(upd_el, "grasp")
                    gz_new = self._robodojo_top_grasp_z(upd_el, float(g_xyz[2]))
                    p_gr["x"], p_gr["y"], p_gr["z"] = float(g_xyz[0]), float(g_xyz[1]), gz_new
                    p_lf["x"], p_lf["y"], p_lf["z"] = float(g_xyz[0]), float(g_xyz[1]), min(0.98, gz_new + 0.10)
                    if abs(p_eff) <= 1.0 and abs(r_eff) <= 1.0:
                        y_eff = float(self._obj_yaw_deg.get(upd_el.obj_id, y_eff))
                        p_gr["yaw_deg"] = y_eff
                        p_lf["yaw_deg"] = y_eff
                revalidated_target = True

        if el is not None and do_servo and self.sam3_url:
            es, ss, g_res = await self._run_wrist_servo(
                arm, el.label, hover_z=p_hov["z"], pitch_deg=p_eff, roll_deg=r_eff, z_hint=p_gr["z"],
                expected_xy=(p_gr["x"], p_gr["y"]), max_iters=1, cancel_ev=cancel_ev, obj_id=el.obj_id,
            )
            steps_total += ss
            if es is None and g_res and g_res.get("ok"):
                m_after = self._grasp_values(arm)
                if m_after is not None:
                    p_eff = float(self._arm_pitch_deg[arm])
                    r_eff = float(self._arm_roll_deg[arm])
                    y_eff = float(self._arm_yaw_deg[arm])
                    p_gr["x"], p_gr["y"] = float(m_after["x"]), float(m_after["y"])
                    p_gr["pitch_deg"], p_gr["roll_deg"], p_gr["yaw_deg"] = p_eff, r_eff, y_eff
                    p_lf["x"], p_lf["y"] = float(m_after["x"]), float(m_after["y"])
                    p_lf["pitch_deg"], p_lf["roll_deg"], p_lf["yaw_deg"] = p_eff, r_eff, y_eff
                    revalidated_target = True

        if revalidated_target:
            other_pts_live = self._kin_map[other].centerline_points(self._arm_joints(other))
            live_q = self._arm_joints(arm)
            ok_re, _, why_re = preflight_arm_chain(kin, live_q, [(p_gr, True), (p_lf, True)], other_pts_live)
            if not ok_re:
                # Unified bounded-cone re-preflight from live joints; reject move if updated chain fails!
                cand_hov = {"x": p_gr["x"], "y": p_gr["y"], "z": p_hov["z"], "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": y_eff}
                cand_gr = {"x": p_gr["x"], "y": p_gr["y"], "z": p_gr["z"], "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": y_eff}
                cand_lf = {"x": p_gr["x"], "y": p_gr["y"], "z": p_lf["z"], "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": y_eff}
                ok_c2, _, wps_c2, _, why_c2 = preflight_arm_chain_cone(
                    kin, live_q, [(cand_hov, False), (cand_gr, True), (cand_lf, True)], other_pts_live,
                    contact_idx=1, tilt_angles_deg=(0.0, 6.0, 10.0, 14.0, 18.0),
                )
                if not ok_c2:
                    return ActionReceipt(
                        ok=False, status="fault", fault_code="ik_plan_fail", steps_executed=steps_total,
                        phys_onset_t=t_onset, finished_t=self.clock.now(),
                        detail=f"{v} post-rebind chain preflight failed on {arm} ({why_c2})",
                        held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                    )
                p_hov, p_gr, p_lf = wps_c2[0], wps_c2[1], wps_c2[2]
                p_eff = float(p_gr["pitch_deg"])
                r_eff = float(p_gr["roll_deg"])
                y_eff = float(p_gr["yaw_deg"])
                # Keep aligned over updated XY/orientation before strict descent
                p_al, tp_al, _, e_al = await self._plan_arm_hybrid_async(
                    arm, (p_gr["x"], p_gr["y"], p_hov["z"]), pitch_deg=p_eff, roll_deg=r_eff, yaw_deg=y_eff,
                    strict_contact=False, allow_radial_tilt=False,
                )
                if e_al is None and p_al is not None:
                    s_al, _, f_al = await self._play_joint_path(arm, p_al, grip_target=1.0, profile="normal", cancel_ev=cancel_ev)
                    steps_total += s_al
                    if f_al is not None:
                        return ActionReceipt(
                            ok=False, status="fault", fault_code=f_al, steps_executed=steps_total,
                            phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"{v} re-align stopped ({f_al})",
                            held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                        )
                    arr_al, _, _, _ = self._check_arrival(arm, tp_al, strict=False)
                    if not arr_al:
                        return ActionReceipt(
                            ok=False, status="fault", fault_code="arrival_error", steps_executed=steps_total,
                            phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"{v} re-align arrival failed ({why_re})",
                            held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                        )

        # Phase 2: Strict Cartesian descent from live measured joints -> contact arrival check BEFORE closing!
        path_g, tp_g, _, err_g = await self._plan_arm_hybrid_async(
            arm, (p_gr["x"], p_gr["y"], p_gr["z"]), pitch_deg=p_eff, roll_deg=r_eff, yaw_deg=y_eff,
            strict_contact=True, allow_radial_tilt=False,
        )
        if err_g is not None or path_g is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"{v} strict descent IK failed ({err_g})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        self._last_path_z_resisted[arm] = False
        s_g, t_g, f_g = await self._play_joint_path(arm, path_g, grip_target=1.0, profile="slow", cancel_ev=cancel_ev)
        steps_total += s_g
        t_onset = t_onset or t_g
        if f_g is not None:
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "fault",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_g, detail=f"{v} descent stopped ({f_g})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        arr_g, _, _, arr_gs = self._check_arrival(arm, tp_g, strict=True)
        if not arr_g:
            blk_hint = (
                " (fingertips blocked on top/rim; try pick_side, pick_rim, or another yaw)"
                if self._last_path_z_resisted.get(arm, False)
                else ""
            )
            return ActionReceipt(
                ok=False, status="fault", fault_code="arrival_error", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"{v} contact arrival failed before close ({arr_gs}){blk_hint}",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Phase 3: Close gripper + 3-state grasp verification
        s_cl, _, f_cl = await self._dwell_gripper(arm, 0.0, 10, cancel_ev)
        steps_total += s_cl
        if f_cl is not None and not self.is_episode_end():
            return ActionReceipt(
                ok=False, status="fault", fault_code=f_cl, steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"{v} close interrupted ({f_cl})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        self._arm_pitch_deg[arm] = p_eff
        self._arm_roll_deg[arm] = r_eff
        self._arm_yaw_deg[arm] = y_eff
        ok_g, v_st, g_detail, g_fault = await self._verify_grasp_three_state(
            arm,
            obj_id=el.obj_id if el is not None else None,
            ref=el.ref if el is not None else "coord_grasp",
            allow_uncertain_verify=(use_rim or float(p_gr["z"]) <= 0.788 or el is None),
            intent_str=f"{v} {el.label if el is not None else tgt_tag}",
            cancel_ev=cancel_ev,
        )
        steps_total += v_st
        if not ok_g:
            if el is not None and (g_fault or "empty_grasp") == "empty_grasp" and not use_rim and float(p_gr["z"]) > _MIN_LOW_GRASP_Z + 0.003:
                prev_sd = float(self._empty_grasp_z_stepdown.get(int(el.obj_id), 0.0))
                self._empty_grasp_z_stepdown[int(el.obj_id)] = min(0.020, prev_sd + 0.010)
            return ActionReceipt(
                ok=False, status="fault", fault_code=g_fault or "empty_grasp", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=g_detail,
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Phase 4: Strict vertical lift from live measured joints preserving exact (p_eff, r_eff, y_eff)
        path_l, tp_l, _, err_l = await self._plan_arm_hybrid_async(
            arm, (p_lf["x"], p_lf["y"], p_lf["z"]), pitch_deg=p_eff, roll_deg=r_eff, yaw_deg=y_eff,
            strict_contact=True, allow_radial_tilt=False,
        )
        if err_l is None and path_l is not None:
            s_l, _, f_l = await self._play_joint_path(arm, path_l, grip_target=None, profile="normal", cancel_ev=cancel_ev)
            steps_total += s_l
            if f_l is not None and not self.is_episode_end():
                return ActionReceipt(
                    ok=False, status="fault", fault_code=f_l, steps_executed=steps_total,
                    phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"{v} lift stopped ({f_l})",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
        self._arm_pitch_deg[arm] = p_eff
        self._arm_roll_deg[arm] = r_eff
        self._arm_yaw_deg[arm] = y_eff
        self._push_frame()
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"{'pick_rim' if use_rim else 'pick_top'}({arm}) {g_detail} (yaw={y_eff:.0f}deg)",
            rebound_drift_m=admitted.rebound_drift_m,
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_pick_side(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        oid = a.get("obj_id")
        el = self.scene_mgr.current().by_obj_id(int(oid)) if oid is not None else None
        coord_side = (oid is None) and (admitted.target_xyz is not None)
        if el is None and not coord_side:
            return ActionReceipt(ok=False, status="fault", fault_code="stale_target", detail=f"{a.get('ref')} missing")
        if el is not None:
            tx, ty, tz = float(el.center_xyz[0]), float(el.center_xyz[1]), max(_MIN_LOW_GRASP_Z + 0.015, float(el.center_xyz[2]))
            tgt_tag = el.ref
        else:
            assert admitted.target_xyz is not None
            tx, ty = float(admitted.target_xyz[0]), float(admitted.target_xyz[1])
            tz = max(_MIN_LOW_GRASP_Z + 0.015, float(admitted.target_xyz[2]))
            tgt_tag = f"({tx:.3f},{ty:.3f},{tz:.3f})"
        arm, busy_err = self._select_free_arm_for_pick((tx, ty))
        if arm is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arm_busy", detail=busy_err or "all arms busy",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        await self._retract_other_arm_if_blocking(arm, (tx, ty), cancel_ev)
        if arm != self._active_arm:
            self._active_arm = arm
            self._push_frame()

        if a.get("pitch_deg") is not None:
            req_p = float(a["pitch_deg"])
            nearby = sorted(
                (p for p in (35.0, 45.0, 55.0, 60.0, 70.0, 80.0) if abs(p - req_p) <= 25.0 and abs(p - req_p) > 1.0),
                key=lambda p: abs(p - req_p),
            )
            pitch_cands = [req_p] + nearby
        else:
            pitch_cands = [65.0, 55.0, 75.0, 45.0, 80.0, 35.0]
        kin = self._kin_map[arm]
        other = "right" if arm == "left" else "left"
        other_pts = self._kin_map[other].centerline_points(self._arm_joints(other))
        cur_q = self._arm_joints(arm)
        best_cfg = None
        best_cost = float("inf")
        last_reason = "no_candidate"
        for p_cand in pitch_cands:
            sp = compute_side_grasp_pose(tx, ty, tz, self._arm_base_xy(arm), pitch_deg=p_cand, backoff_m=0.09)
            p_pre, p_gr = sp["pre_grasp"], sp["grasp"]
            for ldz in (0.10, 0.07, 0.04):
                p_lf = {**p_gr, "z": min(1.25, p_gr["z"] + ldz)}
                ok_c, cost_c, why_c = preflight_arm_chain(kin, cur_q, [(p_pre, False), (p_gr, True), (p_lf, True)], other_pts)
                if ok_c and cost_c < best_cost:
                    best_cost = cost_c
                    best_cfg = (p_pre, p_gr, p_lf)
                    break
                last_reason = why_c
            if best_cfg is not None:
                break
        if best_cfg is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                detail=f"pick_side {tgt_tag} preflight failed on {arm} ({last_reason})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        p_pre, p_gr, p_lf = best_cfg
        p_deg, r_deg, y_deg = float(p_gr["pitch_deg"]), 0.0, float(p_gr["yaw_deg"])
        steps_total = 0
        t_onset: Optional[float] = None

        # Phase 1: Open & move to axial pre-grasp
        path_p, tp_p, _, err_p = await self._plan_arm_hybrid_async(
            arm, (p_pre["x"], p_pre["y"], p_pre["z"]), pitch_deg=p_deg, roll_deg=r_deg, yaw_deg=y_deg,
            strict_contact=False, allow_radial_tilt=False,
        )
        if err_p is not None or path_p is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail", detail=f"pick_side pre_grasp failed ({err_p})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        s_p, t_p, f_p = await self._play_joint_path(arm, path_p, grip_target=1.0, profile="normal", cancel_ev=cancel_ev)
        steps_total += s_p
        t_onset = t_onset or t_p
        if f_p is not None:
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "fault",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_p, detail=f"pick_side pre_grasp stopped ({f_p})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        arr_p, _, _, arr_ps = self._check_arrival(arm, tp_p, strict=False)
        if not arr_p:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arrival_error", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"pick_side pre_grasp arrival failed ({arr_ps})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Phase 2: Strict axial entry -> contact arrival check BEFORE closing
        path_g, tp_g, _, err_g = await self._plan_arm_hybrid_async(
            arm, (p_gr["x"], p_gr["y"], p_gr["z"]), pitch_deg=p_deg, roll_deg=r_deg, yaw_deg=y_deg,
            strict_contact=True, allow_radial_tilt=False,
        )
        if err_g is not None or path_g is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"pick_side entry IK failed ({err_g})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        s_g, _, f_g = await self._play_joint_path(arm, path_g, grip_target=1.0, profile="slow", cancel_ev=cancel_ev)
        steps_total += s_g
        if f_g is not None:
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "fault",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_g, detail=f"pick_side entry stopped ({f_g})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        arr_g, _, _, arr_gs = self._check_arrival(arm, tp_g, strict=True)
        if not arr_g:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arrival_error", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"pick_side contact arrival failed ({arr_gs})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Phase 3: Close + 3-state verify + lock side orientation (pitch, roll=0, yaw)
        self._arm_pitch_deg[arm] = p_deg
        self._arm_roll_deg[arm] = 0.0
        self._arm_yaw_deg[arm] = y_deg
        s_cl, _, f_cl = await self._dwell_gripper(arm, 0.0, 10, cancel_ev)
        steps_total += s_cl
        if f_cl is not None and not self.is_episode_end():
            return ActionReceipt(
                ok=False, status="fault", fault_code=f_cl, steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"pick_side close interrupted ({f_cl})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        ok_g, v_st, g_detail, g_fault = await self._verify_grasp_three_state(
            arm,
            obj_id=el.obj_id if el is not None else None,
            ref=el.ref if el is not None else "coord_side_grasp",
            allow_uncertain_verify=(el is None),
            intent_str=f"side grasp {el.label if el is not None else tgt_tag}",
            cancel_ev=cancel_ev,
        )
        steps_total += v_st
        if not ok_g:
            return ActionReceipt(
                ok=False, status="fault", fault_code=g_fault or "empty_grasp", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=g_detail,
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Phase 4: Strict lift keeping exact side orientation
        path_l, _, _, err_l = await self._plan_arm_hybrid_async(
            arm, (p_lf["x"], p_lf["y"], p_lf["z"]), pitch_deg=p_deg, roll_deg=0.0, yaw_deg=y_deg,
            strict_contact=True, allow_radial_tilt=False,
        )
        if err_l is None and path_l is not None:
            s_l, _, f_l = await self._play_joint_path(arm, path_l, grip_target=None, profile="normal", cancel_ev=cancel_ev)
            steps_total += s_l
            if f_l is not None and not self.is_episode_end():
                return ActionReceipt(
                    ok=False, status="fault", fault_code=f_l, steps_executed=steps_total,
                    phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"pick_side lift stopped ({f_l})",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
        self._push_frame()
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"pick_side({arm},pitch={p_deg:.0f},yaw={y_deg:.0f}) {g_detail}",
            rebound_drift_m=admitted.rebound_drift_m,
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_place(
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
            other = "right" if arm == "left" else "left"
            if self._arm_held[other]:
                arm = other
                self._active_arm = arm
                self._push_frame()
            else:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="not_holding",
                    detail="neither arm is holding an object to place",
                    held_ref=None, end_proprio=self._last_proprio, task_success=False,
                )
        assert admitted.target_xyz is not None
        sup_el = self.scene_mgr.current().by_obj_id(int(a["obj_id"])) if a.get("obj_id") is not None else None
        tx, ty, tz = float(admitted.target_xyz[0]), float(admitted.target_xyz[1]), float(admitted.target_xyz[2])
        if sup_el is not None:
            # Re-apply damped active-arm offset + adaptive support release height
            off_x, off_y = self._arm_held_offset_xy[arm]
            ox = max(-0.08, min(0.08, 0.85 * float(off_x)))
            oy = max(-0.08, min(0.08, 0.85 * float(off_y)))
            tx = float(sup_el.center_xyz[0]) + ox
            ty = float(sup_el.center_xyz[1]) + oy
            toks = _label_tokens(sup_el.label)
            is_flat_target = bool(
                toks & {"pad", "mat", "plate", "coaster", "spot", "zone", "marker", "square", "board", "placemat"}
            )
            is_rec = bool(toks & _RECEPTACLE_TOKENS) and not is_flat_target
            is_hol = _is_rim_grasp_label(sup_el.label)
            held_oid = self._arm_held_obj_id[arm]
            held_el_cur = self.scene_mgr.current().by_obj_id(int(held_oid)) if held_oid is not None else None
            held_is_cover_vessel = held_el_cur is not None and bool(
                _label_tokens(held_el_cur.label) & {"cup", "mug", "bowl", "glass", "cover", "lid"}
            )
            if is_rec and not is_hol:
                tz = float(sup_el.z_top) + 0.040
            elif is_hol:
                tz = float(sup_el.z_top) + 0.032
            elif is_flat_target:
                held_hz = 0.5 * max(0.010, float(self._arm_held_extent_z[arm]))
                tz = float(sup_el.z_top) + max(0.010, min(0.022, held_hz + 0.004))
            elif held_is_cover_vessel and float(sup_el.z_top) <= TABLE_SURFACE_Z + 0.045:
                # Covering a low tabletop object with an inverted/hollow cup or bowl: lower over it cleanly instead of dropping from mid-air
                tz = max(TABLE_SURFACE_Z + 0.022, float(sup_el.z_top) + 0.008)
            else:
                held_hz = 0.5 * max(0.015, float(self._arm_held_extent_z[arm]))
                # Keep tabletop stacking release gentle (<= +2.4cm above low blocks even if held object is tall/inverted)
                cap_dz = 0.024 if float(sup_el.z_top) <= TABLE_SURFACE_Z + 0.035 else 0.034
                tz = float(sup_el.z_top) + max(0.014, min(cap_dz, held_hz + 0.006))
        if sup_el is None and tz <= TABLE_SURFACE_Z + 0.020 and self._arm_held_below_grasp_z[arm] is not None:
            tz = max(tz, float(TABLE_SURFACE_Z + self._arm_held_below_grasp_z[arm] + 0.004))
        tz = max(_MIN_LOW_GRASP_Z, tz)

        await self._retract_other_arm_if_blocking(arm, (tx, ty), cancel_ev)
        p_deg = float(self._arm_pitch_deg[arm])
        r_deg = float(self._arm_roll_deg[arm])
        if a.get("yaw_deg") is not None:
            y_deg = wrap180(float(a["yaw_deg"]))
            self._arm_yaw_deg[arm] = y_deg
            self._arm_yaw_explicit[arm] = True
        else:
            y_deg = float(self._arm_yaw_deg[arm])

        kin = self._kin_map[arm]
        other = "right" if arm == "left" else "left"
        other_pts = self._kin_map[other].centerline_points(self._arm_joints(other))
        cur_q = self._arm_joints(arm)
        best_cfg = None
        last_reason = "no_candidate"
        p_eff, r_eff, y_eff = p_deg, r_deg, y_deg
        # Unified bounded-cone preflight ordered strictly by smallest orientation deviation first:
        # - Near-upright: bounded cone up to 22deg + parallel-jaw 180deg yaw fallback (and yaw=0 only on broad receptacles/XYZ)
        # - Side-grasped (pitch > 15deg): nearby pitch search (0, -10, +10 deg) preserving side-grasp orientation!
        if abs(p_deg) <= 15.0 and abs(r_deg) <= 15.0:
            cone_tilts: Tuple[float, ...] = (0.0, 6.0, 10.0, 14.0, 18.0, 22.0)
            yaw_cands: list[float] = [y_deg]
            if not self._arm_yaw_explicit[arm]:
                yaw_flip = ((y_deg + 360.0) % 360.0) - 180.0
                if abs(yaw_flip - y_deg) > 1.0:
                    yaw_cands.append(yaw_flip)
                is_broad_dest = (sup_el is None) or bool(_label_tokens(sup_el.label) & _RECEPTACLE_TOKENS)
                if is_broad_dest and all(abs(yc) > 10.0 for yc in yaw_cands):
                    yaw_cands.append(0.0)
            orient_cands: list[Tuple[float, float, float]] = [(p_deg, r_deg, yc) for yc in yaw_cands]
        else:
            cone_tilts = (0.0,)
            orient_cands = [
                (float(np.clip(p_deg + dp, 20.0, 88.0)), r_deg, y_deg)
                for dp in (0.0, -10.0, 10.0)
            ]
        for pc, rc, yc in orient_cands:
            for hdz in (0.10, 0.06, 0.04, 0.02):
                p_hov = {"x": tx, "y": ty, "z": min(1.22, tz + hdz), "pitch_deg": pc, "roll_deg": rc, "yaw_deg": yc}
                p_pl = {"x": tx, "y": ty, "z": tz, "pitch_deg": pc, "roll_deg": rc, "yaw_deg": yc}
                for rdz in (0.10, 0.06, 0.03, 0.02):
                    p_ret = {"x": tx, "y": ty, "z": min(1.25, tz + rdz), "pitch_deg": pc, "roll_deg": rc, "yaw_deg": yc}
                    ok_c, _, wps_c, _, why_c = preflight_arm_chain_cone(
                        kin, cur_q, [(p_hov, False), (p_pl, True), (p_ret, False)], other_pts,
                        contact_idx=1, tilt_angles_deg=cone_tilts,
                    )
                    if ok_c:
                        best_cfg = (wps_c[0], wps_c[1], wps_c[2])
                        p_eff = float(wps_c[1]["pitch_deg"])
                        r_eff = float(wps_c[1]["roll_deg"])
                        y_eff = float(wps_c[1]["yaw_deg"])
                        break
                    last_reason = why_c
                if best_cfg is not None:
                    break
            if best_cfg is not None:
                break
        if best_cfg is None:
            extra_hint = ""
            bx_a, by_a = self._arm_base_xy(arm)
            rad_a = math.hypot(tx - bx_a, ty - by_a)
            if self._arm_yaw_explicit[arm]:
                extra_hint += f"; explicit yaw={y_deg:.0f}deg unreachable at ({tx:.2f},{ty:.2f}) — adjust yaw or target"
            if (arm == "right" and tx < -0.10) or (arm == "left" and tx > 0.10):
                extra_hint += f"; target x={tx:.2f} outside {arm} arm reach — place at center (0.0,-0.20,0.765) and pick with other arm or emit `handover`"
            elif rad_a > 0.56:
                extra_hint += f"; target dist={rad_a:.2f}m exceeds {arm} arm reach (~0.56m) — choose a nearer reachable point"
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                detail=f"place preflight failed on {arm} ({last_reason}){extra_hint}",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        p_hov, p_pl, p_ret = best_cfg
        steps_total = 0
        t_onset: Optional[float] = None

        # Phase 1: Move to hover preserving exact preflighted orientation (p_eff, r_eff, y_eff)
        path_h, tp_h, _, err_h = await self._plan_arm_hybrid_async(
            arm, (p_hov["x"], p_hov["y"], p_hov["z"]), pitch_deg=p_eff, roll_deg=r_eff, yaw_deg=y_eff,
            strict_contact=False, allow_radial_tilt=False,
        )
        if err_h is not None or path_h is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail", detail=f"place hover plan failed ({err_h})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        s_h, t_h, f_h = await self._play_joint_path(arm, path_h, grip_target=None, profile="normal", cancel_ev=cancel_ev)
        steps_total += s_h
        t_onset = t_onset or t_h
        if f_h is not None:
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "fault",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_h, detail=f"place hover stopped ({f_h})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        arr_h, _, _, arr_hs = self._check_arrival(arm, tp_h, strict=False)
        if not arr_h:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arrival_error", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"place hover arrival failed ({arr_hs})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Phase 2: Strict straight descent from live measured joints using exact preflighted (p_eff, r_eff, y_eff)
        path_d, tp_d, _, err_d = await self._plan_arm_hybrid_async(
            arm, (p_pl["x"], p_pl["y"], p_pl["z"]), pitch_deg=p_eff, roll_deg=r_eff, yaw_deg=y_eff,
            strict_contact=True, allow_radial_tilt=False,
        )
        if err_d is not None or path_d is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"place descent IK failed ({err_d})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        s_d, _, f_d = await self._play_joint_path(arm, path_d, grip_target=None, profile="slow", cancel_ev=cancel_ev)
        steps_total += s_d
        if f_d is not None:
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "fault",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_d, detail=f"place descent stopped ({f_d})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # LIVE Release Gate & contact arrival check strictly BEFORE opening!
        arr_d, _, _, arr_ds = self._check_arrival(arm, tp_d, strict=True)
        gv_rel = self._grasp_values(arm)
        fl_rel = self._ee_pose(arm)
        contact_seated = False
        if (not arr_d) and (gv_rel is not None) and (fl_rel is not None):
            xy_mm_pl = math.hypot(float(gv_rel["x"]) - float(p_pl["x"]), float(gv_rel["y"]) - float(p_pl["y"])) * 1000.0
            ang_deg_pl = orientation_error_deg(fl_rel[3:7], tp_d[3:7])
            z_resisted_pl = bool(self._last_path_z_resisted.get(arm, False))
            descended_pl = float(gv_rel["z"]) <= float(p_hov["z"]) - 0.015
            z_rel_pl = float(gv_rel["z"])
            z_near_pl = (float(p_pl["z"]) - 0.018) <= z_rel_pl <= (float(p_pl["z"]) + 0.055)
            sup_bound_ok = True
            if sup_el is not None:
                max_sup_z = float(sup_el.z_top) + max(0.055, float(self._arm_held_extent_z[arm]) + 0.025)
                sup_bound_ok = z_rel_pl <= max_sup_z
            if z_resisted_pl and descended_pl and z_near_pl and sup_bound_ok and xy_mm_pl <= 22.0 and ang_deg_pl <= 12.0:
                contact_seated = True
                arr_d = True
        if not arr_d:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arrival_error", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"place descent arrival failed before release ({arr_ds}); grasp kept",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        if gv_rel is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="release_guard", steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail="release denied before open: missing live ee_pose; grasp kept",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        if sup_el is not None:
            xy_err = math.hypot(float(gv_rel["x"]) - float(sup_el.center_xyz[0]), float(gv_rel["y"]) - float(sup_el.center_xyz[1]))
            z_above = float(gv_rel["z"]) - float(sup_el.z_top)
            if z_above > 0.10 or xy_err > 0.16:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="release_guard", steps_executed=steps_total,
                    phys_onset_t=t_onset, finished_t=self.clock.now(),
                    detail=f"release denied before open: z_above={z_above*100:.1f}cm xy_err={xy_err*100:.1f}cm from {sup_el.ref}; grasp kept",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
        else:
            z_err = float(gv_rel["z"]) - float(p_pl["z"])
            z_lim = 0.055 if contact_seated else 0.04
            if z_err > z_lim:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="release_guard", steps_executed=steps_total,
                    phys_onset_t=t_onset, finished_t=self.clock.now(),
                    detail=f"release denied before open: gripper {z_err*100:.1f}cm above target z; grasp kept",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )

        # Phase 3: Open gripper & update held state ONLY if opening completed or measured jaws opened
        s_op, _, f_op = await self._dwell_gripper(arm, 1.0, 8, cancel_ev)
        steps_total += s_op
        f_rel = self.ring.newest()
        jaws_opened = (f_op is None) or (self._measured_grip_norm(arm) > 0.35)
        if jaws_opened:
            self._apply_provisional_release(arm, sup_el, f_rel.seq if f_rel else 0)
        if f_op is not None and not self.is_episode_end():
            return ActionReceipt(
                ok=False, status="fault", fault_code=f_op, steps_executed=steps_total,
                phys_onset_t=t_onset, finished_t=self.clock.now(), detail=f"place open interrupted ({f_op})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Phase 4: Vertical retreat matching preflight free-space tolerance (strict_contact=False),
        # with orientation-preserving short vertical lift fallback from live joints (NO sideways radial tilt!).
        path_r, _, _, err_r = await self._plan_arm_hybrid_async(
            arm, (p_ret["x"], p_ret["y"], p_ret["z"]), pitch_deg=p_eff, roll_deg=r_eff, yaw_deg=y_eff,
            strict_contact=False, allow_radial_tilt=False,
        )
        if err_r is not None or path_r is None:
            gv_after = self._grasp_values(arm)
            if gv_after is not None:
                for dz_fb in (0.08, 0.05, 0.03):
                    p_fb, _, _, e_fb = await self._plan_arm_hybrid_async(
                        arm,
                        (float(gv_after["x"]), float(gv_after["y"]), min(1.25, float(gv_after["z"]) + dz_fb)),
                        pitch_deg=p_eff,
                        roll_deg=r_eff,
                        yaw_deg=y_eff,
                        strict_contact=False,
                        allow_radial_tilt=False,
                    )
                    if e_fb is None and p_fb is not None:
                        path_r, err_r = p_fb, None
                        break
        retreat_note = ""
        if err_r is None and path_r is not None:
            s_r, _, f_r = await self._play_joint_path(arm, path_r, grip_target=1.0, profile="normal", cancel_ev=cancel_ev)
            steps_total += s_r
            if f_r is not None and not self.is_episode_end():
                retreat_note = f"; released cleanly but retreat stopped ({f_r})"
        else:
            retreat_note = f"; released cleanly but retreat IK failed ({err_r})"
        self._push_frame()
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"{arm} placed at ({p_pl['x']:.3f},{p_pl['y']:.3f},{p_pl['z']:.3f}){retreat_note}",
            rebound_drift_m=admitted.rebound_drift_m,
            held_ref=None,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_handover(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        giver = self._active_arm
        receiver = "right" if giver == "left" else "left"
        if not self._arm_held[giver]:
            return ActionReceipt(
                ok=False, status="fault", fault_code="not_holding",
                detail=f"{giver} arm is not holding an object for handover",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        if self._arm_held[receiver]:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arm_busy",
                detail=f"receiver {receiver} arm is already holding {self._arm_held_ref[receiver]}",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        steps_total = 0
        t_onset: Optional[float] = None
        kin_g = self._kin_map[giver]
        kin_r = self._kin_map[receiver]

        def _traj_steps(traj: np.ndarray, step_rad: float) -> int:
            if traj is None or len(traj) < 2:
                return 1
            max_rad = float(np.sum(np.max(np.abs(np.diff(traj, axis=0)), axis=1)))
            if abs(step_rad - _FREE_ARM_STEP_RAD) < 1e-6:
                c_rad = _FREE_ARM_CRUISE_RAD
            elif abs(step_rad - _LOADED_ARM_STEP_RAD) < 1e-6:
                c_rad = _LOADED_ARM_CRUISE_RAD
            elif abs(step_rad - _SLOW_ARM_STEP_RAD) < 1e-6:
                c_rad = _SLOW_ARM_CRUISE_RAD
            else:
                c_rad = step_rad
            return trapezoidal_step_count(max_rad, step_rad, c_rad, ramp=_TRAP_RAMP_STEPS)

        def _preflight_chain_steps(
            arm_k: X5ArmKinematics,
            q0: np.ndarray,
            wps: Sequence[Tuple[dict[str, float], bool, float]],
            oth_pts: Optional[np.ndarray],
        ) -> Tuple[bool, int, np.ndarray, str]:
            q_c = np.asarray(q0, dtype=np.float64).copy()
            tot_st = 0
            for idx_w, (pv, is_st, s_rad) in enumerate(wps):
                tp_w = grasp_values_to_flange_pose(
                    float(pv["x"]), float(pv["y"]), float(pv["z"]),
                    pitch_deg=float(pv.get("pitch_deg", 0.0)),
                    roll_deg=float(pv.get("roll_deg", 0.0)),
                    yaw_deg=float(pv.get("yaw_deg", 0.0)),
                )
                pl_w = arm_k.plan_cartesian_or_swing(
                    start_q=q_c,
                    target_grasp_pos=np.array([float(pv["x"]), float(pv["y"]), float(pv["z"])], dtype=np.float64),
                    target_R_flange=quat_wxyz_to_matrix(tp_w[3:7]),
                    table_z=TABLE_SURFACE_Z,
                    max_step_rad=s_rad,
                    allow_radial_tilt=False,
                    allow_swing=not bool(is_st),
                    other_arm_links=oth_pts,
                    min_arm_gap_m=0.075,
                )
                if not pl_w.ok or pl_w.trajectory is None or len(pl_w.trajectory) < 1:
                    return False, 0, q_c, f"wp{idx_w}:{pl_w.reason}"
                tot_st += _traj_steps(np.vstack([q_c[None, :], pl_w.trajectory]), s_rad)
                q_c = np.asarray(pl_w.trajectory[-1], dtype=np.float64)
            return True, tot_st, q_c, "ok"

        # Step 0: If receiver is near table center, retract receiver to clear side standoff BEFORE staging search!
        gv_rec0 = self._grasp_values(receiver)
        if gv_rec0 is not None and abs(float(gv_rec0["x"])) < 0.22:
            x_r_side = -0.32 if receiver == "left" else 0.32
            p_r_ret, tp_r_ret, _, e_rret = await self._plan_arm_hybrid_async(
                receiver, (x_r_side, -0.14, 0.94), pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0,
                strict_contact=False, allow_radial_tilt=True,
            )
            used_ik_ret = (e_rret is None and p_r_ret is not None)
            if not used_ik_ret and receiver in self._home_joints:
                giv_pts_now = kin_g.centerline_points(self._arm_joints(giver))
                cand_r = resample_joint_polyline([self._arm_joints(receiver), self._home_joints[receiver]], _TRACKED_ARM_STEP_RAD)
                if all(
                    kin_r.check_table_clearance(qw, table_z=TABLE_SURFACE_Z)
                    and kin_r.arm_gap_to_points(qw, giv_pts_now) >= 0.075
                    for qw in cand_r[1:]
                ):
                    p_r_ret, e_rret = cand_r, None
            if e_rret is not None or p_r_ret is None:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="ik_plan_fail",
                    detail=f"handover receiver {receiver} clear-center retract failed ({e_rret})",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            s_rr, t_rr, f_rr = await self._play_joint_path(
                receiver, p_r_ret, grip_target=1.0, profile="normal", cancel_ev=cancel_ev
            )
            steps_total += s_rr
            t_onset = t_onset or t_rr
            if f_rr is not None or cancel_ev.is_set() or self.is_episode_end():
                return ActionReceipt(
                    ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_rr == "budget" else "fault"),
                    steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                    fault_code=f_rr or "preempted", detail=f"handover receiver retract stopped ({f_rr})",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            if used_ik_ret:
                arr_rr, _, _, arr_rrs = self._check_arrival(receiver, tp_r_ret, strict=False)
                if not arr_rr:
                    return ActionReceipt(
                        ok=False, status="fault", fault_code="arrival_error",
                        steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                        detail=f"handover receiver retract arrival failed ({arr_rrs})",
                        held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                    )

        # Step 1: Compute giver clear side standoff pose (much faster than full home!)
        x_g_side = -0.32 if giver == "left" else 0.32
        q_g_live = self._arm_joints(giver)
        q_r_live = self._arm_joints(receiver)
        rec_pts_live = kin_r.centerline_points(q_r_live)
        g_park_pose = (x_g_side, -0.14, 0.94)
        fp_g_park = grasp_values_to_flange_pose(*g_park_pose, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
        ik_gp = kin_g.solve_ik_with_radial_tilt(
            np.array(g_park_pose, dtype=np.float64), quat_wxyz_to_matrix(fp_g_park[3:7]), q_g_live, table_z=TABLE_SURFACE_Z
        )
        if ik_gp.ok and ik_gp.clearance_ok:
            q_giv_park = ik_gp.q.copy()
            f_gp, R_gp, _, _, _ = kin_g.fk(q_giv_park)
            gv_gp = flange_pose_to_grasp_values(np.concatenate([f_gp, matrix_to_quat_wxyz(R_gp)]))
            g_park_vals: Optional[dict[str, float]] = gv_gp
        else:
            q_giv_park = self._home_joints.get(giver, q_g_live).copy()
            g_park_vals = None
        giv_park_pts = kin_g.centerline_points(q_giv_park)

        # Step 2: Search all 12 table-center staging spots sorted by obstacle clearance, checking BOTH arms + step budget!
        snap_now = self.scene_mgr.current()
        obstacles = [
            (el.center_xyz[0], el.center_xyz[1])
            for el in snap_now.elements.values()
            if el.visible and not el.attached
        ]
        spot_cands = []
        for cx in (-0.04, 0.0, 0.04):
            for cy in (-0.20, -0.16, -0.12, -0.08):
                if not (-0.70 <= cx <= 0.70 and -0.50 <= cy <= 0.40):
                    continue
                d_min = min((math.hypot(cx - ox, cy - oy) for ox, oy in obstacles), default=1.0)
                spot_cands.append((d_min, -abs(cx), cx, cy))
        spot_cands.sort(reverse=True)

        held_ref = self._arm_held_ref[giver]
        held_oid = self._arm_held_obj_id[giver]
        held_el = snap_now.by_obj_id(held_oid) if held_oid is not None else None
        held_ext_z = float(self._arm_held_extent_z[giver])
        below_g = self._arm_held_below_grasp_z[giver]
        if below_g is not None:
            z_place = float(TABLE_SURFACE_Z + max(0.024, below_g + 0.006))
        else:
            z_place = float(TABLE_SURFACE_Z + max(0.024, min(0.065, 0.5 * held_ext_z + 0.006)))
        hover_dz_cands: Tuple[float, ...] = (0.08, 0.05) if z_place >= 0.86 else (0.08,)
        _ho_tilts: Tuple[float, ...] = (6.0, 12.0, 18.0)

        p_g0 = float(self._arm_pitch_deg[giver])
        r_g0 = float(self._arm_roll_deg[giver])
        y_g0 = wrap180(float(self._arm_yaw_deg[giver]))
        g_yaw_cands = list(dict.fromkeys([y_g0, 0.0, wrap180(y_g0 + 180.0)]))

        chosen_plan = None
        budget_blocked_steps: Optional[int] = None
        last_ho_reason = "no_candidate"
        rem_budget = 100

        for _, _, cx, cy in spot_cands:
            # Build giver orientation candidates (exact + bounded loaded radial tilt if near-upright)
            g_orient_cands: list[Tuple[float, float, float]] = [(p_g0, r_g0, yg) for yg in g_yaw_cands]
            if abs(p_g0) <= 15.0 and abs(r_g0) <= 15.0:
                fp_gb = grasp_values_to_flange_pose(cx, cy, z_place, pitch_deg=p_g0, roll_deg=r_g0, yaw_deg=0.0)
                R_gb = quat_wxyz_to_matrix(fp_gb[3:7])
                for t_ang in _ho_tilts:
                    ikt = kin_g.solve_ik_with_radial_tilt(
                        np.array([cx, cy, z_place], dtype=np.float64), R_gb, q_g_live,
                        table_z=TABLE_SURFACE_Z, tilt_angles_deg=(t_ang,),
                    )
                    if ikt.ok and ikt.auto_tilt_deg > 0.0:
                        ft, Rt, _, _, _ = kin_g.fk(ikt.q)
                        gvt = flange_pose_to_grasp_values(np.concatenate([ft, matrix_to_quat_wxyz(Rt)]))
                        g_orient_cands.append((float(gvt["pitch_deg"]), float(gvt["roll_deg"]), float(gvt["yaw_deg"])))

            # Build receiver orientation candidates identically to Step 4 reacquisition
            r_orient_cands: list[Tuple[float, float, float]] = [(0.0, 0.0, 0.0), (0.0, 0.0, 90.0)]
            fp_rb0 = grasp_values_to_flange_pose(cx, cy, z_place, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
            R_rb0 = quat_wxyz_to_matrix(fp_rb0[3:7])
            for t_ang in _ho_tilts:
                ikrt0 = kin_r.solve_ik_with_radial_tilt(
                    np.array([cx, cy, z_place], dtype=np.float64), R_rb0, q_r_live,
                    table_z=TABLE_SURFACE_Z, tilt_angles_deg=(t_ang,),
                )
                if ikrt0.ok and ikrt0.auto_tilt_deg > 0.0:
                    frt0, Rrt0, _, _, _ = kin_r.fk(ikrt0.q)
                    gvrt0 = flange_pose_to_grasp_values(np.concatenate([frt0, matrix_to_quat_wxyz(Rrt0)]))
                    r_orient_cands.append((float(gvrt0["pitch_deg"]), float(gvrt0["roll_deg"]), float(gvrt0["yaw_deg"])))

            for hdz in hover_dz_cands:
                z_hov_try = min(1.06, z_place + hdz)
                g_best = None
                for pg, rg, yg in g_orient_cands:
                    wps_g = [
                        ({"x": cx, "y": cy, "z": z_hov_try, "pitch_deg": pg, "roll_deg": rg, "yaw_deg": yg}, False, _LOADED_ARM_STEP_RAD),
                        ({"x": cx, "y": cy, "z": z_place, "pitch_deg": pg, "roll_deg": rg, "yaw_deg": yg}, True, _SLOW_ARM_STEP_RAD),
                        ({"x": cx, "y": cy, "z": z_hov_try, "pitch_deg": pg, "roll_deg": rg, "yaw_deg": yg}, True, _FREE_ARM_STEP_RAD),
                    ]
                    ok_g, st_g, q_g_up, why_g = _preflight_chain_steps(kin_g, q_g_live, wps_g, rec_pts_live)
                    if not ok_g:
                        last_ho_reason = f"giver:{why_g}"
                        continue
                    # Also verify giver park move & step count against live receiver
                    st_park = 0
                    park_ok = False
                    if g_park_vals is not None:
                        ok_p, st_p, _, why_p = _preflight_chain_steps(kin_g, q_g_up, [(g_park_vals, False, _FREE_ARM_STEP_RAD)], rec_pts_live)
                        if ok_p:
                            park_ok, st_park = True, st_p
                        else:
                            last_ho_reason = f"giver_park:{why_p}"
                    if not park_ok:
                        cand_gp = resample_joint_polyline([q_g_up, q_giv_park], _TRACKED_ARM_STEP_RAD)
                        if all(
                            kin_g.check_table_clearance(qw, table_z=TABLE_SURFACE_Z)
                            and kin_g.arm_gap_to_points(qw, rec_pts_live) >= 0.075
                            for qw in cand_gp[1:]
                        ):
                            park_ok, st_park = True, _traj_steps(cand_gp, _FREE_ARM_STEP_RAD)
                    if park_ok:
                        g_best = (pg, rg, yg, st_g + st_park)
                        break
                if g_best is None:
                    continue

                # Verify receiver chain against giver's parked geometry
                r_best = None
                for pr, rr, yr in r_orient_cands:
                    wps_r = [
                        ({"x": cx, "y": cy, "z": z_hov_try, "pitch_deg": pr, "roll_deg": rr, "yaw_deg": yr}, False, _FREE_ARM_STEP_RAD),
                        ({"x": cx, "y": cy, "z": z_place, "pitch_deg": pr, "roll_deg": rr, "yaw_deg": yr}, True, _SLOW_ARM_STEP_RAD),
                        ({"x": cx, "y": cy, "z": min(0.98, z_place + 0.09), "pitch_deg": pr, "roll_deg": rr, "yaw_deg": yr}, True, _LOADED_ARM_STEP_RAD),
                    ]
                    ok_r, st_r, _, why_r = _preflight_chain_steps(kin_r, q_r_live, wps_r, giv_park_pts)
                    if ok_r:
                        r_best = (pr, rr, yr, st_r)
                        break
                    last_ho_reason = f"receiver:{why_r}"
                if r_best is None:
                    continue

                est_total = g_best[3] + 6 + r_best[3] + 8 + 12
                if est_total <= rem_budget:
                    chosen_plan = (cx, cy, z_hov_try, g_best[0], g_best[1], g_best[2], est_total)
                    break
                if budget_blocked_steps is None or est_total < budget_blocked_steps:
                    budget_blocked_steps = est_total
            if chosen_plan is not None:
                break

        if chosen_plan is None:
            if budget_blocked_steps is not None:
                return ActionReceipt(
                    ok=False, status="budget", fault_code="budget",
                    steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                    detail=f"handover needs ~{budget_blocked_steps} steps > remaining {rem_budget}; aborted before release",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"handover 12-spot preflight failed ({last_ho_reason})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        sx, sy, z_hover, pg_eff, rg_eff, yg_eff, _ = chosen_plan

        # Step 3: Execute giver hover -> strict descent -> checked release -> lift -> side park
        p_g_hov, tp_gh, _, e_gh = await self._plan_arm_hybrid_async(
            giver, (sx, sy, z_hover), pitch_deg=pg_eff, roll_deg=rg_eff, yaw_deg=yg_eff,
            strict_contact=False, allow_radial_tilt=False,
        )
        if e_gh or p_g_hov is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"handover giver hover plan failed ({e_gh})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        s_gh, t_gh, f_gh = await self._play_joint_path(giver, p_g_hov, grip_target=None, profile="normal", cancel_ev=cancel_ev)
        steps_total += s_gh
        t_onset = t_onset or t_gh
        if f_gh is not None or cancel_ev.is_set() or self.is_episode_end():
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_gh == "budget" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_gh or "preempted", detail=f"handover giver hover stopped ({f_gh})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        arr_gh, _, _, arr_ghs = self._check_arrival(giver, tp_gh, strict=False)
        if not arr_gh:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arrival_error",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"handover giver hover arrival failed ({arr_ghs})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Replan strict descent from live measured joints
        p_g_pl, tp_gp, _, e_gp = await self._plan_arm_hybrid_async(
            giver, (sx, sy, z_place), pitch_deg=pg_eff, roll_deg=rg_eff, yaw_deg=yg_eff,
            strict_contact=True, allow_radial_tilt=False,
        )
        if e_gp or p_g_pl is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"handover giver descent plan failed ({e_gp})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        s_gp, t_gp, f_gp = await self._play_joint_path(giver, p_g_pl, grip_target=None, profile="slow", cancel_ev=cancel_ev)
        steps_total += s_gp
        t_onset = t_onset or t_gp
        if f_gp is not None or cancel_ev.is_set() or self.is_episode_end():
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_gp == "budget" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_gp or "preempted", detail=f"handover giver descent stopped ({f_gp})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        arr_gp, _, _, arr_gps = self._check_arrival(giver, tp_gp, strict=True)
        if not arr_gp:
            return ActionReceipt(
                ok=False, status="fault", fault_code="arrival_error",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"handover giver descent arrival failed ({arr_gps}); grasp kept",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        # Release gently & IMMEDIATELY clear giver held state so no later fault can leave stale held_ref!
        s_op, _, f_op = await self._dwell_gripper(giver, 1.0, 6, cancel_ev)
        steps_total += s_op
        self._clear_arm_held(giver)
        self._arm_pitch_deg[giver] = 0.0
        self._arm_roll_deg[giver] = 0.0
        f_mid = self.ring.newest()
        self._sync_attached_scene(f_mid.seq if f_mid else 0)
        if f_op is not None:
            self._push_frame()
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_op == "budget" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_op or "budget", detail=f"handover giver release incomplete ({f_op}, {s_op}/6st)",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )

        # Lift giver & park giver at clear side standoff; verify arrival & recompute actual giver geometry!
        p_g_up, tp_gu, _, e_gu = await self._plan_arm_hybrid_async(
            giver, (sx, sy, z_hover), pitch_deg=pg_eff, roll_deg=rg_eff, yaw_deg=yg_eff,
            strict_contact=True, allow_radial_tilt=False,
        )
        if e_gu or p_g_up is None:
            p_g_up, tp_gu, _, e_gu = await self._plan_arm_hybrid_async(giver, (sx, sy, z_hover), yaw_deg=0.0)
        if e_gu or p_g_up is None:
            self._push_frame()
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"handover giver lift failed ({e_gu}); object left on table at ({sx:.2f},{sy:.2f})",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        s_u, _, f_u = await self._play_joint_path(giver, p_g_up, grip_target=1.0, profile="normal", cancel_ev=cancel_ev)
        steps_total += s_u
        if f_u is not None or cancel_ev.is_set() or self.is_episode_end():
            self._push_frame()
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_u == "budget" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_u or "preempted", detail=f"handover giver lift stopped ({f_u}); object on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )

        p_gp_path = None
        tp_gp_park = None
        if g_park_vals is not None:
            p_try, tp_try, _, e_try = await self._plan_arm_hybrid_async(
                giver, (g_park_vals["x"], g_park_vals["y"], g_park_vals["z"]),
                pitch_deg=g_park_vals["pitch_deg"], roll_deg=g_park_vals["roll_deg"], yaw_deg=g_park_vals["yaw_deg"],
                strict_contact=False, allow_radial_tilt=False,
            )
            if e_try is None and p_try is not None:
                p_gp_path, tp_gp_park = p_try, tp_try
        if p_gp_path is None:
            rec_pts_now = kin_r.centerline_points(self._arm_joints(receiver))
            cand_gp = resample_joint_polyline([self._arm_joints(giver), q_giv_park], _TRACKED_ARM_STEP_RAD)
            if all(
                kin_g.check_table_clearance(qw, table_z=TABLE_SURFACE_Z)
                and kin_g.arm_gap_to_points(qw, rec_pts_now) >= 0.075
                for qw in cand_gp[1:]
            ):
                p_gp_path = cand_gp
        if p_gp_path is None:
            self._push_frame()
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                detail=f"handover giver park path failed; object left on table at ({sx:.2f},{sy:.2f})",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        s_h, _, f_h = await self._play_joint_path(giver, p_gp_path, grip_target=1.0, profile="normal", cancel_ev=cancel_ev)
        steps_total += s_h
        if f_h is not None or cancel_ev.is_set() or self.is_episode_end():
            self._push_frame()
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_h == "budget" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_h or "preempted", detail=f"handover giver park stopped ({f_h}); object on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        if tp_gp_park is not None:
            arr_pk, _, _, arr_pks = self._check_arrival(giver, tp_gp_park, strict=False)
            if not arr_pk:
                self._push_frame()
                return ActionReceipt(
                    ok=False, status="fault", fault_code="arrival_error",
                    steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                    detail=f"handover giver park arrival failed ({arr_pks}); object on table",
                    held_ref=None, end_proprio=self._last_proprio, task_success=False,
                )
        self._arm_yaw_deg[giver] = 0.0

        # Step 4: Reacquire object visually & preflight ACTUAL reacquired receiver chain against live giver joints!
        rx, ry, rz = sx, sy, z_place
        rec_yaw_deg = 0.0
        reacq_el = held_el
        if held_el is not None and self.sam3_url:
            self._push_frame()
            snap_ref, n_ref = self._scan_head_sam3([held_el.label])
            if n_ref == 0:
                snap_ref, n_ref = self._scan_head_sam3([held_el.label], score_thresh=0.18, top_min=0.18, inst_min=0.18)
            best_cand = None
            best_d = 0.14
            for cand in snap_ref.elements.values():
                d = math.hypot(cand.center_xyz[0] - sx, cand.center_xyz[1] - sy)
                if d < best_d:
                    best_d = d
                    best_cand = cand
            if best_cand is not None:
                reacq_el = best_cand
                aff_xyz, radial_yaw = resolve_affordance_pose(best_cand, "grasp")
                rx, ry = float(aff_xyz[0]), float(aff_xyz[1])
                min_rz = _MIN_LOW_GRASP_Z if float(best_cand.z_top) <= TABLE_SURFACE_Z + 0.035 else (TABLE_SURFACE_Z + 0.012)
                rz = float(max(min_rz, min(z_place + 0.035, aff_xyz[2])))
                if radial_yaw is not None:
                    rec_yaw_deg = panda_radial_yaw_to_x5_yaw(radial_yaw)
                else:
                    rec_yaw_deg = float(self._obj_yaw_deg.get(best_cand.obj_id, 0.0))

        giv_pts_actual = kin_g.centerline_points(self._arm_joints(giver))
        q_r_now = self._arm_joints(receiver)
        rz_hov = min(0.98, max(rz + 0.07, z_hover))
        rz_lift = min(0.98, rz + 0.09)
        rec_yaw_cands = list(dict.fromkeys([wrap180(rec_yaw_deg), wrap180(rec_yaw_deg + 180.0), 0.0]))
        rec_orients: list[Tuple[float, float, float]] = [(0.0, 0.0, yr) for yr in rec_yaw_cands]
        fp_rb = grasp_values_to_flange_pose(rx, ry, rz, pitch_deg=0.0, roll_deg=0.0, yaw_deg=rec_yaw_cands[0])
        R_rb = quat_wxyz_to_matrix(fp_rb[3:7])
        for t_ang in (6.0, 12.0, 18.0):
            ik_rt = kin_r.solve_ik_with_radial_tilt(
                np.array([rx, ry, rz], dtype=np.float64), R_rb, q_r_now,
                table_z=TABLE_SURFACE_Z, tilt_angles_deg=(t_ang,),
            )
            if ik_rt.ok and ik_rt.auto_tilt_deg > 0.0:
                frt, Rrt, _, _, _ = kin_r.fk(ik_rt.q)
                gvrt = flange_pose_to_grasp_values(np.concatenate([frt, matrix_to_quat_wxyz(Rrt)]))
                rec_orients.append((float(gvrt["pitch_deg"]), float(gvrt["roll_deg"]), float(gvrt["yaw_deg"])))

        chosen_rec = None
        last_rec_why = "no_candidate"
        for pr, rr, yr in rec_orients:
            wps_r_act = [
                ({"x": rx, "y": ry, "z": rz_hov, "pitch_deg": pr, "roll_deg": rr, "yaw_deg": yr}, False, _TRACKED_ARM_STEP_RAD),
                ({"x": rx, "y": ry, "z": rz, "pitch_deg": pr, "roll_deg": rr, "yaw_deg": yr}, True, 0.045),
                ({"x": rx, "y": ry, "z": rz_lift, "pitch_deg": pr, "roll_deg": rr, "yaw_deg": yr}, True, 0.045),
            ]
            ok_ra, _, _, why_ra = _preflight_chain_steps(kin_r, q_r_now, wps_r_act, giv_pts_actual)
            if ok_ra:
                chosen_rec = (pr, rr, yr)
                break
            last_rec_why = why_ra

        self._active_arm = receiver
        if chosen_rec is None:
            self._push_frame()
            return ActionReceipt(
                ok=False, status="fault", steps_executed=steps_total, phys_onset_t=t_onset,
                finished_t=self.clock.now(), fault_code="ik_plan_fail",
                detail=f"handover receiver {receiver} reacquired preflight failed ({last_rec_why}) at ({rx:.2f},{ry:.2f}); object is on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        pr_eff, rr_eff, yr_eff = chosen_rec
        self._arm_pitch_deg[receiver] = pr_eff
        self._arm_roll_deg[receiver] = rr_eff
        self._arm_yaw_deg[receiver] = yr_eff

        # Receiver hover -> strict descent (replanned from live joints) -> close -> 3-state verify -> lift
        p_r_hov, tp_rh, _, e_rh = await self._plan_arm_hybrid_async(
            receiver, (rx, ry, rz_hov), pitch_deg=pr_eff, roll_deg=rr_eff, yaw_deg=yr_eff,
            strict_contact=False, allow_radial_tilt=False,
        )
        if e_rh or p_r_hov is None:
            self._push_frame()
            return ActionReceipt(
                ok=False, status="fault", steps_executed=steps_total, phys_onset_t=t_onset,
                finished_t=self.clock.now(), fault_code="ik_plan_fail",
                detail=f"handover receiver hover plan failed ({e_rh}); object is on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        s_rh, _, f_rh = await self._play_joint_path(receiver, p_r_hov, grip_target=1.0, profile="normal", cancel_ev=cancel_ev)
        steps_total += s_rh
        if f_rh is not None or cancel_ev.is_set() or self.is_episode_end():
            self._push_frame()
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_rh == "budget" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_rh or "preempted", detail=f"handover receiver hover stopped ({f_rh}); object on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        arr_rh, _, _, arr_rhs = self._check_arrival(receiver, tp_rh, strict=False)
        if not arr_rh:
            self._push_frame()
            return ActionReceipt(
                ok=False, status="fault", steps_executed=steps_total, phys_onset_t=t_onset,
                finished_t=self.clock.now(), fault_code="arrival_error",
                detail=f"handover receiver hover arrival failed ({arr_rhs}); object on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )

        p_r_gr, tp_rg, _, e_rg = await self._plan_arm_hybrid_async(
            receiver, (rx, ry, rz), pitch_deg=pr_eff, roll_deg=rr_eff, yaw_deg=yr_eff,
            strict_contact=True, allow_radial_tilt=False,
        )
        if e_rg or p_r_gr is None:
            self._push_frame()
            return ActionReceipt(
                ok=False, status="fault", steps_executed=steps_total, phys_onset_t=t_onset,
                finished_t=self.clock.now(), fault_code="ik_plan_fail",
                detail=f"handover receiver descent plan failed ({e_rg}); object is on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        s_rg, _, f_rg = await self._play_joint_path(receiver, p_r_gr, grip_target=1.0, profile="slow", cancel_ev=cancel_ev)
        steps_total += s_rg
        if f_rg is not None or cancel_ev.is_set() or self.is_episode_end():
            self._push_frame()
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_rg == "budget" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_rg or "preempted", detail=f"handover receiver descent stopped ({f_rg}); object on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        arr_rg, _, _, arr_rgs = self._check_arrival(receiver, tp_rg, strict=True)
        if not arr_rg:
            self._push_frame()
            return ActionReceipt(
                ok=False, status="fault", steps_executed=steps_total, phys_onset_t=t_onset,
                finished_t=self.clock.now(), fault_code="arrival_error",
                detail=f"handover receiver contact arrival failed ({arr_rgs}); object on table",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )

        s_cl, _, f_cl = await self._dwell_gripper(receiver, 0.0, 8, cancel_ev)
        steps_total += s_cl
        if f_cl is not None:
            self._push_frame()
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("budget" if f_cl == "budget" else "fault"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_cl or "budget", detail=f"handover receiver close incomplete ({f_cl}, {s_cl}/8st)",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )

        rec_oid = reacq_el.obj_id if reacq_el is not None else held_oid
        rec_ref = reacq_el.ref if reacq_el is not None else held_ref
        allow_unc_rec = (rz <= 0.785) or (reacq_el is not None and _is_rim_grasp_label(reacq_el.label)) or (held_ext_z <= 0.025)
        ok_rg, v_st, rg_detail, rg_fault = await self._verify_grasp_three_state(
            receiver,
            obj_id=rec_oid,
            ref=rec_ref,
            allow_uncertain_verify=allow_unc_rec,
            intent_str=f"handover grasp {reacq_el.label if reacq_el is not None else (rec_ref or 'item')}",
            cancel_ev=cancel_ev,
        )
        steps_total += v_st
        if not ok_rg:
            self._push_frame()
            return ActionReceipt(
                ok=False, status="fault", steps_executed=steps_total, phys_onset_t=t_onset,
                finished_t=self.clock.now(), fault_code=rg_fault or "empty_grasp",
                detail=f"handover receiver {receiver} grasp failed: {rg_detail}; object on table near ({rx:.2f},{ry:.2f})",
                held_ref=None, end_proprio=self._last_proprio, task_success=False,
            )
        self._arm_held_extent_z[receiver] = max(self._arm_held_extent_z[receiver], held_ext_z)

        p_r_lift, _, _, e_rl = await self._plan_arm_hybrid_async(
            receiver, (rx, ry, rz_lift), pitch_deg=pr_eff, roll_deg=rr_eff, yaw_deg=yr_eff,
            strict_contact=True, allow_radial_tilt=False,
        )
        if not e_rl and p_r_lift is not None:
            s_l, _, f_l = await self._play_joint_path(receiver, p_r_lift, grip_target=None, profile="slow", cancel_ev=cancel_ev)
            steps_total += s_l
            if f_l is not None and not self.is_episode_end():
                self._push_frame()
                return ActionReceipt(
                    ok=False, status="budget" if f_l == "budget" else "fault",
                    steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                    fault_code=f_l, detail=f"handover receiver lift stopped ({f_l})",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
        self._push_frame()
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"handover {giver}->{receiver} completed ({rg_detail}, {steps_total}st)",
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

