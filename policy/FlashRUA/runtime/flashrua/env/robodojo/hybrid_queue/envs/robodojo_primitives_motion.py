"""Extracted RoboDojo ARX-X5 manipulation primitive handlers (motion, gripper, servo/look, homing, wait)."""

from __future__ import annotations

import asyncio
import math
from typing import Any, Optional, Tuple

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


class RoboDojoMotionPrimitivesMixin:
    async def _exec_motion(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        affordance = a.get("affordance")
        profile = str(a.get("profile", "normal"))

        # Determine active arm with strict pregrasp->grasp->close->transport locking
        allow_switch = (v == "reach" and affordance == "pregrasp") or (v == "move" and not self._arm_held[self._active_arm])
        if v == "reach" and affordance == "pregrasp" and not self._arm_held[self._active_arm]:
            self._locked_arm = None  # starting a fresh grasp sequence

        if v == "yaw":
            arm = self._active_arm
            gv = self._grasp_values(arm)
            if gv is None:
                return ActionReceipt(ok=False, status="fault", fault_code="no_proprio", detail="missing ee_pose")
            target_xyz = (gv["x"], gv["y"], max(TABLE_SURFACE_Z + 0.014, gv["z"]))
            yaw_deg = float(a["deg"])
            self._arm_yaw_deg[arm] = yaw_deg
        else:
            assert admitted.target_xyz is not None
            tx, ty, tz = admitted.target_xyz
            # Adaptive gentle support release height using held object extent & support type
            if v == "reach" and affordance == "support" and self._arm_held[self._active_arm]:
                sup_el = self.scene_mgr.current().by_obj_id(a["obj_id"]) if a.get("obj_id") is not None else None
                if sup_el is not None:
                    toks = _label_tokens(sup_el.label)
                    is_rec = bool(toks & _RECEPTACLE_TOKENS)
                    is_hol = _is_rim_grasp_label(sup_el.label)
                    if is_rec and not is_hol:
                        tz = float(sup_el.z_top) + 0.040
                    elif is_hol:
                        tz = float(sup_el.z_top) + 0.032
                    else:
                        held_hz = 0.5 * max(0.015, float(self._held_extent_z))
                        tz = float(sup_el.z_top) + max(0.016, min(0.036, held_hz + 0.008))
            # Safe fingertip table-floor clamp: allow 0.7745m (exact check_table_clearance floor) for low flat targets
            # (z_top <= table + 3.5cm), keeping conservative 0.779m (+14mm) for normal/tall objects.
            if v in ("delta", "move"):
                min_z = _MIN_LOW_GRASP_Z
            elif v == "reach" and affordance == "grasp":
                tgt_el = self.scene_mgr.current().by_obj_id(int(a["obj_id"])) if a.get("obj_id") is not None else None
                is_low_flat = tgt_el is not None and float(tgt_el.z_top) <= TABLE_SURFACE_Z + 0.035
                min_z = _MIN_LOW_GRASP_Z if is_low_flat else (TABLE_SURFACE_Z + 0.014)
            else:
                min_z = TABLE_SURFACE_Z + 0.014
            target_xyz = (float(tx), float(ty), max(min_z, float(tz)))
            arm = self._select_arm_for_target((target_xyz[0], target_xyz[1]), allow_switch=allow_switch)
            # Always retract the OTHER free arm if it is parked near our destination (prevents bimanual collisions
            # on shared stacking targets even when arm == self._active_arm!).
            await self._retract_other_arm_if_blocking(arm, (target_xyz[0], target_xyz[1]), cancel_ev)
            if cancel_ev.is_set() or self.is_episode_end():
                return ActionReceipt(
                    ok=self.is_episode_end(),
                    status="episode_end" if self.is_episode_end() else "preempted",
                    steps_executed=0,
                    finished_t=self.clock.now(),
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=False,
                )
            if arm != self._active_arm:
                self._active_arm = arm
                self._push_frame()

            # Orientation policy (preserving pitch/roll/yaw during transport/placement)
            if v == "reach" and affordance in ("pregrasp", "grasp"):
                if v == "reach" and affordance == "pregrasp" and not self._arm_held[arm]:
                    self._arm_pitch_deg[arm] = 0.0
                    self._arm_roll_deg[arm] = 0.0
                if admitted.target_yaw_deg is not None:
                    yaw_deg = panda_radial_yaw_to_x5_yaw(admitted.target_yaw_deg)
                else:
                    oid = a.get("obj_id")
                    yaw_deg = float(self._obj_yaw_deg.get(oid, 0.0)) if oid is not None else self._arm_yaw_deg[arm]
                self._arm_yaw_deg[arm] = yaw_deg
            elif v == "move" and a.get("yaw_deg") is not None:
                yaw_deg = wrap180(float(a["yaw_deg"]))
                self._arm_yaw_deg[arm] = yaw_deg
                self._arm_yaw_explicit[arm] = True
            else:
                # Keep active arm's current yaw during lift, delta, move, preplace, support
                yaw_deg = self._arm_yaw_deg[arm]

        pitch_deg = float(self._arm_pitch_deg[arm])
        roll_deg = float(self._arm_roll_deg[arm])
        use_radial_tilt = abs(pitch_deg) < 1e-3 and abs(roll_deg) < 1e-3

        # Use strict Cartesian contact mode on vertical contact descent/support when already aligned overhead
        gv_pre = self._grasp_values(arm)
        horiz_dist = (
            math.hypot(float(gv_pre["x"]) - target_xyz[0], float(gv_pre["y"]) - target_xyz[1])
            if gv_pre is not None
            else 999.0
        )
        is_contact_move = (
            (v == "reach" and affordance in ("grasp", "support") and horiz_dist <= 0.06)
            or (v == "lift" and abs(pitch_deg) < 30.0 and abs(roll_deg) < 20.0)
        )

        # Lock arm upon starting pregrasp so stereo rebind can never flip arms before grasp/close
        if v == "reach" and affordance == "pregrasp":
            self._locked_arm = arm

        # Ensure gripper is open during pregrasp/grasp when free, or obey explicit `move ... open|close`
        grip_during_move: Optional[float] = None
        if v == "move" and a.get("gripper") in ("open", "close"):
            grip_during_move = 1.0 if a["gripper"] == "open" else 0.0
        elif v == "reach" and affordance in ("pregrasp", "grasp") and not self._arm_held[arm]:
            if self._latched_grip[arm] < 0.9:
                grip_during_move = 1.0

        # Hybrid IK planning (strict Cartesian for contact moves; LM-IK + validated CuRobo for free space)
        path, tp_ach, pnote, err = await self._plan_arm_hybrid_async(
            arm,
            target_xyz,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            yaw_deg=yaw_deg,
            strict_contact=is_contact_move,
            allow_radial_tilt=(False if is_contact_move else use_radial_tilt),
        )
        # Parallel-jaw 180-deg symmetry fallback for symmetric top-down pregrasp/grasp before Z-backoff
        if (
            (err is not None or path is None)
            and v == "reach"
            and affordance in ("pregrasp", "grasp")
            and not self._arm_held[arm]
            and abs(pitch_deg) < 1e-3
            and abs(roll_deg) < 1e-3
        ):
            alt_yaw = wrap180(yaw_deg + 180.0)
            p_sym, tp_sym, note_sym, err_sym = await self._plan_arm_hybrid_async(
                arm,
                target_xyz,
                pitch_deg=0.0,
                roll_deg=0.0,
                yaw_deg=alt_yaw,
                strict_contact=is_contact_move,
                allow_radial_tilt=(False if is_contact_move else use_radial_tilt),
            )
            if err_sym is None and p_sym is not None:
                yaw_deg = alt_yaw
                self._arm_yaw_deg[arm] = alt_yaw
                path, tp_ach, pnote, err = p_sym, tp_sym, f"{note_sym},jaw180", None
        if (err is not None or path is None) and (
            (v == "reach" and affordance in ("pregrasp", "preplace")) or v == "lift"
        ) and target_xyz[2] > 0.90:
            min_safe_z = 0.88
            if v == "reach" and a.get("obj_id") is not None:
                ref_el = self.scene_mgr.current().by_obj_id(int(a["obj_id"]))
                if ref_el is not None:
                    min_safe_z = max(min_safe_z, float(ref_el.z_top) + 0.06)
            elif v == "lift":
                gv_now = self._grasp_values(arm)
                if gv_now is not None:
                    min_safe_z = max(0.84, float(gv_now["z"]) + 0.04)
            for dz_back in (0.02, 0.04, 0.06, 0.08):
                z_try = target_xyz[2] - dz_back
                if z_try < min_safe_z:
                    break
                cand_xyz = (target_xyz[0], target_xyz[1], z_try)
                p_try, tp_try, note_try, err_try = await self._plan_arm_hybrid_async(
                    arm, cand_xyz, pitch_deg=pitch_deg, roll_deg=roll_deg, yaw_deg=yaw_deg, allow_radial_tilt=use_radial_tilt
                )
                if err_try is None and p_try is not None:
                    target_xyz = cand_xyz
                    path, tp_ach, pnote, err = p_try, tp_try, f"{note_try},z_back=-{int(dz_back*100)}cm", None
                    break

        if (err is not None or path is None) and allow_switch and not self._arm_held[arm]:
            alt = "right" if arm == "left" else "left"
            if not self._arm_held[alt]:
                await self._retract_other_arm_if_blocking(alt, (target_xyz[0], target_xyz[1]), cancel_ev)
                path_alt, tp_alt, note_alt, err_alt = await self._plan_arm_hybrid_async(
                    alt, target_xyz, pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg, allow_radial_tilt=True
                )
                if err_alt is None and path_alt is not None:
                    arm = alt
                    self._active_arm = arm
                    self._arm_pitch_deg[arm] = 0.0
                    self._arm_roll_deg[arm] = 0.0
                    if v == "reach" and affordance == "pregrasp":
                        self._locked_arm = arm
                    path, tp_ach, pnote, err = path_alt, tp_alt, note_alt, None

        if err is not None or path is None:
            extra_hint = ""
            if self._arm_held[arm]:
                other = "right" if arm == "left" else "left"
                if (arm == "right" and target_xyz[0] < -0.10) or (arm == "left" and target_xyz[0] > 0.10):
                    extra_hint = (
                        f"; target x={target_xyz[0]:.2f} is outside {arm} arm reach — emit `handover` "
                        f"to transfer the held object to the {other} arm"
                    )
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=0,
                finished_t=self.clock.now(),
                fault_code="ik_plan_fail",
                detail=f"{err} target=({target_xyz[0]:.3f},{target_xyz[1]:.3f},{target_xyz[2]:.3f}){extra_hint}",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )

        steps, t_onset, fault = await self._play_joint_path(
            arm, path, grip_target=grip_during_move, profile=profile, cancel_ev=cancel_ev
        )
        if self.is_episode_end():
            return ActionReceipt(
                ok=True,
                status="task_done",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                detail=f"arm={arm} {pnote}",
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=True,
            )
        if fault is not None:
            return ActionReceipt(
                ok=False,
                status="fault" if fault != "budget" else "budget",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code=fault,
                detail=f"{fault} on {arm} arm",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        if cancel_ev.is_set():
            return ActionReceipt(
                ok=False,
                status="preempted",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code="epoch_preempted",
                detail="preempted mid-trajectory",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )

        # Phase-specific arrival check (strict 18mm/12deg on contact moves, 35mm/18deg on free space)
        arr_ok, _, _, arr_s = self._check_arrival(arm, tp_ach, strict=is_contact_move)
        arr_detail = f"arm={arm} {pnote}" + (f" {arr_s}" if arr_s else "")
        if not arr_ok:
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code="arrival_error",
                detail=f"arrival mismatch ({arr_detail})",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        if v == "yaw":
            self._arm_yaw_deg[arm] = yaw_deg
            self._arm_yaw_explicit[arm] = True
        if v == "move" and a.get("gripper") in ("open", "close"):
            target_g = 1.0 if a["gripper"] == "open" else 0.0
            s_g, _, _ = await self._dwell_gripper(arm, target_g, 6, cancel_ev)
            steps += s_g
            if a["gripper"] == "open" and self._arm_held[arm]:
                self._clear_arm_held(arm)
                self._push_frame()
                arr_detail += " (opened)"
            elif a["gripper"] == "close" and not self._arm_held[arm]:
                gw_mv = self._measured_grip_norm(arm)
                if gw_mv >= 0.04:
                    self._arm_held[arm] = True
                    self._arm_held_ref[arm] = "manual_grasp"
                    self._arm_held_obj_id[arm] = None
                    self._arm_held_extent_z[arm] = 0.04
                    self._arm_held_below_grasp_z[arm] = None
                    self._arm_held_offset_xy[arm] = (0.0, 0.0)
                    self._push_frame()
                    arr_detail += f" (grasped norm={gw_mv:.3f})"
                else:
                    arr_detail += f" (closed norm={gw_mv:.3f})"
        if v == "lift" and not self._arm_held[arm] and self._latched_grip[arm] <= _CLOSE_CMD_MAX:
            gv_lift = self._grasp_values(arm)
            gw_lift = self._measured_grip_norm(arm)
            if gv_lift is not None and float(gv_lift["z"]) >= TABLE_SURFACE_Z + 0.06 and gw_lift >= 0.04:
                self._arm_held[arm] = True
                self._arm_held_ref[arm] = "manual_grasp"
                self._arm_held_obj_id[arm] = None
                self._arm_held_extent_z[arm] = 0.04
                self._arm_held_below_grasp_z[arm] = None
                self._arm_held_offset_xy[arm] = (0.0, 0.0)
                self._arm_yaw_explicit[arm] = False
                self._push_frame()
                arr_detail += f" (confirmed manual_grasp norm={gw_lift:.3f})"

        # Post-pregrasp 0-step two-view stereo refinement -> feeds StreamRUA JIT 3D re-binding!
        if (
            self.enable_stereo_rebind
            and self.sam3_url
            and v == "reach"
            and affordance == "pregrasp"
            and a.get("obj_id") is not None
        ):
            oid = int(a["obj_id"])
            if self._try_stereo_refine(oid):
                self._push_frame()
                arr_detail += " stereo_refined"
                # Verify refined target remains within active arm's reach; if it crossed over, unlock & replan
                updated_el = self.scene_mgr.current().by_obj_id(oid)
                if updated_el is not None:
                    r_cal = float(
                        np.hypot(
                            updated_el.center_xyz[0] - self._arm_base_xy(arm)[0],
                            updated_el.center_xyz[1] - self._arm_base_xy(arm)[1],
                        )
                    )
                    if r_cal > 0.54:
                        self._locked_arm = None
                        return ActionReceipt(
                            ok=False,
                            status="fault",
                            steps_executed=steps,
                            phys_onset_t=t_onset or self.clock.now(),
                            finished_t=self.clock.now(),
                            fault_code="stale_target",
                            detail=f"{arr_detail}; calibrated target r={r_cal:.2f}m exceeds {arm} arm reach",
                            rebound_drift_m=admitted.rebound_drift_m,
                            held_ref=self._held_ref,
                            end_proprio=self._last_proprio,
                            task_success=False,
                        )

        return ActionReceipt(
            ok=True,
            status="completed",
            steps_executed=steps,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=arr_detail,
            rebound_drift_m=admitted.rebound_drift_m,
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_gripper(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        arm = self._active_arm
        other = "right" if arm == "left" else "left"
        g_tgt = 0.0 if v == "close" else 1.0
        n_hold = 8 if v == "close" else 6
        n_hold = n_hold
        if n_hold <= 0:
            return ActionReceipt(ok=False, status="budget", steps_executed=0, finished_t=self.clock.now())

        # Guard against trying to grasp a fixed button with `close oX:I`
        if v == "close" and a.get("ref") is not None:
            tgt_el = self.scene_mgr.current().by_obj_id(int(a["obj_id"])) if a.get("obj_id") is not None else None
            if tgt_el is not None and any(tok in _label_tokens(tgt_el.label) for tok in ("button", "switch")):
                return ActionReceipt(
                    ok=False,
                    status="fault",
                    steps_executed=0,
                    finished_t=self.clock.now(),
                    fault_code="fixed_button",
                    detail=f"cannot grasp fixed {tgt_el.label} ({tgt_el.ref}); use `press {tgt_el.ref} [count]` instead",
                    end_proprio=self._last_proprio,
                    task_success=False,
                )

        steps, t_onset, f_dw = await self._dwell_gripper(arm, g_tgt, n_hold, cancel_ev)
        if f_dw is not None and not self.is_episode_end():
            return ActionReceipt(
                ok=False,
                status="preempted" if f_dw == "preempted" else ("budget" if f_dw == "budget" else "fault"),
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code=f_dw,
                detail=f"{v} interrupted ({f_dw})",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        f_now = self.ring.newest()
        f_seq = f_now.seq if f_now else 0
        gw = self._measured_grip_norm(arm)

        if v == "close":
            # Bare `close` (no target ref): close active arm's jaws cleanly without affecting the other arm
            if a.get("ref") is None:
                self._clear_arm_held(arm)
                self._sync_attached_scene(f_seq)
                return ActionReceipt(
                    ok=True,
                    status="episode_end" if self.is_episode_end() else "completed",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    detail=f"{arm} jaws closed (non-grasp, norm={gw:.3f})",
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=False,
                )
            # Explicit `close oX:I`: 3-state grasp verification (HELD / UNCERTAIN +35mm lift + Spotter / EMPTY)
            gv_now = self._grasp_values(arm)
            tgt_el = self.scene_mgr.current().by_obj_id(int(a["obj_id"])) if a.get("obj_id") is not None else None
            allow_uncertain = (
                (gv_now is not None and float(gv_now["z"]) <= 0.785)
                or (tgt_el is not None and _is_rim_grasp_label(tgt_el.label))
            )
            ok_g, v_steps, g_detail, g_fault = await self._verify_grasp_three_state(
                arm,
                obj_id=a.get("obj_id"),
                ref=a.get("ref"),
                allow_uncertain_verify=allow_uncertain,
                intent_str=f"grasp {tgt_el.label if tgt_el is not None else a.get('ref')}",
                cancel_ev=cancel_ev,
            )
            steps += v_steps
            if not ok_g:
                return ActionReceipt(
                    ok=False,
                    status="fault",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    fault_code=g_fault or "empty_grasp",
                    detail=g_detail,
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=False,
                )
            return ActionReceipt(
                ok=True,
                status="episode_end" if self.is_episode_end() else "completed",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                detail=g_detail,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        else:
            released_oid = self._arm_held_obj_id[arm]
            sup_ref_oid = a.get("obj_id")
            sup_el = (
                self.scene_mgr.current().by_obj_id(int(sup_ref_oid))
                if (sup_ref_oid is not None and int(sup_ref_oid) != released_oid)
                else None
            )
            self._apply_provisional_release(arm, sup_el, f_seq)
            return ActionReceipt(
                ok=True,
                status="episode_end" if self.is_episode_end() else "completed",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                detail=f"{arm} opened (norm={gw:.3f})",
                held_ref=None,
                end_proprio=self._last_proprio,
                task_success=False,
            )

    async def _exec_arm_switch(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        target_arm = str(a["arm"]).lower()
        if target_arm not in ("left", "right"):
            return ActionReceipt(ok=False, status="fault", fault_code="bad_arm", detail=f"unknown arm {target_arm!r}")
        self._active_arm = target_arm
        self._locked_arm = None
        self._explicit_arm = target_arm
        self._push_frame()
        other = "right" if target_arm == "left" else "left"
        return ActionReceipt(
            ok=True,
            status="completed",
            steps_executed=0,
            phys_onset_t=self.clock.now(),
            finished_t=self.clock.now(),
            detail=(
                f"active={target_arm} (held={self._arm_held_ref[target_arm] or 'free'}); "
                f"{other} held={self._arm_held_ref[other] or 'free'}"
            ),
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_look(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        ref = a.get("ref")
        oid = a.get("obj_id")
        el = self.scene_mgr.current().by_obj_id(int(oid)) if oid is not None else None
        if el is None:
            return ActionReceipt(ok=False, status="fault", fault_code="stale_target", detail=f"{ref} not in scene table")
        look_key = (int(el.obj_id), int(el.incarnation))
        if self._active_look_counts.get(look_key, 0) >= 1:
            return ActionReceipt(
                ok=False, status="fault", fault_code="look_limit",
                detail=f"active wrist look already captured for {el.ref}; read the attached close-up and act",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        if 100 < 55:
            return ActionReceipt(
                ok=False, status="fault", fault_code="budget",
                detail=f"insufficient step budget ({100} < 55) for active wrist look",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        tx, ty, tz_top = float(el.center_xyz[0]), float(el.center_xyz[1]), float(el.z_top)
        free_arms = [ar for ar in ("left", "right") if not self._arm_held[ar] and self._locked_arm != ar]
        if not free_arms:
            return ActionReceipt(
                ok=False, status="fault", fault_code="no_free_arm",
                detail="both arms busy/holding; cannot move wrist camera for active look",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        arm = min(
            free_arms,
            key=lambda ar: float(np.hypot(tx - self._arm_base_xy(ar)[0], ty - self._arm_base_xy(ar)[1])),
        )
        other = "right" if arm == "left" else "left"
        vy = float(np.clip(ty + 0.085, -0.32, 0.25))
        vz = float(min(1.06, max(tz_top + 0.16, TABLE_SURFACE_Z + 0.18)))
        gv_other = self._grasp_values(other)
        if gv_other is not None and math.hypot(gv_other["x"] - tx, gv_other["y"] - vy) <= 0.24:
            if self._arm_held[other]:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="other_arm_blocking",
                    detail=f"{other} arm is holding near {el.ref}; skipping active look",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            await self._retract_other_arm_if_blocking(arm, (tx, vy), cancel_ev)

        path_v, _, _, err_v = await self._plan_arm_hybrid_async(
            arm, (tx, vy, vz), pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0,
            strict_contact=False, allow_radial_tilt=True,
        )
        if err_v is not None or path_v is None:
            path_v, _, _, err_v = await self._plan_arm_hybrid_async(
                arm, (tx, ty, vz), pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0,
                strict_contact=False, allow_radial_tilt=True,
            )
        if err_v is not None or path_v is None:
            return ActionReceipt(
                ok=False, status="fault", fault_code="ik_plan_fail",
                detail=f"active look vantage unreachable on {arm} ({err_v})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )
        if len(path_v) + 30 > 100:
            return ActionReceipt(
                ok=False, status="fault", fault_code="budget",
                detail=f"active look path ({len(path_v)} steps) exceeds safe remaining budget ({100})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        steps_total = 0
        t_onset: Optional[float] = None
        s_v, t_v, f_v = await self._play_joint_path(arm, path_v, grip_target=None, profile="normal", cancel_ev=cancel_ev)
        steps_total += s_v
        t_onset = t_onset or t_v
        if f_v is not None or cancel_ev.is_set() or self.is_episode_end():
            return ActionReceipt(
                ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else ("fault" if f_v else "preempted"),
                steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                fault_code=f_v or "", detail=f"active look stopped ({f_v or 'preempted'})",
                held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
            )

        w_rgb = self._raw_cam_rgb(f"cam_{arm}_wrist")
        ee_now = self._ee_pose(arm)
        attached_wrist = False
        proj_note = ""
        if w_rgb is not None and ee_now is not None:
            try:
                wcam = ee_pose_to_wrist_cam(ee_now, name=f"cam_{arm}_wrist")
                p_uv = world_to_pixel(wcam, el.center_xyz, check_bounds=True)
                if p_uv is not None:
                    u_p, v_p = int(round(p_uv[0])), int(round(p_uv[1]))
                    bbox_w = (max(0, u_p - 75), max(0, v_p - 75), min(IMG_W, u_p + 75), min(IMG_H, v_p + 75))
                    proj_note = f" uv=({u_p},{v_p})"
                else:
                    bbox_w = (IMG_W // 4, IMG_H // 6, 3 * IMG_W // 4, 5 * IMG_H // 6)
                    proj_note = " uv=center_fallback"
                crop_w = make_zoom_crop_png(w_rgb, bbox_w, label=f"WRIST {el.ref} {el.label}", out_size=320)
                if crop_w is not None:
                    self._pending_extra_pngs = (self._pending_extra_pngs + [crop_w])[-2:]
                    attached_wrist = True
            except Exception:
                pass
        stereo_ok = bool(self.sam3_url and self._try_stereo_refine(el.obj_id, force=True))
        gv_after = self._grasp_values(arm)
        if gv_after is not None and 100 >= 25:
            path_up, _, _, err_up = await self._plan_arm_hybrid_async(
                arm, (gv_after["x"], gv_after["y"], min(1.12, gv_after["z"] + 0.07)),
                pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, strict_contact=False, allow_radial_tilt=True,
            )
            if err_up is None and path_up is not None and len(path_up) <= max(10, 100 - 15):
                s_u, _, _ = await self._play_joint_path(arm, path_up, grip_target=None, profile="normal", cancel_ev=cancel_ev)
                steps_total += s_u
        self._active_look_counts[look_key] = self._active_look_counts.get(look_key, 0) + 1
        self._push_frame()
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"active_look({arm}) captured wrist close-up of {el.ref}{proj_note} (crop={attached_wrist}, stereo={stereo_ok})",
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_servo(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        ref = a.get("ref")
        oid = a.get("obj_id")
        el = self.scene_mgr.current().by_obj_id(int(oid)) if oid is not None else None
        if ref is not None and el is None:
            return ActionReceipt(ok=False, status="fault", fault_code="stale_target", detail=f"{ref} not in scene table")
        query_s = str(el.label) if el is not None else str(a.get("query") or "").strip()
        exp_xy: Optional[Tuple[float, float]] = None
        z_hint = 0.785
        if el is not None:
            exp_xy = (float(el.center_xyz[0]), float(el.center_xyz[1]))
            z_hint = max(_MIN_LOW_GRASP_Z, float(el.center_xyz[2]))
        elif admitted.target_xyz is not None:
            exp_xy = (float(admitted.target_xyz[0]), float(admitted.target_xyz[1]))
            z_hint = max(_MIN_LOW_GRASP_Z, float(admitted.target_xyz[2]))
        arm = (
            self._select_arm_for_target(exp_xy, allow_switch=not self._arm_held[self._active_arm])
            if exp_xy is not None
            else self._active_arm
        )
        if arm != self._active_arm:
            self._active_arm = arm
            self._push_frame()
        hover_z = min(0.96, max(0.88, z_hint + 0.11))
        t_onset = self.clock.now()
        s_err, s_steps, s_res = await self._run_wrist_servo(
            arm,
            query_s,
            hover_z=hover_z,
            pitch_deg=float(self._arm_pitch_deg[arm]),
            roll_deg=float(self._arm_roll_deg[arm]),
            z_hint=z_hint,
            expected_xy=exp_xy,
            max_iters=int(a.get("iters", 2)),
            cancel_ev=cancel_ev,
            obj_id=int(oid) if oid is not None else None,
        )
        if s_err is not None:
            return ActionReceipt(
                ok=False,
                status="preempted" if s_err == "preempted" else ("budget" if s_err == "budget" else "fault"),
                steps_executed=s_steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code="servo_fail",
                detail=f"servo {query_s!r} failed: {s_err}",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        err_mm = float((s_res or {}).get("err_mm", 0.0))
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=s_steps,
            phys_onset_t=t_onset,
            finished_t=self.clock.now(),
            detail=f"{arm} servo aligned to {query_s!r} (err={err_mm:.1f}mm, yaw={self._arm_yaw_deg[arm]:.1f}deg)",
            rebound_drift_m=admitted.rebound_drift_m,
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_home_park(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        which = str(a.get("arm", "both")).lower()
        targets = ["left", "right"] if (v == "home" and which == "both") else [which]
        steps_total = 0
        t_onset: Optional[float] = None
        # Serialized arm-by-arm homing/parking: refreshes arm 1 geometry before planning arm 2,
        # NEVER implicitly opens grippers, and accounts for held-object table clearance!
        for t_a in targets:
            if cancel_ev.is_set() or self.is_episode_end():
                break
            # Strict already-home skip check: both joint diff <=0.025 rad AND flange <=8mm/3deg -> 0 steps!
            if t_a in self._home_joints and t_a in self._home_flange:
                q_cur_h = self._arm_joints(t_a)
                fl_cur_h = self._ee_pose(t_a)
                q_hm_ref = self._home_joints[t_a]
                fl_hm_ref = self._home_flange[t_a]
                if (
                    fl_cur_h is not None
                    and float(np.max(np.abs(q_cur_h - q_hm_ref))) <= 0.025
                    and float(np.linalg.norm(fl_cur_h[:3] - fl_hm_ref[:3])) <= 0.008
                    and orientation_error_deg(fl_cur_h[3:7], fl_hm_ref[3:7]) <= 3.0
                ):
                    if not self._arm_held[t_a]:
                        self._arm_pitch_deg[t_a] = 0.0
                        self._arm_roll_deg[t_a] = 0.0
                        self._arm_yaw_deg[t_a] = 0.0
                        self._arm_yaw_explicit[t_a] = False
                    continue
            tz_eff = TABLE_SURFACE_Z + (min(0.06, 0.5 * self._arm_held_extent_z[t_a]) if self._arm_held[t_a] else 0.0)
            gv = self._grasp_values(t_a)
            lift_thresh = 0.88 if self._arm_held[t_a] else 0.84
            lift_dz = (0.08 if v == "home" else 0.06) if self._arm_held[t_a] else 0.06
            if gv is not None and gv["z"] < lift_thresh:
                p_up, _, _, e_u = await self._plan_arm_hybrid_async(
                    t_a,
                    (gv["x"], gv["y"], min(0.96, gv["z"] + lift_dz)),
                    pitch_deg=float(self._arm_pitch_deg[t_a]),
                    roll_deg=float(self._arm_roll_deg[t_a]),
                    yaw_deg=float(self._arm_yaw_deg[t_a]),
                    strict_contact=False,
                    allow_radial_tilt=True,
                    table_z_override=tz_eff,
                )
                if e_u is None and p_up is not None:
                    s_u, t_u, f_u = await self._play_joint_path(
                        t_a, p_up, grip_target=None, profile="normal", cancel_ev=cancel_ev
                    )
                    steps_total += s_u
                    t_onset = t_onset or t_u
                    if f_u is not None:
                        return ActionReceipt(
                            ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "fault",
                            steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                            fault_code=f_u, detail=f"{v}({t_a}) lift stopped ({f_u})",
                            held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                        )
            p_hm, tp_hm, e_hm = None, None, None
            # For FREE arms, prefer collision-checked joint-space homing (fast & smooth); keep held-arm Cartesian!
            if not self._arm_held[t_a] and t_a in self._home_joints:
                kin_a = self._kin_map[t_a]
                other_a = "right" if t_a == "left" else "left"
                other_pts_a = self._kin_map[other_a].centerline_points(self._arm_joints(other_a))
                cand_traj = resample_joint_polyline([self._arm_joints(t_a), self._home_joints[t_a]], _TRACKED_ARM_STEP_RAD)
                if all(
                    kin_a.check_table_clearance(q_wp, table_z=tz_eff)
                    and kin_a.arm_gap_to_points(q_wp, other_pts_a) >= 0.085
                    for q_wp in cand_traj[1:]
                ):
                    p_hm, e_hm = cand_traj, None
            if p_hm is None:
                home_fl = self._home_flange.get(t_a)
                hv = flange_pose_to_grasp_values(home_fl) if home_fl is not None else None
                if hv is not None:
                    p_hm, tp_hm, _, e_hm = await self._plan_arm_hybrid_async(
                        t_a,
                        (hv["x"], hv["y"], hv["z"]),
                        pitch_deg=hv["pitch_deg"],
                        roll_deg=hv["roll_deg"],
                        yaw_deg=hv["yaw_deg"],
                        strict_contact=False,
                        allow_radial_tilt=False,
                        table_z_override=tz_eff,
                    )
                else:
                    p_hm, tp_hm, e_hm = None, None, "missing_home_flange"
            if e_hm is not None or p_hm is None:
                return ActionReceipt(
                    ok=False, status="fault", fault_code="ik_plan_fail",
                    steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                    detail=f"{v}({t_a}) collision-free path failed ({e_hm}); gripper preserved",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            s_hm, t_hm, f_hm = await self._play_joint_path(
                t_a, p_hm, grip_target=None, profile="normal", cancel_ev=cancel_ev
            )
            steps_total += s_hm
            t_onset = t_onset or t_hm
            if f_hm is not None:
                return ActionReceipt(
                    ok=self.is_episode_end(), status="episode_end" if self.is_episode_end() else "fault",
                    steps_executed=steps_total, phys_onset_t=t_onset, finished_t=self.clock.now(),
                    fault_code=f_hm, detail=f"{v}({t_a}) stopped ({f_hm})",
                    held_ref=self._held_ref, end_proprio=self._last_proprio, task_success=False,
                )
            if not self._arm_held[t_a]:
                self._arm_pitch_deg[t_a] = 0.0
                self._arm_roll_deg[t_a] = 0.0
                self._arm_yaw_deg[t_a] = 0.0
                self._arm_yaw_explicit[t_a] = False
        self._push_frame()
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"{v}ed {which} serially ({steps_total} steps, grippers preserved)",
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_wait(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        n_req = int(a.get("steps", 20))
        t_onset = self.clock.now()
        ran, msg = await self.observe_step(steps=n_req)
        return ActionReceipt(
            ok=True,
            status="episode_end" if self.is_episode_end() else "completed",
            steps_executed=ran,
            phys_onset_t=t_onset,
            finished_t=self.clock.now(),
            detail=msg,
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_pose(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        """Move active arm directly to a 6-DoF world pose (x, y, z, roll, pitch, yaw)."""
        arm = self._active_arm
        tx, ty, tz = float(a["x"]), float(a["y"]), float(a["z"])
        roll_deg = float(a["roll_deg"])
        pitch_deg = float(a["pitch_deg"])
        yaw_deg = float(a["yaw_deg"])
        prof = str(a.get("profile", "normal"))
        path, target_fl, _, err = await self._plan_arm_hybrid_async(
            arm,
            (tx, ty, tz),
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            yaw_deg=yaw_deg,
            strict_contact=False,
            allow_radial_tilt=False,
        )
        if err is not None or path is None:
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=0,
                finished_t=self.clock.now(),
                fault_code="ik_plan_fail",
                detail=f"pose 6-DoF IK failed on {arm}: {err}",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        steps, t_onset, fault = await self._play_joint_path(
            arm, path, grip_target=float(self._latched_grip[arm]), profile=prof, cancel_ev=cancel_ev
        )
        self._push_frame()
        if fault is not None and not self.is_episode_end():
            return ActionReceipt(
                ok=False,
                status="preempted" if fault == "preempted" else "fault",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code=fault,
                detail=f"pose on {arm} stopped ({fault})",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        self._arm_roll_deg[arm] = roll_deg
        self._arm_pitch_deg[arm] = pitch_deg
        self._arm_yaw_deg[arm] = yaw_deg
        self._arm_yaw_explicit[arm] = True
        arr_ok, _, _, arr_s = self._check_arrival(arm, target_fl, strict=False)
        return ActionReceipt(
            ok=arr_ok or self.is_episode_end(),
            status="episode_end" if self.is_episode_end() else ("completed" if arr_ok else "fault"),
            steps_executed=steps,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            fault_code=None if (arr_ok or self.is_episode_end()) else "arrival_error",
            detail=f"{arm} pose -> ({tx:.3f},{ty:.3f},{tz:.3f}) rpy=({roll_deg:.0f},{pitch_deg:.0f},{yaw_deg:.0f}) {arr_s}",
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

    async def _exec_dual_move(
        self,
        admitted: AdmittedAction,
        v: str,
        a: dict[str, Any],
        *,
        epoch: int,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        """Move both left and right arms simultaneously in the same simulation steps."""
        l_xyz = (float(a["lx"]), float(a["ly"]), float(a["lz"]))
        r_xyz = (float(a["rx"]), float(a["ry"]), float(a["rz"]))
        prof = str(a.get("profile", "normal"))
        path_l, fl_l, _, err_l = await self._plan_arm_hybrid_async(
            "left",
            l_xyz,
            pitch_deg=self._arm_pitch_deg["left"],
            roll_deg=self._arm_roll_deg["left"],
            yaw_deg=self._arm_yaw_deg["left"],
            strict_contact=False,
            allow_radial_tilt=False,
        )
        if err_l is not None or path_l is None:
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=0,
                finished_t=self.clock.now(),
                fault_code="ik_plan_fail",
                detail=f"dual_move left arm IK failed: {err_l}",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        path_r, fl_r, _, err_r = await self._plan_arm_hybrid_async(
            "right",
            r_xyz,
            pitch_deg=self._arm_pitch_deg["right"],
            roll_deg=self._arm_roll_deg["right"],
            yaw_deg=self._arm_yaw_deg["right"],
            strict_contact=False,
            allow_radial_tilt=False,
        )
        if err_r is not None or path_r is None:
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=0,
                finished_t=self.clock.now(),
                fault_code="ik_plan_fail",
                detail=f"dual_move right arm IK failed: {err_r}",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )

        # Synchronize step count: both arms arrive together in max(steps_L, steps_R) ticks!
        if prof == "slow":
            end_rad, cruise_rad = _SLOW_ARM_STEP_RAD, _SLOW_ARM_CRUISE_RAD
        elif self._arm_held["left"] or self._arm_held["right"]:
            end_rad, cruise_rad = _LOADED_ARM_STEP_RAD, _LOADED_ARM_CRUISE_RAD
        else:
            end_rad, cruise_rad = _FREE_ARM_STEP_RAD, _FREE_ARM_CRUISE_RAD
        arr_l = np.asarray(path_l, dtype=np.float64)
        arr_r = np.asarray(path_r, dtype=np.float64)
        max_l = float(np.sum(np.max(np.abs(np.diff(arr_l, axis=0)), axis=1))) if len(arr_l) > 1 else 0.0
        max_r = float(np.sum(np.max(np.abs(np.diff(arr_r, axis=0)), axis=1))) if len(arr_r) > 1 else 0.0
        n_l = trapezoidal_step_count(max_l, end_rad, cruise_rad, ramp=_TRAP_RAMP_STEPS)
        n_r = trapezoidal_step_count(max_r, end_rad, cruise_rad, ramp=_TRAP_RAMP_STEPS)
        n_sync = max(2, min(_MAX_SEG_STEPS, max(n_l, n_r)))
        traj_l = resample_path_fixed_steps(path_l, n_sync)
        traj_r = resample_path_fixed_steps(path_r, n_sync)

        g_l = np.asarray([float(self._latched_grip["left"])], dtype=np.float32)
        g_r = np.asarray([float(self._latched_grip["right"])], dtype=np.float32)
        steps_total = 0
        t_onset: Optional[float] = None
        fault: Optional[str] = None
        for q_l, q_r in zip(traj_l, traj_r):
            if cancel_ev.is_set() or self.is_episode_end():
                if not self.is_episode_end():
                    fault = "preempted" if cancel_ev.is_set() else ("unstable" if self.is_episode_end() else "budget")
                break
            if t_onset is None:
                t_onset = self.clock.now()
            await self._step_official_action_async(
                {
                    "left_arm_joint_state": np.asarray(q_l, dtype=np.float32),
                    "right_arm_joint_state": np.asarray(q_r, dtype=np.float32),
                    "left_ee_joint_state": g_l.copy(),
                    "right_ee_joint_state": g_r.copy(),
                }
            )
            steps_total += 1
            await asyncio.sleep(0)

        self._push_frame()
        if fault is not None and not self.is_episode_end():
            return ActionReceipt(
                ok=False,
                status="preempted" if fault == "preempted" else "fault",
                steps_executed=steps_total,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code=fault,
                detail=f"dual_move stopped ({fault}) after {steps_total} steps",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=False,
            )
        ok_l, _, _, sl = self._check_arrival("left", fl_l, strict=False)
        ok_r, _, _, sr = self._check_arrival("right", fl_r, strict=False)
        both_ok = (ok_l and ok_r) or self.is_episode_end()
        return ActionReceipt(
            ok=both_ok,
            status="episode_end" if self.is_episode_end() else ("completed" if both_ok else "fault"),
            steps_executed=steps_total,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            fault_code=None if both_ok else "arrival_error",
            detail=f"dual_move sync ({steps_total} steps) L:{sl} R:{sr}",
            held_ref=self._held_ref,
            end_proprio=self._last_proprio,
            task_success=False,
        )

