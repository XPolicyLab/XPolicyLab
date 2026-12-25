"""Single-arm and bimanual grasp, release, transfer, withdrawal, dither, and homing routines."""

from __future__ import annotations

import math as _math
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

import numpy as _np

from e5prit_rua.core.robot.arx_kinematics import ARMS, gripper_orientation
from e5prit_rua.core.robot.schema import ArmCommand
from e5prit_rua.core.robot.transforms import Pose, finite_vector, quat_from_rot
from e5prit_rua.core.vision import multiview

if TYPE_CHECKING:
    from e5prit_rua.core.engine.controller import ManipulationEngine

DEFAULT_CLEAR_LIFT_M = 0.06
SUPPORT_JAW_SPREAD = 0.012

_RIM_AZ_LEFT = (180.0, 150.0, 210.0, 120.0, 240.0, 90.0, 270.0, 0.0)
_RIM_AZ_RIGHT = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0)
_OBS_AZ_DEFAULTS = (0.0, -35.0, 35.0, -70.0, 70.0)
_CARDINAL_SIGNS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAGONAL_SIGNS = ((1, 1), (-1, -1), (1, -1), (-1, 1))


def _normalize_deg(deg: float) -> float:
    mod = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if mod == -180.0 else mod


def _z_shift(pt: _np.ndarray, dz: float) -> _np.ndarray:
    return _np.array([float(pt[0]), float(pt[1]), float(pt[2]) + float(dz)], dtype=_np.float64)


def _dither_pattern(max_off: float, limit_attempts: int) -> list[tuple[float, float]]:
    r_inner = min(float(max_off), 0.0028)
    r_outer = float(max_off)
    grid = [(0.0, 0.0)]
    grid.extend((sx * r_inner, sy * r_inner) for sx, sy in _CARDINAL_SIGNS)
    if r_outer > r_inner + 0.0006:
        grid.extend((sx * r_outer, sy * r_outer) for sx, sy in _DIAGONAL_SIGNS)
    return grid[: max(1, int(limit_attempts) + 1)]


def _transverse_frame(axis_vec: _np.ndarray) -> tuple[_np.ndarray, _np.ndarray]:
    ref = _np.array([1.0, 0.0, 0.0]) if abs(float(axis_vec[0])) < 0.85 else _np.array([0.0, 1.0, 0.0])
    e1 = _np.cross(axis_vec, ref)
    e1 = e1 / max(float(_np.linalg.norm(e1)), 1e-9)
    return e1, _np.cross(axis_vec, e1)


class GraspMotionOps:
    """High-level manipulation primitives bound to a ``ManipulationEngine`` instance."""

    def __init__(self, engine: "ManipulationEngine") -> None:
        self._engine = engine

    def export_ops(self) -> dict[str, Callable[..., Any]]:
        """Expose the 10 manipulation primitives registered in the sandbox namespace."""
        return {
            "aim_wrist_camera": self.aim_wrist_camera,
            "grasp_and_lift": self.grasp_and_lift,
            "lower_and_release": self.lower_and_release,
            "home_arms": self.home_arms,
            "pinch_vessel_rim": self.pinch_vessel_rim,
            "position_overhead_view": self.position_overhead_view,
            "pull_back_tool": self.pull_back_tool,
            "safe_contact_release": self.safe_contact_release,
            "seat_with_wiggle": self.seat_with_wiggle,
            "transfer_bimanual": self.transfer_bimanual,
        }

    def _vertical_poses(
        self,
        side: str,
        base_pt: _np.ndarray,
        z_offsets: Sequence[float],
        *,
        yaw_deg: Optional[float],
        pitch_deg: float,
        roll_deg: float,
        quat_wxyz: Optional[Sequence[float]],
    ) -> list[Pose]:
        ctrl = self._engine
        return [
            ctrl.target_flange_pose(
                _z_shift(base_pt, dz),
                yaw=yaw_deg,
                pitch=pitch_deg,
                roll=roll_deg,
                quaternion=quat_wxyz,
                frame="grasp",
                arm=side,
            )
            for dz in z_offsets
        ]

    def _extract_roi_patch(self, snap: Any, side: str, cam_id: str) -> Optional[_np.ndarray]:
        cam = snap.cameras.get(cam_id)
        if cam is None or cam.intrinsics is None or cam.extrinsics is None:
            return None
        gp = self._engine.planner.model.grasp_pose_from_flange(snap.arms[side].ee_pose).position
        proj, z_cam = multiview.project_world_points(cam.intrinsics, cam.extrinsics, gp.reshape(1, 3))
        if not _np.all(_np.isfinite(proj)) or float(z_cam[0]) <= 0.05:
            return None
        cu, cv = round(float(proj[0, 0])), round(float(proj[0, 1]))
        img_h, img_w = cam.shape
        rad = 24
        if cu < rad or cu + rad >= img_w or cv < rad or cv + rad >= img_h:
            return None
        return cam.rgb[cv - rad : cv + rad, cu - rad : cu + rad].astype(_np.float32)

    def _lift_clear_for_home(self, chosen: list[str], lift_base: float) -> None:
        ctrl = self._engine
        z_ceil = float(ctrl.profile.workspace_max[2]) - 0.03
        for aid in chosen:
            if ctrl.governor.origin_distance()[aid]["position_m"] <= 0.04:
                continue
            cur = ctrl.obs.arms[aid].ee_pose
            gp_now = ctrl.grasp_point(aid)
            gp_home = ctrl.planner.model.grasp_pose_from_flange(ctrl.governor.origin[aid]).position
            req_z = ctrl.world4d.required_transit_z(gp_now, gp_home)
            dz = ctrl.governor.support_clearance_lift_m(cur, clear_lift_m=lift_base)
            if req_z is not None and req_z > float(gp_now[2]) + 0.01:
                dz = max(dz, min(0.16, float(req_z - gp_now[2])))
            if dz <= 0.01:
                continue
            z_dest = min(z_ceil, float(cur.position[2]) + dz)
            if z_dest > float(cur.position[2]) + 0.01:
                elev = Pose(_np.array([cur.position[0], cur.position[1], z_dest]), cur.quaternion)
                ctrl.motion.move_to(
                    aid, elev, path="line", final=True, guard_drop=False,
                    avoid_obstacles=False, label=f"home_lift_{aid}",
                )

    def _direct_joint_home(self, aid: str) -> dict[str, Any]:
        ctrl = self._engine
        q0 = ctrl.obs.arms[aid].joints.copy()
        q_goal = ctrl.governor.origin_joints[aid]
        dq = q_goal - q0
        n_steps = max(1, int(_math.ceil(float(_np.max(_np.abs(dq))) / 0.20)))
        snap = ctrl.obs
        frozen = {other: ctrl.executor.hold_joints(other) for other in ARMS}
        for idx in range(1, n_steps + 1):
            frac = idx / n_steps
            cmd_map = {
                other: ArmCommand(
                    ee_pose=None,
                    gripper=snap.arms[other].gripper_command,
                    joints=(q0 + frac * dq if other == aid else frozen[other]),
                )
                for other in ARMS
            }
            snap = ctrl.executor.step(cmd_map)
            ctrl.note_motion(snap.tick)
        err_p, err_a = snap.arms[aid].ee_pose.errors_to(ctrl.governor.origin[aid])
        return {
            "status": "tracking_reached" if err_p <= 0.02 else "blocked",
            "position_error_mm": round(err_p * 1000.0, 2),
            "rotation_error_deg": round(_math.degrees(err_a), 2),
            "path": "direct_joint_home",
        }

    def home_arms(
        self,
        *,
        sides: Sequence[str] = ARMS,
        release_jaws: bool = False,
        lift_margin_m: float = DEFAULT_CLEAR_LIFT_M,
        tag: str = "home_arms",
    ) -> dict[str, Any]:
        """Lift selected arms clear of obstacles and return them to initial episode poses."""
        ctrl = self._engine
        targets = [aid for aid in sides if aid in ARMS]
        if release_jaws:
            need_open = {aid: 1.0 for aid in targets if not ctrl.governor.gripper_fully_open(aid)}
            if need_open:
                ctrl.motion.set_grippers(need_open, settle_steps=4, label=f"{tag}_open")

        if lift_margin_m > 0.0:
            self._lift_clear_for_home(targets, lift_margin_m)

        goal_map = {aid: ctrl.governor.origin[aid] for aid in targets}
        if len(goal_map) == 2:
            paired = ctrl.motion.move_dual_arms(goal_map, paths={"left": "joint", "right": "joint"}, final=True, label=tag)
            if paired["status"] == "tracking_reached" and ctrl.governor.at_origin():
                return {"status": "at_initial_pose", "at_origin": True, "detail": paired}

        outcomes: dict[str, Any] = {}
        for aid in targets:
            origin_pose = ctrl.governor.origin[aid]
            ans = ctrl.motion.move_to(
                aid, origin_pose, path="auto", final=True, guard_drop=False, avoid_obstacles=True, label=f"{tag}_{aid}"
            )
            if ans["status"] != "tracking_reached":
                ans = ctrl.motion.move_to(
                    aid, origin_pose, path="joint", final=True, guard_drop=False, avoid_obstacles=False, label=f"{tag}_{aid}_j"
                )
            if ans["status"] != "tracking_reached":
                ans = self._direct_joint_home(aid)
            outcomes[aid] = ans

        settled_home = ctrl.governor.at_origin()
        return {
            "status": "at_initial_pose" if settled_home else "origin_unverified",
            "at_origin": settled_home,
            "moves": outcomes,
            "origin_distance": ctrl.governor.origin_distance(),
        }

    def seat_with_wiggle(
        self,
        side: str,
        drive_dir: Sequence[float],
        travel_m: float,
        *,
        wiggle_r_m: float = 0.0045,
        backoff_m: float = 0.004,
        try_limit: int = 6,
        is_final: bool = False,
        tag: str = "seat_with_wiggle",
    ) -> dict[str, Any]:
        """Push along ``drive_dir`` while cycling small lateral offsets to clear tight fits."""
        if side not in ARMS:
            raise ValueError(f"invalid arm id {side!r}")
        ctrl = self._engine
        vec = finite_vector(drive_dir, 3, "drive_dir")
        mag = float(_np.linalg.norm(vec))
        if mag < 1e-8:
            raise ValueError("insertion axis must have positive length")
        unit = vec / mag
        target_len = max(0.004, float(travel_m))
        eu, ev = _transverse_frame(unit)

        p0 = ctrl.obs.arms[side].ee_pose.position.copy()
        q0 = ctrl.obs.arms[side].ee_pose.quaternion.copy()
        offsets = _dither_pattern(wiggle_r_m, try_limit)

        peak_prog = 0.0
        peak_pair = (0.0, 0.0)
        trace: list[dict[str, Any]] = []
        spent_ticks = 0

        for attempt_i, (ou, ov) in enumerate(offsets):
            shift = eu * ou + ev * ov
            if attempt_i > 0:
                prog_now = float(_np.dot(ctrl.obs.arms[side].ee_pose.position - p0, unit))
                back_dist = max(0.0, prog_now - float(backoff_m))
                backoff = Pose(p0 + unit * back_dist + shift, q0)
                rb = ctrl.motion.move_to(
                    side, backoff, path="line", final=is_final, guard_drop=False, avoid_obstacles=False,
                    slow_mode=True, allow_contact=True, allow_yaw_flip=False, label=f"{tag}_shift_{attempt_i}",
                )
                spent_ticks += int(rb.get("ticks", 0))

            goal = Pose(p0 + unit * target_len + shift, q0)
            rp = ctrl.motion.move_to(
                side, goal, path="line", final=is_final, guard_drop=False, avoid_obstacles=False,
                slow_mode=True, allow_contact=True, allow_yaw_flip=False, label=f"{tag}_push_{attempt_i}",
            )
            spent_ticks += int(rp.get("ticks", 0))
            prog = float(_np.dot(ctrl.obs.arms[side].ee_pose.position - p0, unit))
            if prog > peak_prog:
                peak_prog, peak_pair = prog, (ou, ov)
            pair_mm = [round(ou * 1000.0, 2), round(ov * 1000.0, 2)]
            trace.append({
                "attempt": attempt_i, "offset_mm": pair_mm,
                "advance_mm": round(prog * 1000.0, 2), "status": rp["status"],
                "resistance_axis": rp.get("resistance_axis"),
            })
            if prog >= target_len - 0.0035:
                return {
                    "status": "inserted", "arm": side,
                    "advance_m": round(prog, 4), "target_depth_m": round(target_len, 4),
                    "offset_mm": pair_mm, "attempts": len(trace), "ticks": spent_ticks, "log": trace,
                }

        verdict = "partial_insert" if peak_prog >= 0.5 * target_len else "blocked"
        return {
            "status": verdict, "arm": side,
            "advance_m": round(peak_prog, 4), "target_depth_m": round(target_len, 4),
            "best_offset_mm": [round(peak_pair[0] * 1000.0, 2), round(peak_pair[1] * 1000.0, 2)],
            "attempts": len(trace), "ticks": spent_ticks, "log": trace,
        }

    def pull_back_tool(
        self,
        side: str,
        pullback_m: float = 0.04,
        *,
        route: str = "line",
        min_gap_m: Optional[float] = None,
        tag: str = "pull_back_tool",
    ) -> dict[str, Any]:
        """Retreat along negative tool-X with scaled pullback and vertical-lift fallbacks."""
        ctrl = self._engine
        now_pose = ctrl.obs.arms[side].ee_pose
        x_dir = now_pose.rotation()[:, 0]
        span = float(pullback_m)
        candidates: list[tuple[Pose, str, str]] = [
            (Pose(now_pose.position - span * x_dir, now_pose.quaternion), route, tag),
        ]
        if span > 0.015:
            candidates.append(
                (Pose(now_pose.position - (0.55 * span) * x_dir, now_pose.quaternion), route, f"{tag}_short")
            )
            candidates.append(
                (Pose(_z_shift(now_pose.position, min(span, 0.05)), now_pose.quaternion), "line", f"{tag}_up")
            )

        first: Optional[dict[str, Any]] = None
        for pose_cand, seg_route, seg_tag in candidates:
            res = ctrl.motion.move_to(
                side, pose_cand, path=seg_route, guard_drop=False, avoid_obstacles=False,
                min_clearance_m=min_gap_m, label=seg_tag,
            )
            if first is None:
                first = res
            if res["status"] != "path_blocked":
                return res
        return first  # type: ignore[return-value]

    def _run_support_probe(
        self,
        side: str,
        w_start: float,
        test_drop_m: float,
        test_step_m: float,
        pullback_m: float,
        tag: str,
    ) -> tuple[bool, dict[str, Any]]:
        ctrl = self._engine
        pose0 = ctrl.obs.arms[side].ee_pose
        gp0 = ctrl.grasp_point(side).copy()
        down_pose = Pose(_z_shift(pose0.position, -float(test_drop_m)), pose0.quaternion)
        res = ctrl.motion.move_to(
            side, down_pose, path="line", avoid_obstacles=False, allow_contact=True,
            allow_yaw_flip=False, guard_drop=True, step_m=max(0.003, float(test_step_m)),
            settle_ticks=3, label=f"{tag}_probe",
        )
        probe_status = str(res.get("status") or "")
        if probe_status == "dropped" or ctrl.motion.holding_state(side)["holding"] == "no":
            ctrl.executor.sync_hold_joints(side, ctrl.obs.arms[side].joints)
            return False, {
                "status": "dropped", "arm": side,
                "retained": False, "tactile_support": False,
                "lifted_back": False, "probe": res,
            }
        if probe_status == "path_blocked":
            ctrl.executor.sync_hold_joints(side, ctrl.obs.arms[side].joints)
            return False, {
                "status": "path_blocked", "arm": side,
                "retained": ctrl.motion.holding_state(side)["holding"] != "no",
                "tactile_support": False, "lifted_back": False, "probe": res,
            }
        dz_lag = float((res.get("lag_vector_mm") or [0.0, 0.0, 0.0])[2])
        axis_tag = str(res.get("resistance_axis", "none"))
        supported = axis_tag == "z_from_below" or dz_lag <= -3.5 or (probe_status == "contact_stopped" and dz_lag <= -2.5)
        if not supported:
            dropped_mm = round(float(gp0[2] - ctrl.grasp_point(side)[2]) * 1000.0, 2)
            spread = float(ctrl.obs.arms[side].gripper_opening) - w_start
            jaws_forced = spread >= SUPPORT_JAW_SPREAD
            retreat: dict[str, Any] | None = None
            lifted_ok = False
            if jaws_forced:
                ctrl.executor.sync_hold_joints(side, ctrl.obs.arms[side].joints)
            else:
                retreat = ctrl.motion.move_to(
                    side, pose0, path="line", avoid_obstacles=False, allow_yaw_flip=False,
                    guard_drop=True, step_m=0.012, settle_ticks=2, label=f"{tag}_probe_abort_up",
                )
                lifted_ok = retreat.get("status") == "tracking_reached"
            return False, {
                "status": "not_supported", "arm": side,
                "retained": ctrl.motion.holding_state(side)["holding"] != "no",
                "tactile_support": False, "jaw_spread": round(spread, 4),
                "lifted_back": lifted_ok, "retreat": retreat, "probe_travel_mm": dropped_mm,
                "resistance_axis": axis_tag, "lag_vector_mm": res.get("lag_vector_mm"), "probe": res,
            }

        # Hold measured joint state to shed downward preload before opening jaws.
        ctrl.executor.sync_hold_joints(side, ctrl.obs.arms[side].joints)
        opened = ctrl.motion.set_gripper(side, 1.0, settle_steps=3, label=f"{tag}_open")
        pulled = self.pull_back_tool(side, pullback_m=float(pullback_m), tag=f"{tag}_withdraw")
        return True, {
            "status": "released_supported", "arm": side, "tactile_support": True,
            "roi_mad": 0.0, "probe": res, "open": opened, "withdraw": pulled,
        }

    def safe_contact_release(
        self,
        side: str,
        *,
        check_support: bool = True,
        test_drop_m: float = 0.026,
        test_step_m: float = 0.007,
        crack_delta: float = 0.12,
        roi_mad_limit: float = 25.0,
        pullback_m: float = 0.04,
        settle_cycles: int = 4,
        view: str = "head",
        tag: str = "safe_contact_release",
    ) -> dict[str, Any]:
        """Open jaws only after verifying upward physical resistance or ROI stability.

        ``released_supported`` only confirms downward contact reaction, not full seating
        inside a cavity: when an opening is narrower than an object's long axis, lowering
        it flat still bridges the rim—tilt the long axis along the cavity depth axis so
        one end enters first. Before subsequent steps obscure the opening, verify each
        placed item against the empty opening's measured ``rim_z`` and overhead views:
        seated items sit compactly inside the opening with their 3D center near or below
        ``rim_z``; if an item remains perched above ``rim_z``, gently press or roll one
        end down or re-orient it into the cavity.
        """
        ctrl = self._engine
        w_init = float(ctrl.obs.arms[side].gripper_opening)
        patch0 = self._extract_roi_patch(ctrl.obs, side, view)
        if patch0 is None:
            regrab = ctrl.motion.set_gripper(side, min(w_init, 0.10), settle_steps=4, label=f"{tag}_reclamp_blind")
            return {"status": "support_unverified", "arm": side, "reason": "grasp_roi_unobservable", "roi_mad": None, "reclamp": regrab}

        if check_support and float(test_drop_m) > 1e-3 and ctrl.motion.holding_state(side)["holding"] != "no":
            _, outcome = self._run_support_probe(side, w_init, test_drop_m, test_step_m, pullback_m, tag)
            return outcome

        crack_w = min(1.0, max(w_init + float(crack_delta), 0.18))
        dwell = max(2, int(settle_cycles))
        cracked = ctrl.motion.set_gripper(side, crack_w, settle_steps=dwell, label=f"{tag}_crack")
        ctrl.wait(ticks=dwell)
        patch1 = self._extract_roi_patch(ctrl.obs, side, view)
        if patch1 is None or patch0.shape != patch1.shape:
            regrab = ctrl.motion.set_gripper(side, min(w_init, 0.10), settle_steps=4, label=f"{tag}_reclamp_blind")
            return {
                "status": "support_unverified", "arm": side, "reason": "grasp_roi_unobservable",
                "roi_mad": None, "tactile_support": False, "crack": cracked, "reclamp": regrab,
            }

        mad_val = float(_np.mean(_np.abs(patch1 - patch0)))
        if mad_val > float(roi_mad_limit):
            regrab = ctrl.motion.set_gripper(side, 0.0, settle_steps=5, label=f"{tag}_reclamp_slip")
            return {
                "status": "slipped_reclamped", "arm": side, "roi_mad": round(mad_val, 2),
                "tactile_support": False, "crack": cracked, "reclamp": regrab,
            }

        opened = ctrl.motion.set_gripper(side, 1.0, settle_steps=4, label=f"{tag}_open")
        pulled = self.pull_back_tool(side, pullback_m=float(pullback_m), tag=f"{tag}_withdraw")
        return {
            "status": "released_supported", "arm": side, "tactile_support": False,
            "roi_mad": round(mad_val, 2), "probe": None, "open": opened, "withdraw": pulled,
        }

    def transfer_bimanual(
        self,
        src_side: str,
        dst_side: str,
        meet_m: Any,
        *,
        src_yaw_deg: Optional[float] = None,
        src_pitch_deg: float = 0.0,
        src_roll_deg: float = 0.0,
        dst_yaw_deg: Optional[float] = None,
        dst_pitch_deg: float = 0.0,
        dst_roll_deg: float = 90.0,
        standoff_m: float = 0.07,
        tag: str = "transfer_bimanual",
    ) -> dict[str, Any]:
        """Hand a held item from ``src_side`` to ``dst_side`` after verifying new grip."""
        if len({src_side, dst_side}) != 2 or not ({src_side, dst_side} <= set(ARMS)):
            raise ValueError("src_side and dst_side must be distinct valid arm names")
        ctrl = self._engine
        mid_pt = ctrl.memory.resolve_xyz(meet_m)
        yaw_d = (0.0 if src_side == "left" else 180.0) if src_yaw_deg is None else float(src_yaw_deg)
        yaw_r = _normalize_deg(yaw_d + 180.0) if dst_yaw_deg is None else float(dst_yaw_deg)

        pose_d = ctrl.target_flange_pose(mid_pt, yaw=yaw_d, pitch=src_pitch_deg, roll=src_roll_deg, frame="grasp", arm=src_side)
        rot_r = gripper_orientation(yaw_r, dst_pitch_deg, dst_roll_deg)
        quat_r = quat_from_rot(rot_r)
        pose_r = ctrl.target_flange_pose(mid_pt, quaternion=quat_r, frame="grasp", arm=dst_side)
        pre_pt = mid_pt - rot_r[:, 0] * float(standoff_m)
        pose_pre = ctrl.target_flange_pose(pre_pt, quaternion=quat_r, frame="grasp", arm=dst_side)

        ctrl.motion.set_gripper(dst_side, 1.0, settle_steps=3, label=f"{tag}_recv_open")
        mv_d = ctrl.motion.move_to(src_side, pose_d, path="auto", label=f"{tag}_donor")
        if mv_d["status"] != "tracking_reached":
            return {"status": mv_d["status"], "stage": "donor_pose", "detail": mv_d}

        mv_pre = ctrl.motion.move_to(
            dst_side, pose_pre, path="auto", guard_drop=False, min_clearance_m=0.002, label=f"{tag}_recv_pre"
        )
        if mv_pre["status"] != "tracking_reached":
            return {"status": mv_pre["status"], "stage": "receiver_standoff", "detail": mv_pre}

        mv_in = ctrl.motion.move_to(
            dst_side, pose_r, path="line", guard_drop=False, avoid_obstacles=False,
            min_clearance_m=0.002, label=f"{tag}_recv_in",
        )
        if mv_in["status"] not in ("tracking_reached", "blocked"):
            return {"status": mv_in["status"], "stage": "receiver_approach", "detail": mv_in}

        grip_r = ctrl.motion.set_gripper(dst_side, 0.0, settle_steps=4, label=f"{tag}_recv_close")
        if ctrl.motion.holding_state(dst_side)["holding"] == "no":
            ctrl.motion.set_gripper(dst_side, 1.0, settle_steps=3, label=f"{tag}_recv_abort_open")
            self.pull_back_tool(dst_side, pullback_m=float(standoff_m), tag=f"{tag}_recv_abort_back")
            return {"status": "receiver_missed", "donor_retained": True, "receiver_close": grip_r}

        grip_d = ctrl.motion.set_gripper(src_side, 1.0, settle_steps=3, label=f"{tag}_donor_open")
        mv_back = self.pull_back_tool(
            src_side, pullback_m=float(standoff_m),
            min_gap_m=0.002, tag=f"{tag}_donor_back",
        )
        return {
            "status": "transferred", "donor": src_side, "receiver": dst_side,
            "receiver_holding": ctrl.motion.holding_state(dst_side),
            "donor_open": grip_d, "donor_retreat": mv_back,
        }

    def lower_and_release(
        self,
        side: str,
        pos_m: Any,
        *,
        yaw_deg: Optional[float] = None,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        quat_wxyz: Optional[Sequence[float]] = None,
        pre_height_m: float = 0.08,
        depart_height_m: float = 0.08,
        release_open: float = 1.0,
        settle_cycles: int = 5,
        tag: str = "lower_and_release",
    ) -> dict[str, Any]:
        """Hover, descend with contact enabled, release, pause, and lift clear vertically.

        Before initial vertical or slot insertion of visually asymmetric or hinged objects, verify
        visible feature polarity (which edge or side faces up or forward) against the reference
        ending frame.
        """
        ctrl = self._engine
        dest = ctrl.memory.resolve_xyz(pos_m)
        pose_hov, pose_drop, pose_up = self._vertical_poses(
            side, dest, (pre_height_m, 0.0, depart_height_m),
            yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg, quat_wxyz=quat_wxyz,
        )

        res_hov = ctrl.motion.move_to(side, pose_hov, path="auto", label=f"{tag}_hover")
        if res_hov["status"] != "tracking_reached":
            return {"status": res_hov["status"], "stage": "hover", "detail": res_hov}

        res_dn = ctrl.motion.move_to(
            side, pose_drop, path="line", avoid_obstacles=False, precision=True, allow_contact=True, label=f"{tag}_descend"
        )
        if res_dn["status"] not in ("tracking_reached", "blocked", "contact_stopped"):
            return {"status": res_dn["status"], "stage": "descend", "detail": res_dn}

        res_open = ctrl.motion.set_gripper(side, release_open, settle_steps=settle_cycles, label=f"{tag}_open")
        ctrl.wait(ticks=3)
        res_up = ctrl.motion.move_to(side, pose_up, path="line", guard_drop=False, avoid_obstacles=False, label=f"{tag}_retreat")
        return {
            "status": "placed" if res_up["status"] == "tracking_reached" else res_up["status"],
            "arm": side, "hover": res_hov, "descend": res_dn, "open": res_open, "retreat": res_up,
        }

    def grasp_and_lift(
        self,
        side: str,
        pos_m: Any,
        *,
        yaw_deg: float = 0.0,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        quat_wxyz: Optional[Sequence[float]] = None,
        pre_height_m: float = 0.08,
        lift_height_m: float = 0.08,
        pre_open: float = 1.0,
        grip_close: float = 0.0,
        settle_cycles: int = 5,
        tag: str = "grasp_and_lift",
    ) -> dict[str, Any]:
        """Pre-open jaws, hover above target, descend linearly, clamp, and lift with drop guard."""
        ctrl = self._engine
        grasp_pt = ctrl.memory.resolve_xyz(pos_m)
        res_open = ctrl.motion.set_gripper(side, pre_open, settle_steps=3, label=f"{tag}_open")
        pose_hov, pose_grab, pose_lift = self._vertical_poses(
            side, grasp_pt, (pre_height_m, 0.0, lift_height_m),
            yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg, quat_wxyz=quat_wxyz,
        )

        res_hov = ctrl.motion.move_to(side, pose_hov, path="auto", guard_drop=False, label=f"{tag}_hover")
        if res_hov["status"] != "tracking_reached":
            return {"status": res_hov["status"], "stage": "hover", "detail": res_hov}

        res_dn = ctrl.motion.move_to(
            side, pose_grab, path="line", guard_drop=False, avoid_obstacles=False, precision=True, label=f"{tag}_descend"
        )
        if res_dn["status"] not in ("tracking_reached", "blocked"):
            return {"status": res_dn["status"], "stage": "descend", "detail": res_dn}

        res_close = ctrl.motion.set_gripper(side, grip_close, settle_steps=settle_cycles, label=f"{tag}_close")
        res_lift = ctrl.motion.move_to(side, pose_lift, path="line", guard_drop=True, avoid_obstacles=False, label=f"{tag}_lift")
        grip = ctrl.motion.holding_state(side)
        if res_lift["status"] == "tracking_reached":
            res_tag = "lifted" if grip["holding"] != "no" else "missed"
        else:
            res_tag = res_lift["status"]
        return {
            "status": res_tag, "arm": side, "holding": grip["holding"], "opening": grip["opening"],
            "open": res_open, "hover": res_hov, "descend": res_dn, "close": res_close, "lift": res_lift,
        }

    def pinch_vessel_rim(
        self,
        side: str,
        center_m: Any,
        rim_radius_m: float,
        *,
        lip_z_m: Optional[float] = None,
        bearing_deg: Optional[float] = None,
        bite_depth_m: float = 0.015,
        pre_height_m: float = 0.07,
        lift_height_m: float = 0.08,
        pitch_deg: float = 90.0,
        tag: str = "pinch_vessel_rim",
    ) -> dict[str, Any]:
        """Grip a hollow rim radially at the minimum-joint-motion reachable azimuth."""
        ctrl = self._engine
        ctr = ctrl.memory.resolve_xyz(center_m)
        z_lip = float(ctr[2]) if lip_z_m is None else float(lip_z_m)
        z_target = z_lip - max(0.005, float(bite_depth_m))
        rad = max(0.01, float(rim_radius_m))
        az_pool = [float(bearing_deg)] if bearing_deg is not None else list(_RIM_AZ_LEFT if side == "left" else _RIM_AZ_RIGHT)
        q_seed = ctrl.obs.arms[side].joints

        candidates: list[tuple[float, _np.ndarray, float]] = []
        for az in az_pool:
            th = _math.radians(az)
            pt = _np.array([ctr[0] + rad * _math.cos(th), ctr[1] + rad * _math.sin(th), z_target], dtype=_np.float64)
            yaw_val = _normalize_deg(az)
            flange = ctrl.target_flange_pose(pt, yaw=yaw_val, pitch=pitch_deg, frame="grasp", arm=side)
            sol, _, _ = ctrl.planner.solve_ik(side, flange, seed=q_seed)
            if sol is not None:
                candidates.append((float(_np.linalg.norm(sol - q_seed)), pt, yaw_val))

        if not candidates:
            return {"status": "path_blocked", "arm": side, "reason": "no reachable perimeter grasp azimuth"}
        _, chosen_pt, chosen_yaw = min(candidates, key=lambda item: item[0])
        res = self.grasp_and_lift(
            side, chosen_pt, yaw_deg=chosen_yaw, pitch_deg=pitch_deg,
            pre_height_m=pre_height_m, lift_height_m=lift_height_m, tag=tag,
        )
        res["wall_xyz"] = [round(float(c), 4) for c in chosen_pt]
        res["yaw"] = round(chosen_yaw, 2)
        return res

    def aim_wrist_camera(
        self,
        side: str,
        focus_m: Any,
        *,
        standoff_m: float = 0.22,
        pitch_deg: float = 65.0,
        yaw_deg: Optional[float] = None,
    ) -> dict[str, Any]:
        """Seek a reachable camera viewpoint pointing directly toward ``focus_m``."""
        ctrl = self._engine
        aim = ctrl.memory.resolve_xyz(focus_m)
        q_seed = ctrl.obs.arms[side].joints
        az_seq = [float(yaw_deg)] if yaw_deg is not None else list(_OBS_AZ_DEFAULTS)
        for p_val in (float(pitch_deg), 55.0, 75.0, 45.0):
            for az_val in az_seq:
                rot = gripper_orientation(az_val, p_val, 0.0)
                pose = Pose.from_rot_pos(rot, aim - float(standoff_m) * rot[:, 0])
                sol, _, _ = ctrl.planner.solve_ik(side, pose, seed=q_seed)
                if sol is None:
                    continue
                res = ctrl.motion.move_to(side, pose, path="auto", label=f"aim_wrist_camera_{side}")
                if res.get("status") == "tracking_reached":
                    return res
        return {"status": "path_blocked", "arm": side, "reason": "no reachable camera vantage"}

    def position_overhead_view(
        self,
        side: str,
        focus_m: Any,
        *,
        altitude_m: float = 0.22,
        yaw_deg: float = 0.0,
        pitch_deg: float = 85.0,
    ) -> dict[str, Any]:
        """Move ``side`` flange vertically above ``focus_m`` for top-down wrist framing."""
        ctrl = self._engine
        spot = _z_shift(ctrl.memory.resolve_xyz(focus_m), altitude_m)
        pose = ctrl.target_flange_pose(spot, yaw=yaw_deg, pitch=pitch_deg, frame="flange", arm=side)
        return ctrl.motion.move_to(side, pose, path="auto", label=f"position_overhead_view_{side}")
