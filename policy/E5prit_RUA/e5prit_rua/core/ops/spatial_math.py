"""Projective geometry, SO(3) math helpers, reachability screening, and camera vantage search."""

from __future__ import annotations

import math as _math
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

import numpy as _np

from e5prit_rua.core.robot.arx_kinematics import ARMS, bimanual_clearance, gripper_orientation
from e5prit_rua.core.robot.transforms import Pose, axis_angle_to_rot, finite_vector, quat_from_rot
from e5prit_rua.core.vision import features, multiview

if TYPE_CHECKING:
    from e5prit_rua.core.engine.controller import ManipulationEngine


def _fold_deg(angle: float) -> float:
    val = (float(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if val == -180.0 else val


def _fmt_vec(arr: Sequence[float] | _np.ndarray, places: int = 4) -> list[float]:
    return [round(float(item), places) for item in arr]


def _calibrated_cam(obs_obj: Any, cam_name: str) -> Any:
    key = str(cam_name)
    if key not in obs_obj.cameras:
        raise ValueError(f"missing camera {key!r}")
    cam = obs_obj.cameras[key]
    if cam.intrinsics is None or cam.extrinsics is None:
        raise ValueError(f"camera {key!r} is missing intrinsic or extrinsic calibration")
    return cam


def _focal_px(intrinsics: Any) -> float:
    mat = _np.asarray(intrinsics, dtype=_np.float64)
    return 0.5 * (float(mat[0, 0]) + float(mat[1, 1]))


class SpatialMathOps:
    """Zero-tick geometry, rigid-body transforms, IK preflight checks, and view ranking."""

    def __init__(self, engine: "ManipulationEngine") -> None:
        self._engine = engine

    def export_ops(self) -> dict[str, Callable[..., Any]]:
        """Expose the 19 zero-tick spatial math and kinematics callables."""
        return {
            "backproject_pixel_3d": self.backproject_pixel_3d,
            "build_object_frame": self.build_object_frame,
            "closest_point_ray_to_line": self.closest_point_ray_to_line,
            "compute_rigid_reorient": self.compute_rigid_reorient,
            "detect_scene_diff": self.detect_scene_diff,
            "dual_arm_gap_check": self.dual_arm_gap_check,
            "euler_deg_to_quat": self.euler_deg_to_quat,
            "euler_deg_to_rotmat": self.euler_deg_to_rotmat,
            "fit_axis_3d": self.fit_axis_3d,
            "intersect_pixels_with_plane": self.intersect_pixels_with_plane,
            "measure_slot_from_uv": self.measure_slot_from_uv,
            "rodrigues_deg_matrix": self.rodrigues_deg_matrix,
            "sample_view_poses": self.sample_view_poses,
            "test_arm_reachability": self.test_arm_reachability,
            "triangulate_named_points": self.triangulate_named_points,
            "unproject_pixel_ray": self.unproject_pixel_ray,
            "uv_offset_to_world_shift": self.uv_offset_to_world_shift,
            "validate_waypoints": self.validate_waypoints,
            "world_point_to_uv": self.world_point_to_uv,
        }

    def euler_deg_to_rotmat(self, yaw_deg: float, pitch_deg: float = 90.0, roll_deg: float = 0.0) -> _np.ndarray:
        """Build a 3x3 flange rotation matrix from Euler yaw/pitch/roll in degrees."""
        return gripper_orientation(float(yaw_deg), float(pitch_deg), float(roll_deg))

    def euler_deg_to_quat(self, yaw_deg: float = 0.0, pitch_deg: float = 90.0, roll_deg: float = 0.0) -> list[float]:
        """Convert yaw/pitch/roll degrees to unit ``[w, x, y, z]`` quaternion form."""
        return _fmt_vec(quat_from_rot(self.euler_deg_to_rotmat(yaw_deg, pitch_deg, roll_deg)), 6)

    def rodrigues_deg_matrix(self, rot_axis: Sequence[float], angle_deg: float) -> _np.ndarray:
        """Build a 3x3 rotation matrix for ``angle_deg`` rotation about ``rot_axis``."""
        return axis_angle_to_rot(rot_axis, _math.radians(float(angle_deg)))

    def dual_arm_gap_check(
        self,
        left_q: Optional[Sequence[float]] = None,
        right_q: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Return signed minimum link-capsule gap between left and right arm configurations."""
        ctrl = self._engine
        jl = ctrl.obs.arms["left"].joints if left_q is None else finite_vector(left_q, 6, "left_q")
        jr = ctrl.obs.arms["right"].joints if right_q is None else finite_vector(right_q, 6, "right_q")
        return bimanual_clearance(ctrl.planner.model, jl, jr)

    def sample_view_poses(
        self,
        side: str,
        focus_m: Any,
        *,
        radii_m: Sequence[float] = (0.18, 0.24, 0.30),
        pitch_grid_deg: Sequence[float] = (45.0, 65.0, 85.0),
        yaw_grid_deg: Sequence[float] = (-45.0, 0.0, 45.0, -90.0, 90.0),
    ) -> list[dict[str, Any]]:
        """Enumerate and sort collision-free wrist camera viewpoints aimed at ``focus_m``."""
        ctrl = self._engine
        aim = ctrl.memory.resolve_xyz(focus_m)
        q_seed = ctrl.obs.arms[side].joints
        other = "right" if side == "left" else "left"
        q_other = ctrl.obs.arms[other].joints
        ranked: list[dict[str, Any]] = []
        for rad in radii_m:
            for pit in pitch_grid_deg:
                for az in yaw_grid_deg:
                    rot = gripper_orientation(float(az), float(pit), 0.0)
                    flange_xyz = aim - float(rad) * rot[:, 0]
                    sol, _, _ = ctrl.planner.solve_ik(side, Pose.from_rot_pos(rot, flange_xyz), seed=q_seed)
                    if sol is None:
                        continue
                    pair_q = (sol, q_other) if side == "left" else (q_other, sol)
                    gap = float(bimanual_clearance(ctrl.planner.model, pair_q[0], pair_q[1])["clearance_m"])
                    if gap < 0.015:
                        continue
                    ranked.append({
                        "arm": side, "flange_xyz": _fmt_vec(flange_xyz),
                        "yaw": round(float(az), 1), "pitch": round(float(pit), 1),
                        "distance_m": round(float(rad), 3),
                        "joint_travel_deg": round(float(_math.degrees(_np.linalg.norm(sol - q_seed))), 1),
                        "clearance_m": round(gap, 4),
                    })
        ranked.sort(key=lambda rec: rec["joint_travel_deg"])
        return ranked[:8]

    def build_object_frame(
        self,
        origin_m: Sequence[float],
        x_ref_m: Sequence[float],
        plane_ref_m: Sequence[float],
    ) -> dict[str, Any]:
        """Orthonormalize a right-handed basis from three non-collinear world points."""
        o_pt = finite_vector(origin_m, 3, "origin_m")
        x_pt = finite_vector(x_ref_m, 3, "x_ref_m")
        p_pt = finite_vector(plane_ref_m, 3, "plane_ref_m")
        raw_x = x_pt - o_pt
        len_x = _math.sqrt(float(raw_x @ raw_x))
        if len_x < 1e-6:
            raise ValueError("origin_m and x_ref_m coincide")
        x_u = raw_x / len_x
        disp = p_pt - o_pt
        y_raw = disp - float(disp @ x_u) * x_u
        len_y = _math.sqrt(float(y_raw @ y_raw))
        if len_y < 1e-6:
            raise ValueError("landmark triplet is collinear")
        y_u = y_raw / len_y
        z_u = _np.cross(x_u, y_u)
        rot = _np.column_stack([x_u, y_u, z_u])
        return {"origin_xyz": _fmt_vec(o_pt), "rotation": rot, "quaternion": _fmt_vec(quat_from_rot(rot), 6)}

    def compute_rigid_reorient(
        self,
        side: str,
        src_pos_m: Sequence[float],
        src_rot_3x3: _np.ndarray,
        dst_pos_m: Sequence[float],
        dst_rot_3x3: _np.ndarray,
        *,
        ref_frame: str = "grasp",
    ) -> dict[str, Any]:
        """Transform current arm pose so a rigidly attached feature aligns with a goal frame."""
        ctrl = self._engine
        p0 = finite_vector(src_pos_m, 3, "src_pos_m")
        r0 = _np.asarray(src_rot_3x3, dtype=_np.float64)
        p1 = finite_vector(dst_pos_m, 3, "dst_pos_m")
        r1 = _np.asarray(dst_rot_3x3, dtype=_np.float64)
        if r0.shape != (3, 3) or r1.shape != (3, 3):
            raise ValueError("rotation matrices must have shape (3, 3)")
        dr = r1 @ r0.T
        ee_cur = ctrl.frame_pose(side, ref_frame)
        r_goal = dr @ ee_cur.rotation()
        p_goal = p1 + dr @ (ee_cur.position - p0)
        q_goal = quat_from_rot(r_goal)
        flange = ctrl.target_flange_pose(p_goal, quaternion=q_goal, frame=ref_frame, arm=side)
        ik_chk = ctrl.planner.check_reach(side, flange, seed=ctrl.obs.arms[side].joints)
        return {
            "arm": side, "frame": ref_frame, "xyz": _fmt_vec(p_goal),
            "quaternion": _fmt_vec(q_goal, 6), "rotation": r_goal,
            "reachable": ik_chk["reachable"], "joint_travel_deg": ik_chk["joint_travel_deg"],
        }

    def test_arm_reachability(
        self,
        pos_m: Any,
        *,
        yaw_deg: Optional[float] = None,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        quat_wxyz: Optional[Sequence[float]] = None,
        ref_frame: str = "grasp",
        sides: Sequence[str] = ARMS,
    ) -> dict[str, dict[str, Any]]:
        """Query IK feasibility and joint motion cost for specified arm(s) without stepping."""
        ctrl = self._engine
        pos = ctrl.memory.resolve_xyz(pos_m)
        report: dict[str, dict[str, Any]] = {}
        for aid in sides:
            flange = ctrl.target_flange_pose(pos, yaw=yaw_deg, pitch=pitch_deg, roll=roll_deg, quaternion=quat_wxyz, frame=ref_frame, arm=aid)
            report[aid] = ctrl.planner.check_reach(
                aid, flange, seed=ctrl.obs.arms[aid].joints, grasp_xyz=pos,
                yaw=yaw_deg, pitch=pitch_deg, roll=roll_deg, frame=ref_frame,
            )
        return report

    def validate_waypoints(
        self,
        side: str,
        waypoints_m: Sequence[Any],
        *,
        yaw_deg: Optional[float] = None,
        candidate_yaws_deg: Optional[Sequence[float]] = None,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        quat_wxyz: Optional[Sequence[float]] = None,
        ref_frame: str = "grasp",
    ) -> dict[str, Any]:
        """Screen sequential waypoints over candidate yaw angles for IK and swept clearance."""
        ctrl = self._engine
        yaw_list = list(candidate_yaws_deg) if candidate_yaws_deg is not None else [yaw_deg]
        kin = ctrl.planner.model
        q_start = ctrl.obs.arms[side].joints.copy()
        winner: Optional[dict[str, Any]] = None
        for y_cand in yaw_list:
            q_cur = q_start.copy()
            sum_deg = 0.0
            all_ok = True
            entries: list[dict[str, Any]] = []
            sampled_grasp: list[_np.ndarray] = [kin.grasp_pose_from_flange(kin.fk(side, q_cur)).position.copy()]
            for pt in waypoints_m:
                flange = ctrl.target_flange_pose(pt, yaw=y_cand, pitch=pitch_deg, roll=roll_deg, quaternion=quat_wxyz, frame=ref_frame, arm=side)
                sol, dp, da = ctrl.planner.solve_ik(side, flange, seed=q_cur)
                if sol is None:
                    all_ok = False
                    why, surf_m = ctrl.planner.diagnose_ik_failure(side, flange, q_cur, dp, da)
                    fail_rec: dict[str, Any] = {"reachable": False, "miss_mm": round(dp * 1000.0, 1), "reason": why}
                    if surf_m is not None:
                        fail_rec["surface_margin_mm"] = round(surf_m * 1000.0, 1)
                    entries.append(fail_rec)
                    break
                delta_max = float(_np.max(_np.abs(sol - q_cur)))
                n_seg = max(1, int(_math.ceil(delta_max / 0.05)))
                for seg_idx in range(1, n_seg + 1):
                    q_mid = q_cur + (seg_idx / n_seg) * (sol - q_cur)
                    sampled_grasp.append(kin.grasp_pose_from_flange(kin.fk(side, q_mid)).position.copy())
                inc_deg = float(_math.degrees(_np.linalg.norm(sol - q_cur)))
                sum_deg += inc_deg
                q_cur = sol
                entries.append({"reachable": True, "step_deg": round(inc_deg, 1)})
            cand: dict[str, Any] = {
                "reachable": all_ok, "yaw": y_cand,
                "total_travel_deg": round(sum_deg, 1) if all_ok else None, "waypoints": entries,
            }
            if all_ok:
                hang, rad = ctrl.motion.held_envelope(side)
                sweep = ctrl.world4d.check_swept_path(sampled_grasp, held_hang_m=hang, held_radius_m=rad)
                cand["obstacles_clear"] = sweep["clear"]
                if not sweep["clear"]:
                    cand["obstacle_conflicts"] = sweep["conflicts"]
                    cand["recommended_transit_z"] = sweep["recommended_transit_z"]
            if winner is None or (all_ok and (not winner["reachable"] or cand["total_travel_deg"] < winner["total_travel_deg"])):
                winner = cand
        return winner or {"reachable": False, "waypoints": []}

    def detect_scene_diff(
        self,
        prev_snapshot: Any,
        *,
        view: str = "head",
        diff_thresh: float = 18.0,
        curr_snapshot: Any = None,
    ) -> dict[str, Any]:
        """Measure non-robot RGB changes between ``prev_snapshot`` and current observation."""
        ctrl = self._engine
        obs_cur = ctrl.obs if curr_snapshot is None else curr_snapshot
        cid = str(view)
        if cid not in prev_snapshot.cameras or cid not in obs_cur.cameras:
            raise ValueError(f"camera {cid!r} missing from comparison snapshots")
        arr0 = prev_snapshot.cameras[cid].rgb.astype(_np.float32)
        arr1 = obs_cur.cameras[cid].rgb.astype(_np.float32)
        if arr0.shape != arr1.shape:
            raise ValueError("image dimensions differ across snapshots")
        mad_map = _np.mean(_np.abs(arr1 - arr0), axis=-1)
        mask0 = ctrl.estimator.robot_mask(prev_snapshot, prev_snapshot.cameras[cid])
        mask1 = ctrl.estimator.robot_mask(obs_cur, obs_cur.cameras[cid])
        scene = ~(mask0 | mask1)
        hits = (mad_map >= float(diff_thresh)) & scene
        n_changed = int(_np.count_nonzero(hits))
        info: dict[str, Any] = {
            "status": "ok", "camera": cid, "changed_pixels": n_changed,
            "mean_diff": round(float(mad_map[scene].mean()) if _np.any(scene) else 0.0, 2),
            "moved": bool(n_changed >= 40),
        }
        if n_changed >= 10:
            rows, cols = _np.nonzero(hits)
            info["centroid_pixel"] = [round(float(_np.median(cols)), 1), round(float(_np.median(rows)), 1)]
            info["box_xyxy"] = [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]
        return info

    def unproject_pixel_ray(self, snapshot: Any, view: str, uv_px: Sequence[float]) -> tuple[_np.ndarray, _np.ndarray]:
        """Return ``(origin, unit_dir)`` in world space for native pixel ``[u, v]``."""
        snap = self._engine.obs if snapshot is None else snapshot
        cam = _calibrated_cam(snap, view)
        orig, dirs = multiview.world_rays(cam.intrinsics, cam.extrinsics, _np.array([float(uv_px[0])]), _np.array([float(uv_px[1])]))
        return orig, dirs[0]

    def world_point_to_uv(
        self,
        view: str,
        pos_m: Any,
        snapshot: Any = None,
    ) -> dict[str, Any]:
        """Project a world coordinate into native pixel indices and forward depth."""
        ctrl = self._engine
        snap = snapshot if snapshot is not None else ctrl.obs
        cam = _calibrated_cam(snap, view)
        pt_w = ctrl.memory.resolve_xyz(pos_m)
        uv, depths = multiview.project_world_points(cam.intrinsics, cam.extrinsics, pt_w.reshape(1, 3))
        fh, fw = cam.shape
        pu, pv, pz = float(uv[0, 0]), float(uv[0, 1]), float(depths[0])
        ok_view = bool(_math.isfinite(pz) and pz > 0.02 and 0.0 <= pu < fw and 0.0 <= pv < fh)
        return {
            "status": "projected" if ok_view else "out_of_view",
            "camera": str(view), "pixel": [round(pu, 2), round(pv, 2)],
            "depth_m": round(pz, 4) if _math.isfinite(pz) else None, "in_view": ok_view,
        }

    def intersect_pixels_with_plane(
        self,
        snapshot: Any = None,
        view: Optional[str] = None,
        uv_list: Any = None,
        plane_origin_m: Optional[Sequence[float]] = None,
        plane_nrm: Sequence[float] = (0.0, 0.0, 1.0),
        *,
        z_height_m: Optional[float] = None,
        with_valid_mask: bool = False,
    ) -> Any:
        """Intersect native image pixel rays with an arbitrary plane or calibrated ``z_height_m``."""
        ctrl = self._engine
        snap = ctrl.obs if snapshot is None else snapshot
        cam = _calibrated_cam(snap, "head" if view is None else view)
        uv_arr = _np.asarray(uv_list, dtype=_np.float64)
        was_1d = uv_arr.ndim == 1
        if was_1d:
            uv_arr = uv_arr.reshape(1, 2)
        if uv_arr.ndim != 2 or uv_arr.shape[1] != 2 or uv_arr.size == 0 or not _np.all(_np.isfinite(uv_arr)):
            raise ValueError("uv_list must be finite [u, v] or array of [u, v] rows")

        if plane_origin_m is not None:
            ref_pt = finite_vector(plane_origin_m, 3, "plane_origin_m")
        else:
            z_val = ctrl.support_z if z_height_m is None else float(z_height_m)
            if z_val is None or not _math.isfinite(z_val):
                raise ValueError("plane_origin_m or finite z_height_m is required")
            ref_pt = _np.array([0.0, 0.0, float(z_val)], dtype=_np.float64)

        orig, dirs = multiview.world_rays(cam.intrinsics, cam.extrinsics, uv_arr[:, 0], uv_arr[:, 1])
        hits, mask = multiview.ray_plane_intersect(orig, dirs, ref_pt, plane_nrm)
        if not _np.any(mask):
            raise ValueError("pixel rays fail to intersect plane ahead of camera")
        if with_valid_mask:
            return hits, mask
        return hits[0] if was_1d else hits

    def uv_offset_to_world_shift(
        self,
        view: str,
        src_uv: Sequence[float],
        dst_uv: Sequence[float],
        *,
        z_height_m: Optional[float] = None,
        fixed_depth_m: Optional[float] = None,
        snapshot: Any = None,
    ) -> dict[str, Any]:
        """Convert a 2D pixel shift into a metric world displacement vector."""
        ctrl = self._engine
        snap = ctrl.obs if snapshot is None else snapshot
        cam = _calibrated_cam(snap, view)
        a_uv = [float(src_uv[0]), float(src_uv[1])]
        b_uv = [float(dst_uv[0]), float(dst_uv[1])]
        if fixed_depth_m is not None:
            d_val = float(fixed_depth_m)
            if not (0.02 <= d_val <= 2.5):
                raise ValueError(f"fixed_depth_m outside [0.02, 2.5]: {d_val}")
            world_pts = multiview.unproject_depth_pixels(
                cam.intrinsics, cam.extrinsics,
                _np.array([a_uv[1], b_uv[1]], dtype=_np.float64),
                _np.array([a_uv[0], b_uv[0]], dtype=_np.float64),
                _np.array([d_val, d_val], dtype=_np.float64),
            )
            tag = "constant_depth"
        else:
            z_use = float(z_height_m) if z_height_m is not None else float(ctrl.support_z if ctrl.support_z is not None else 0.0)
            world_pts = self.intersect_pixels_with_plane(snap, str(view), [a_uv, b_uv], z_height_m=z_use)
            tag = f"plane_z({z_use:.4f})"
        diff_w = world_pts[1] - world_pts[0]
        return {
            "status": "ok", "camera": str(view), "mode": tag,
            "pixel_delta": [round(b_uv[0] - a_uv[0], 2), round(b_uv[1] - a_uv[1], 2)],
            "delta_xyz": _fmt_vec(diff_w, 5), "shift_mm": round(float(_np.linalg.norm(diff_w)) * 1000.0, 2),
        }

    def measure_slot_from_uv(
        self,
        snapshot: Any,
        view: str,
        end_uv_pair: Sequence[Sequence[float]],
        z_height_m: float,
    ) -> dict[str, Any]:
        """Compute slot center, span, heading, and perpendicular grasp yaw from two endpoints."""
        if len(end_uv_pair) != 2:
            raise ValueError("need two [u, v] endpoint pixels")
        pts = self.intersect_pixels_with_plane(snapshot, view, end_uv_pair, z_height_m=float(z_height_m))
        delta = pts[1] - pts[0]
        span = float(_np.linalg.norm(delta[:2]))
        if span < 1e-6:
            raise ValueError("slot endpoints project to identical XY position")
        hdg = _fold_deg(_math.degrees(_math.atan2(delta[1], delta[0])))
        return {
            "status": "measured", "center_xyz": _fmt_vec(0.5 * (pts[0] + pts[1])),
            "endpoints_xyz": [_fmt_vec(pts[0]), _fmt_vec(pts[1])],
            "length_m": round(span, 4), "heading_deg": round(hdg, 2),
            "grasp_yaw_deg": round(_fold_deg(hdg + 90.0), 2),
        }

    def closest_point_ray_to_line(
        self,
        snapshot: Any,
        view: str,
        uv_px: Sequence[float],
        line_origin_m: Sequence[float],
        line_dir_vec: Sequence[float],
    ) -> dict[str, Any]:
        """Return the closest point along a known 3D line to a camera pixel ray."""
        orig, ray = self.unproject_pixel_ray(snapshot, view, uv_px)
        anchor = finite_vector(line_origin_m, 3, "line_origin_m")
        u_ax = finite_vector(line_dir_vec, 3, "line_dir_vec")
        mag = _math.sqrt(float(u_ax @ u_ax))
        if mag < 1e-8:
            raise ValueError("line_dir_vec must have positive norm")
        u_ax = u_ax / mag
        b = float(u_ax @ ray)
        denom = 1.0 - b * b
        if denom < 1e-10:
            raise ValueError("pixel ray does not forward-intersect the 3D line")
        w = orig - anchor
        wu, wd = float(w @ u_ax), float(w @ ray)
        s_line = (wu - b * wd) / denom
        t_ray = (b * wu - wd) / denom
        if t_ray <= 0.0:
            raise ValueError("pixel ray does not forward-intersect the 3D line")
        on_line, on_ray = anchor + s_line * u_ax, orig + t_ray * ray
        return {
            "status": "intersected", "xyz": _fmt_vec(on_line),
            "along_axis_m": round(s_line, 4), "ray_gap_m": round(float(_np.linalg.norm(on_line - on_ray)), 5),
        }

    def triangulate_named_points(
        self,
        named_rays: Mapping[str, Sequence[Any]],
        *,
        key_prefix: Optional[str] = None,
    ) -> dict[str, Any]:
        """Batch-triangulate named multi-view landmarks into world coordinates."""
        out: dict[str, Any] = {}
        for label, obs_list in named_rays.items():
            key = f"{key_prefix}_{label}" if key_prefix else None
            out[str(label)] = self._engine.triangulate(obs_list, remember_as=key)
        return {"status": "measured", "features": out}

    def fit_axis_3d(
        self,
        cam_a_seg: tuple[Any, str, Sequence[float], Sequence[float]],
        cam_b_seg: tuple[Any, str, Sequence[float], Sequence[float]],
    ) -> dict[str, Any]:
        """Recover a 3D line segment by intersecting viewing planes from two distinct cameras."""
        def _plane_from_view(spec: tuple[Any, str, Sequence[float], Sequence[float]]) -> tuple[_np.ndarray, _np.ndarray]:
            snap_i, cam_i, px0, px1 = spec
            orig_i, dir0 = self.unproject_pixel_ray(snap_i, cam_i, px0)
            _, dir1 = self.unproject_pixel_ray(snap_i, cam_i, px1)
            norm_v = _np.cross(dir0, dir1)
            n_mag = _math.sqrt(float(norm_v @ norm_v))
            if n_mag < 1e-8:
                raise ValueError(f"{cam_i}: collinear optical ray and endpoints")
            return orig_i, norm_v / n_mag

        org1, nrm1 = _plane_from_view(cam_a_seg)
        org2, nrm2 = _plane_from_view(cam_b_seg)
        axis = _np.cross(nrm1, nrm2)
        a_mag = _math.sqrt(float(axis @ axis))
        if a_mag < 1e-6:
            raise ValueError("viewing planes are nearly parallel; widen camera baseline")
        axis = axis / a_mag
        pivot = _np.linalg.solve(
            _np.vstack([nrm1, nrm2, axis]),
            _np.array([float(_np.dot(nrm1, org1)), float(_np.dot(nrm2, org2)), float(_np.dot(axis, 0.5 * (org1 + org2)))]),
        )
        end_a = _np.asarray(self.closest_point_ray_to_line(cam_a_seg[0], cam_a_seg[1], cam_a_seg[2], pivot, axis)["xyz"], dtype=_np.float64)
        end_b = _np.asarray(self.closest_point_ray_to_line(cam_a_seg[0], cam_a_seg[1], cam_a_seg[3], pivot, axis)["xyz"], dtype=_np.float64)
        span_v = end_b - end_a
        seg_len = _math.sqrt(float(span_v @ span_v))
        if seg_len > 1e-6:
            axis = span_v / seg_len
        self._engine.note_3d_verification()
        return {
            "status": "measured", "point_a_xyz": _fmt_vec(end_a), "point_b_xyz": _fmt_vec(end_b),
            "midpoint_xyz": _fmt_vec(0.5 * (end_a + end_b)), "unit_axis": _fmt_vec(axis, 5),
            "length_m": round(seg_len, 4), "plane_angle_deg": round(_math.degrees(_math.asin(min(1.0, a_mag))), 2),
        }

    def _on_robot(self, snap: Any, cam: Any, u: float, v: float) -> bool:
        return features.pixel_on_robot(self._engine.planner.model, snap, cam, u, v)

    def _store_point(self, snap: Any, pt: _np.ndarray, alias: Optional[str]) -> str:
        ctrl = self._engine
        ctrl.note_3d_verification()
        tag = alias or ctrl.memory.next_id("pt")
        ctrl.memory.remember(tag, pt, kind="point", tick=ctrl.tick, obs_id=snap.obs_id)
        return tag

    def _measure_paired(
        self,
        snap: Any,
        cam1: str,
        uv1: tuple[float, float],
        focal1: float,
        pair: tuple[str, Sequence[float]],
        on_body: bool,
        notes: list[str],
        alias: Optional[str],
    ) -> dict[str, Any]:
        cam2 = str(pair[0])
        if cam2 == cam1:
            raise ValueError("stereo_pair camera must differ from primary view")
        frame2 = _calibrated_cam(snap, cam2)
        uv2 = (float(pair[1][0]), float(pair[1][1]))
        if self._on_robot(snap, frame2, uv2[0], uv2[1]):
            notes.append(f"pair pixel overlaps robot body in {cam2}")
        org1, dir1 = self.unproject_pixel_ray(snap, cam1, uv1)
        org2, dir2 = self.unproject_pixel_ray(snap, cam2, uv2)
        pt, gap, sep_deg = multiview.triangulate_rays([org1, org2], [dir1, dir2])
        scale1 = float(_np.linalg.norm(pt - org1)) / focal1
        scale2 = float(_np.linalg.norm(pt - org2)) / _focal_px(frame2.intrinsics)
        mm_px = 1000.0 * max(scale1, scale2) / max(_math.sin(_math.radians(sep_deg)), 1e-3)
        if gap > 0.008:
            notes.append(f"ray gap {gap * 1000.0:.1f} mm exceeds nominal bound; inspect pixel pair")
        if sep_deg < 12.0:
            notes.append(f"narrow baseline angle ({sep_deg:.1f} deg); depth variance elevated")
        if self._engine.support_z is not None and float(pt[2]) < self._engine.support_z - 0.012:
            notes.append("triangulated point falls beneath calibrated support height")
        return {
            "status": "measured", "source": f"two_view_triangulation({cam1}+{cam2})",
            "ref": self._store_point(snap, pt, alias), "xyz": _fmt_vec(pt),
            "ray_gap_mm": round(gap * 1000.0, 2), "ray_angle_deg": round(sep_deg, 2),
            "mm_per_px": round(mm_px, 2), "on_robot": on_body, "warnings": notes,
        }

    def _measure_on_plane(
        self,
        snap: Any,
        cam1: str,
        uv1: tuple[float, float],
        focal1: float,
        z_plane: float,
        on_body: bool,
        notes: list[str],
        alias: Optional[str],
    ) -> dict[str, Any]:
        orig, ray = self.unproject_pixel_ray(snap, cam1, uv1)
        pts, ok = multiview.ray_plane_intersect(orig, ray.reshape(1, 3), [0.0, 0.0, z_plane], [0.0, 0.0, 1.0])
        if not bool(ok[0]):
            raise ValueError(f"ray from {cam1} [{uv1[0]:.1f}, {uv1[1]:.1f}] misses z={z_plane:.4f}")
        pt = pts[0]
        elev = _math.degrees(_math.asin(min(1.0, abs(float(ray[2])))))
        mm_px = 1000.0 * float(_np.linalg.norm(pt - orig)) / focal1 / max(abs(float(ray[2])), 1e-3)
        if elev < 15.0:
            notes.append(f"shallow ray elevation ({elev:.1f} deg); {mm_px:.1f} mm/px sensitivity")
        if self._engine.support_z is not None and z_plane < self._engine.support_z - 0.008:
            notes.append(f"z={z_plane:.4f} lies below calibrated support plane ({self._engine.support_z:.4f})")
        return {
            "status": "measured", "source": "ray_plane", "ref": self._store_point(snap, pt, alias),
            "xyz": _fmt_vec(pt), "elevation_deg": round(elev, 1), "mm_per_px": round(mm_px, 2),
            "on_robot": on_body, "warnings": notes,
        }

    def backproject_pixel_3d(
        self,
        view: str,
        uv_px: Sequence[float],
        *,
        z_height_m: Optional[float] = None,
        stereo_pair: Optional[tuple[str, Sequence[float]]] = None,
        allow_depth: bool = True,
        save_key: Optional[str] = None,
        snapshot: Any = None,
    ) -> dict[str, Any]:
        """Estimate a 3D world point via stereo pairing, plane intersection, or epipolar/depth fusion."""
        ctrl = self._engine
        snap = ctrl.obs if snapshot is None else snapshot
        cid = str(view)
        cam = _calibrated_cam(snap, cid)
        fh, fw = cam.shape
        pu, pv = float(uv_px[0]), float(uv_px[1])
        if not (0.0 <= pu < fw and 0.0 <= pv < fh):
            raise ValueError(f"pixel [{pu}, {pv}] outside {cid} bounds ({fw}x{fh})")

        on_body = self._on_robot(snap, cam, pu, pv)
        notes = ["pixel overlaps projected robot geometry"] if on_body else []
        f_px = _focal_px(cam.intrinsics)

        if stereo_pair is not None:
            return self._measure_paired(snap, cid, (pu, pv), f_px, stereo_pair, on_body, notes, save_key)
        if z_height_m is not None:
            return self._measure_on_plane(snap, cid, (pu, pv), f_px, float(z_height_m), on_body, notes, save_key)

        z_prior: Optional[float] = None
        d_pt: Optional[_np.ndarray] = None
        d_src = "none"
        if allow_depth:
            try:
                d_map, d_meta = ctrl.estimator.calibrated_scene_depth(snap, cam)
                d_src = str(d_meta.get("scene_source") or "depth")
                ri, ci = int(_np.clip(round(pv), 0, fh - 1)), int(_np.clip(round(pu), 0, fw - 1))
                win = d_map[max(0, ri - 1) : min(fh, ri + 2), max(0, ci - 1) : min(fw, ci + 2)]
                vals = win[_np.isfinite(win) & (win > 0.04) & (win < 2.2)]
                if vals.size:
                    z_prior = float(_np.median(vals))
                    d_pt = multiview.unproject_depth_pixels(
                        cam.intrinsics, cam.extrinsics, _np.array([pv]), _np.array([pu]), _np.array([z_prior])
                    )[0]
            except Exception:
                pass

        best_match: Optional[tuple[float, _np.ndarray, float, str]] = None
        if not on_body:
            for buddy in ctrl.estimator._companion_frames(snap, cam):
                hit = multiview.match_epipolar_pixel(
                    cam, buddy, pu, pv, other_exclude_mask=ctrl.estimator.robot_mask(snap, buddy),
                    prior_depth=z_prior, min_zncc=0.76, min_margin=0.05, max_reproj_err_m=0.005,
                )
                if hit is not None and (best_match is None or hit[2] > best_match[2]):
                    best_match = (hit[0], hit[1], hit[2], buddy.name)

        orig, _ = self.unproject_pixel_ray(snap, cid, (pu, pv))
        if best_match is not None:
            _, pt_st, score, buddy_name = best_match
            reply: dict[str, Any] = {
                "status": "measured", "source": f"jacobian_stereo({cid}+{buddy_name})",
                "xyz": _fmt_vec(pt_st), "zncc": round(float(score), 3), "partner_camera": buddy_name,
                "mm_per_px": round(1000.0 * float(_np.linalg.norm(pt_st - orig)) / f_px, 2),
                "on_robot": on_body, "warnings": notes, "ref": self._store_point(snap, pt_st, save_key),
            }
            if d_pt is not None:
                reply["depth_diff_mm"] = round(float(_np.linalg.norm(pt_st - d_pt)) * 1000.0, 2)
            return reply

        if d_pt is not None:
            notes.append("monocular calibrated depth fallback; supply stereo_pair= or capture a second wrist angle")
            return {
                "status": "measured", "source": f"calibrated_depth({d_src})",
                "ref": self._store_point(snap, d_pt, save_key), "xyz": _fmt_vec(d_pt),
                "mm_per_px": round(1000.0 * float(_np.linalg.norm(d_pt - orig)) / f_px, 2),
                "on_robot": on_body, "warnings": notes,
            }

        raise ValueError(f"depth unresolved at {cid} [{pu:.1f}, {pv:.1f}]; provide z_height_m= or stereo_pair=")
