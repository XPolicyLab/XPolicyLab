"""Projective 3D geometry primitives (ray-plane, multi-view landmark & line-axis triangulation)."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from knowin_agent.backends.base import Observation
from knowin_agent.core.se3 import finite_vector, wrap180
from knowin_agent.perception import geometry as geo
from knowin_agent.perception.self_occlusion import pixel_on_robot
from knowin_agent.perception.stereo import match_epipolar_pixel
from knowin_agent.runtime.engine import RobotRuntime


def build_geometry_ops(rt: RobotRuntime) -> dict[str, Callable[..., Any]]:
    """Build pure projective and 3D line/plane geometry helpers bound to ``rt``."""

    def pixel_ray(observation: Optional[Observation], camera: str, pixel: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(origin_world, unit_direction_world)`` for native pixel ``[u, v]``."""
        obs = rt.obs if observation is None else observation
        frame = obs.cameras[str(camera)]
        if frame.intrinsics is None or frame.extrinsics is None:
            raise ValueError(f"camera {camera!r} lacks calibration")
        u, v = float(pixel[0]), float(pixel[1])
        orig, dirs = geo.world_rays(frame.intrinsics, frame.extrinsics, np.array([u]), np.array([v]))
        return orig, dirs[0]

    def project_world_point(camera: str, xyz: Any, observation: Optional[Observation] = None) -> dict[str, Any]:
        """Project a world 3D point ``xyz`` into native ``[u, v]`` pixel coordinates of ``camera``."""
        obs = rt.obs if observation is None else observation
        frame = obs.cameras[str(camera)]
        if frame.intrinsics is None or frame.extrinsics is None:
            raise ValueError(f"camera {camera!r} lacks calibration")
        pt = rt.memory.resolve_xyz(xyz)
        uv, z = geo.project_world_points(frame.intrinsics, frame.extrinsics, pt.reshape(1, 3))
        h, w = frame.shape
        u, v, depth = float(uv[0, 0]), float(uv[0, 1]), float(z[0])
        in_view = bool(math.isfinite(depth) and depth > 0.02 and 0.0 <= u < w and 0.0 <= v < h)
        return {
            "status": "projected" if in_view else "out_of_view",
            "camera": str(camera),
            "pixel": [round(u, 2), round(v, 2)],
            "depth_m": round(depth, 4) if math.isfinite(depth) else None,
            "in_view": in_view,
        }

    def ray_plane_points(
        observation: Optional[Observation] = None,
        camera: Optional[str] = None,
        pixels: Any = None,
        plane_point: Optional[Sequence[float]] = None,
        plane_normal: Sequence[float] = (0.0, 0.0, 1.0),
        *,
        plane_z: Optional[float] = None,
        return_valid_mask: bool = False,
    ) -> Any:
        """Intersect 1 or N native ``[u, v]`` pixels with an explicit or calibrated world plane.

        Per-pixel validity handling: valid points are preserved even if one edge pixel fails.
        """
        obs = rt.obs if observation is None else observation
        cam = "head" if camera is None else str(camera)
        frame = obs.cameras[cam]
        if frame.intrinsics is None or frame.extrinsics is None:
            raise ValueError(f"camera {cam!r} lacks calibration")
        pts_px = np.asarray(pixels, dtype=np.float64)
        single = pts_px.ndim == 1
        if single:
            pts_px = pts_px.reshape(1, 2)
        if pts_px.ndim != 2 or pts_px.shape[1] != 2 or len(pts_px) == 0 or not np.all(np.isfinite(pts_px)):
            raise ValueError("pixels must be [u, v] or [[u, v], ...] finite coordinates")

        if plane_point is not None:
            p0 = finite_vector(plane_point, 3, "plane_point")
        else:
            z_val = rt.support_z if plane_z is None else float(plane_z)
            if z_val is None or not math.isfinite(z_val):
                raise ValueError("supply plane_point or plane_z")
            p0 = np.array([0.0, 0.0, float(z_val)], dtype=np.float64)

        orig, dirs = geo.world_rays(frame.intrinsics, frame.extrinsics, pts_px[:, 0], pts_px[:, 1])
        pts_w, valid = geo.ray_plane_intersect(orig, dirs, p0, plane_normal)
        if not np.any(valid):
            raise ValueError("ray-plane intersection lies behind the camera or parallel to the plane")
        if return_valid_mask:
            return pts_w, valid
        if single:
            return pts_w[0]
        return pts_w

    def slot_from_pixels(
        observation: Optional[Observation],
        camera: str,
        endpoint_pixels: Sequence[Sequence[float]],
        surface_z: float,
    ) -> dict[str, Any]:
        """Measure a linear opening's center, directed heading, and length from its two endpoints on ``surface_z``."""
        if len(endpoint_pixels) != 2:
            raise ValueError("endpoint_pixels must contain exactly 2 [u, v] points")
        pts = ray_plane_points(observation, camera, endpoint_pixels, plane_z=float(surface_z))
        p0, p1 = pts[0], pts[1]
        vec = p1 - p0
        length = float(np.linalg.norm(vec[:2]))
        if length < 1e-6:
            raise ValueError("slot endpoints coincide")
        center = 0.5 * (p0 + p1)
        heading_deg = wrap180(math.degrees(math.atan2(vec[1], vec[0])))
        return {
            "status": "measured",
            "center_xyz": [round(float(v), 4) for v in center],
            "endpoints_xyz": [[round(float(v), 4) for v in p0], [round(float(v), 4) for v in p1]],
            "length_m": round(length, 4),
            "heading_deg": round(heading_deg, 2),
            "grasp_yaw_deg": round(wrap180(heading_deg + 90.0), 2),
        }

    def endpoint_on_line_ray(
        observation: Optional[Observation],
        camera: str,
        pixel: Sequence[float],
        line_anchor_xyz: Sequence[float],
        line_unit_axis: Sequence[float],
    ) -> dict[str, Any]:
        """Intersect a camera pixel ray with a known 3D line ``anchor + s * axis`` (closest approach)."""
        orig, ray = pixel_ray(observation, camera, pixel)
        anchor = finite_vector(line_anchor_xyz, 3, "line_anchor_xyz")
        axis = finite_vector(line_unit_axis, 3, "line_unit_axis")
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < 1e-8:
            raise ValueError("line_unit_axis must be non-zero")
        axis = axis / axis_norm
        mat = np.column_stack([axis, -ray])
        sol, _, rank, _ = np.linalg.lstsq(mat, orig - anchor, rcond=None)
        if rank < 2 or float(sol[1]) <= 0.0:
            raise ValueError("camera ray is parallel to or behind the 3D line")
        s_line, t_ray = float(sol[0]), float(sol[1])
        p_line = anchor + s_line * axis
        p_ray = orig + t_ray * ray
        gap = float(np.linalg.norm(p_line - p_ray))
        return {
            "status": "intersected",
            "xyz": [round(float(v), 4) for v in p_line],
            "along_axis_m": round(s_line, 4),
            "ray_gap_m": round(gap, 5),
        }

    def triangulate_landmarks(
        features: Mapping[str, Sequence[Any]],
        *,
        remember_prefix: Optional[str] = None,
    ) -> dict[str, Any]:
        """Batch-triangulate named 3D landmarks from multi-view ``(camera, [u, v])`` entries."""
        out: dict[str, Any] = {}
        for name, views in features.items():
            ref = f"{remember_prefix}_{name}" if remember_prefix else None
            out[str(name)] = rt.triangulate(views, remember_as=ref)
        return {"status": "measured", "features": out}

    def triangulate_line_axis(
        view1_endpoints: tuple[Any, str, Sequence[float], Sequence[float]],
        view2_endpoints: tuple[Any, str, Sequence[float], Sequence[float]],
    ) -> dict[str, Any]:
        """Reconstruct a smooth 3D rod/shaft axis by intersecting the two viewing planes of its centerline."""
        def _plane_from_view(item: tuple[Any, str, Sequence[float], Sequence[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            obs_i, cam_i, px_a, px_b = item
            o, ra = pixel_ray(obs_i, cam_i, px_a)
            _, rb = pixel_ray(obs_i, cam_i, px_b)
            n = np.cross(ra, rb)
            nn = float(np.linalg.norm(n))
            if nn < 1e-8:
                raise ValueError(f"{cam_i}: endpoints are collinear with camera center")
            return o, n / nn, ra, rb

        o1, n1, ra1, rb1 = _plane_from_view(view1_endpoints)
        o2, n2, ra2, rb2 = _plane_from_view(view2_endpoints)
        axis = np.cross(n1, n2)
        an = float(np.linalg.norm(axis))
        if an < 1e-6:
            raise ValueError("viewing planes are nearly coplanar; choose views with distinct elevation/azimuth")
        axis = axis / an

        # Point on intersection line solving n1.p = n1.o1, n2.p = n2.o2, axis.p = axis.(0.5*(o1+o2))
        a_mat = np.vstack([n1, n2, axis])
        b_vec = np.array([float(np.dot(n1, o1)), float(np.dot(n2, o2)), float(np.dot(axis, 0.5 * (o1 + o2)))])
        anchor = np.linalg.solve(a_mat, b_vec)

        # Intersect endpoint rays from view 1 onto the reconstructed 3D axis.
        p_a = endpoint_on_line_ray(view1_endpoints[0], view1_endpoints[1], view1_endpoints[2], anchor, axis)
        p_b = endpoint_on_line_ray(view1_endpoints[0], view1_endpoints[1], view1_endpoints[3], anchor, axis)
        pa = np.asarray(p_a["xyz"], dtype=np.float64)
        pb = np.asarray(p_b["xyz"], dtype=np.float64)
        span = pb - pa
        length = float(np.linalg.norm(span))
        if length > 1e-6:
            axis = span / length
        rt.note_3d_verification()
        return {
            "status": "measured",
            "point_a_xyz": [round(float(v), 4) for v in pa],
            "point_b_xyz": [round(float(v), 4) for v in pb],
            "midpoint_xyz": [round(float(v), 4) for v in 0.5 * (pa + pb)],
            "unit_axis": [round(float(v), 5) for v in axis],
            "length_m": round(length, 4),
            "plane_angle_deg": round(math.degrees(math.asin(min(1.0, an))), 2),
        }

    def measure_point_3d(
        camera: str,
        pixel: Sequence[float],
        *,
        z: Optional[float] = None,
        pair: Optional[tuple[str, Sequence[float]]] = None,
        use_depth: bool = True,
        remember_as: Optional[str] = None,
        observation: Optional[Observation] = None,
    ) -> dict[str, Any]:
        """Measure the 3D world point under native pixel ``[u, v]`` of ``camera`` (0 action ticks).

        Supports three calibrated modes:
        1. ``pair=(cam2, [u2, v2])``: exact two-ray triangulation with gap/angle/mm-per-px telemetry.
        2. ``z=<float>``: horizontal ray-plane intersection with grazing-angle sensitivity warning.
        3. Automatic surface mode: calibrated Jacobian-warped multi-view stereo (guided by calibrated
           depth prior and filtered by URDF self-occlusion mask), cleanly falling back to calibrated
           monocular depth on textureless surfaces.
        """
        obs = rt.obs if observation is None else observation
        cam = str(camera)
        if cam not in obs.cameras:
            raise ValueError(f"unknown camera {cam!r}")
        frame = obs.cameras[cam]
        if frame.intrinsics is None or frame.extrinsics is None:
            raise ValueError(f"camera {cam!r} lacks calibration")
        h, w = frame.shape
        u, v = float(pixel[0]), float(pixel[1])
        if not (0.0 <= u < w and 0.0 <= v < h):
            raise ValueError(f"pixel [{u}, {v}] outside {cam} bounds ({w}x{h})")

        on_rob = pixel_on_robot(rt.planner.model, obs, frame, u, v)
        warnings: list[str] = []
        if on_rob:
            warnings.append("pixel lies on projected robot arm/gripper")

        k1 = np.asarray(frame.intrinsics, dtype=np.float64)
        f_px = 0.5 * (float(k1[0, 0]) + float(k1[1, 1]))

        # Mode 1: explicit two-camera pixel correspondence triangulation.
        if pair is not None:
            cam2, px2 = str(pair[0]), pair[1]
            if cam2 == cam or cam2 not in obs.cameras:
                raise ValueError(f"pair camera must be a different valid camera, got {cam2!r}")
            f2 = obs.cameras[cam2]
            if f2.intrinsics is None or f2.extrinsics is None:
                raise ValueError(f"camera {cam2!r} lacks calibration")
            u2, v2 = float(px2[0]), float(px2[1])
            if pixel_on_robot(rt.planner.model, obs, f2, u2, v2):
                warnings.append(f"pair pixel lies on robot body in {cam2}")
            o1, d1 = pixel_ray(obs, cam, (u, v))
            o2, d2 = pixel_ray(obs, cam2, (u2, v2))
            pt, gap, ang = geo.triangulate_rays([o1, o2], [d1, d2])
            k2 = np.asarray(f2.intrinsics, dtype=np.float64)
            f2_px = 0.5 * (float(k2[0, 0]) + float(k2[1, 1]))
            r1 = float(np.linalg.norm(pt - o1)) / f_px
            r2 = float(np.linalg.norm(pt - o2)) / f2_px
            mm_per_px = 1000.0 * max(r1, r2) / max(math.sin(math.radians(ang)), 1e-3)
            if gap > 0.008:
                warnings.append(f"large ray gap ({gap * 1000.0:.1f} mm); check pixel correspondence")
            if ang < 12.0:
                warnings.append(f"narrow triangulation angle ({ang:.1f} deg); depth uncertain")
            if rt.support_z is not None and float(pt[2]) < rt.support_z - 0.012:
                warnings.append("triangulated point lies below calibrated support surface")
            rt.note_3d_verification()
            ref = remember_as or rt.memory.next_id("pt")
            rt.memory.remember(ref, pt, kind="point", tick=rt.tick, obs_id=obs.obs_id)
            return {
                "status": "measured",
                "source": f"two_view_triangulation({cam}+{cam2})",
                "ref": ref,
                "xyz": [round(float(val), 4) for val in pt],
                "ray_gap_mm": round(gap * 1000.0, 2),
                "ray_angle_deg": round(ang, 2),
                "mm_per_px": round(mm_per_px, 2),
                "on_robot": on_rob,
                "warnings": warnings,
            }

        # Mode 2: horizontal plane intersection at explicit height z.
        if z is not None:
            z_val = float(z)
            orig, d = pixel_ray(obs, cam, (u, v))
            pts, valid = geo.ray_plane_intersect(orig, d.reshape(1, 3), [0.0, 0.0, z_val], [0.0, 0.0, 1.0])
            if not bool(valid[0]):
                raise ValueError(f"ray from {cam} [{u:.1f}, {v:.1f}] does not hit z={z_val:.4f} in front of camera")
            pt = pts[0]
            elev_deg = math.degrees(math.asin(min(1.0, abs(float(d[2])))))
            dist = float(np.linalg.norm(pt - orig))
            mm_per_px = 1000.0 * dist / f_px / max(abs(float(d[2])), 1e-3)
            if elev_deg < 15.0:
                warnings.append(f"grazing ray elevation ({elev_deg:.1f} deg); {mm_per_px:.1f} mm/px sensitivity")
            if rt.support_z is not None and z_val < rt.support_z - 0.008:
                warnings.append(f"z={z_val:.4f} is below calibrated support plane ({rt.support_z:.4f})")
            rt.note_3d_verification()
            ref = remember_as or rt.memory.next_id("pt")
            rt.memory.remember(ref, pt, kind="point", tick=rt.tick, obs_id=obs.obs_id)
            return {
                "status": "measured",
                "source": "ray_plane",
                "ref": ref,
                "xyz": [round(float(val), 4) for val in pt],
                "elevation_deg": round(elev_deg, 1),
                "mm_per_px": round(mm_per_px, 2),
                "on_robot": on_rob,
                "warnings": warnings,
            }

        # Mode 3: calibrated Jacobian-warped multi-view stereo with optional MoGe-3 search prior.
        prior_z: Optional[float] = None
        depth_xyz: Optional[np.ndarray] = None
        depth_source_tag = "none"
        if use_depth:
            try:
                dmap, dmeta = rt.perceiver.calibrated_scene_depth(obs, frame)
                depth_source_tag = str(dmeta.get("scene_source") or "depth")
                ri = int(np.clip(round(v), 0, h - 1))
                ci = int(np.clip(round(u), 0, w - 1))
                r0, r1 = max(0, ri - 1), min(h, ri + 2)
                c0, c1 = max(0, ci - 1), min(w, ci + 2)
                patch_z = dmap[r0:r1, c0:c1]
                good_z = patch_z[np.isfinite(patch_z) & (patch_z > 0.04) & (patch_z < 2.2)]
                if len(good_z) > 0:
                    prior_z = float(np.median(good_z))
                    depth_xyz = geo.unproject_depth_pixels(
                        frame.intrinsics, frame.extrinsics, np.array([v]), np.array([u]), np.array([prior_z])
                    )[0]
            except Exception:
                pass

        best_stereo: Optional[tuple[float, np.ndarray, float, str]] = None
        if not on_rob:
            comps = rt.perceiver._companion_frames(obs, frame)
            for comp in comps:
                comp_ex = rt.perceiver.robot_mask(obs, comp)
                m = match_epipolar_pixel(
                    frame,
                    comp,
                    u,
                    v,
                    other_exclude_mask=comp_ex,
                    prior_depth=prior_z,
                    min_zncc=0.76,
                    min_margin=0.05,
                    max_reproj_err_m=0.005,
                )
                if m is not None and (best_stereo is None or m[2] > best_stereo[2]):
                    best_stereo = (m[0], m[1], m[2], comp.name)

        if best_stereo is not None:
            z_st, pt_st, zncc_sc, partner = best_stereo
            orig, _ = pixel_ray(obs, cam, (u, v))
            dist = float(np.linalg.norm(pt_st - orig))
            out: dict[str, Any] = {
                "status": "measured",
                "source": f"jacobian_stereo({cam}+{partner})",
                "xyz": [round(float(val), 4) for val in pt_st],
                "zncc": round(float(zncc_sc), 3),
                "partner_camera": partner,
                "mm_per_px": round(1000.0 * dist / f_px, 2),
                "on_robot": on_rob,
                "warnings": warnings,
            }
            if depth_xyz is not None:
                out["depth_diff_mm"] = round(float(np.linalg.norm(pt_st - depth_xyz)) * 1000.0, 2)
            rt.note_3d_verification()
            ref = remember_as or rt.memory.next_id("pt")
            rt.memory.remember(ref, pt_st, kind="point", tick=rt.tick, obs_id=obs.obs_id)
            out["ref"] = ref
            return out

        if depth_xyz is not None:
            orig, _ = pixel_ray(obs, cam, (u, v))
            dist = float(np.linalg.norm(depth_xyz - orig))
            warnings.append("textureless_or_single_view: fell back to calibrated monocular depth; supply pair= or move wrist camera for precision")
            rt.note_3d_verification()
            ref = remember_as or rt.memory.next_id("pt")
            rt.memory.remember(ref, depth_xyz, kind="point", tick=rt.tick, obs_id=obs.obs_id)
            return {
                "status": "measured",
                "source": f"calibrated_depth({depth_source_tag})",
                "ref": ref,
                "xyz": [round(float(val), 4) for val in depth_xyz],
                "mm_per_px": round(1000.0 * dist / f_px, 2),
                "on_robot": on_rob,
                "warnings": warnings,
            }

        raise ValueError(f"could not determine 3D surface depth at {cam} [{u:.1f}, {v:.1f}]; supply z= or pair=")

    def pixel_shift_to_world_delta(
        camera: str,
        from_pixel: Sequence[float],
        to_pixel: Sequence[float],
        *,
        plane_z: Optional[float] = None,
        depth_m: Optional[float] = None,
        observation: Optional[Observation] = None,
    ) -> dict[str, Any]:
        """Convert an observed 2D visual offset ``from_pixel -> to_pixel`` in ``camera`` into a 3D world shift (0 ticks).

        Enables sub-millimeter eye-in-hand or head-camera visual servoing (e.g. aligning a held tip,
        peg, or spout directly onto an observed opening pixel). Uses exact ray-plane intersection
        when ``plane_z`` is given (or calibrated support plane), or optical depth scaling when
        ``depth_m`` is specified.
        """
        obs = rt.obs if observation is None else observation
        cam = str(camera)
        if cam not in obs.cameras:
            raise ValueError(f"unknown camera {cam!r}")
        frame = obs.cameras[cam]
        if frame.intrinsics is None or frame.extrinsics is None:
            raise ValueError(f"camera {cam!r} lacks calibration")
        p_from = [float(from_pixel[0]), float(from_pixel[1])]
        p_to = [float(to_pixel[0]), float(to_pixel[1])]

        if depth_m is not None:
            d_val = float(depth_m)
            if not (0.02 <= d_val <= 2.5):
                raise ValueError(f"depth_m must be in [0.02, 2.5], got {d_val}")
            pts = geo.unproject_depth_pixels(
                frame.intrinsics,
                frame.extrinsics,
                np.array([p_from[1], p_to[1]], dtype=np.float64),
                np.array([p_from[0], p_to[0]], dtype=np.float64),
                np.array([d_val, d_val], dtype=np.float64),
            )
            delta = pts[1] - pts[0]
            mode = "constant_depth"
        else:
            z_use = float(plane_z) if plane_z is not None else float(rt.support_z if rt.support_z is not None else 0.0)
            pts = ray_plane_points(obs, cam, [p_from, p_to], plane_z=z_use)
            delta = pts[1] - pts[0]
            mode = f"plane_z({z_use:.4f})"

        return {
            "status": "ok",
            "camera": cam,
            "mode": mode,
            "pixel_delta": [round(p_to[0] - p_from[0], 2), round(p_to[1] - p_from[1], 2)],
            "delta_xyz": [round(float(v), 5) for v in delta],
            "shift_mm": round(float(np.linalg.norm(delta)) * 1000.0, 2),
        }

    def scene_change_report(
        obs_before: Observation,
        *,
        camera: str = "head",
        threshold: float = 18.0,
        observation: Optional[Observation] = None,
    ) -> dict[str, Any]:
        """Pure-RGB change report between ``obs_before`` and current observation for programmatic effect verification (0 ticks)."""
        obs_now = rt.obs if observation is None else observation
        cam = str(camera)
        if cam not in obs_before.cameras or cam not in obs_now.cameras:
            raise ValueError(f"camera {cam!r} missing from one of the observations")
        rgb0 = obs_before.cameras[cam].rgb.astype(np.float32)
        rgb1 = obs_now.cameras[cam].rgb.astype(np.float32)
        if rgb0.shape != rgb1.shape:
            raise ValueError("camera frame shapes differ")
        diff = np.mean(np.abs(rgb1 - rgb0), axis=-1)
        # Exclude robot links from both observations so arm motion itself is not mistaken for object change.
        r0 = rt.perceiver.robot_mask(obs_before, obs_before.cameras[cam])
        r1 = rt.perceiver.robot_mask(obs_now, obs_now.cameras[cam])
        valid = ~(r0 | r1)
        changed = (diff >= float(threshold)) & valid
        cnt = int(np.count_nonzero(changed))
        out: dict[str, Any] = {
            "status": "ok",
            "camera": cam,
            "changed_pixels": cnt,
            "mean_diff": round(float(diff[valid].mean()) if np.any(valid) else 0.0, 2),
            "moved": bool(cnt >= 40),
        }
        if cnt >= 10:
            ys, xs = np.nonzero(changed)
            out["centroid_pixel"] = [round(float(np.median(xs)), 1), round(float(np.median(ys)), 1)]
            out["box_xyxy"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        return out

    return {
        "pixel_ray": pixel_ray,
        "project_world_point": project_world_point,
        "measure_point_3d": measure_point_3d,
        "pixel_shift_to_world_delta": pixel_shift_to_world_delta,
        "scene_change_report": scene_change_report,
        "ray_plane_points": ray_plane_points,
        "slot_from_pixels": slot_from_pixels,
        "endpoint_on_line_ray": endpoint_on_line_ray,
        "triangulate_landmarks": triangulate_landmarks,
        "triangulate_line_axis": triangulate_line_axis,
    }
