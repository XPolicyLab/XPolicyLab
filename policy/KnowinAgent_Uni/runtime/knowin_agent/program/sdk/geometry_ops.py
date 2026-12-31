"""Projective 3D geometry primitives (ray-plane, multi-view landmark & line-axis triangulation)."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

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

    def project_world_point(
        camera: str,
        xyz: Any,
        observation: Optional[Observation] = None,
        *,
        obs: Optional[Observation] = None,
    ) -> dict[str, Any]:
        """Project a world 3D point ``xyz`` into native ``[u, v]`` pixel coordinates of ``camera``."""
        use_obs = obs if obs is not None else (rt.obs if observation is None else observation)
        frame = use_obs.cameras[str(camera)]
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

    def _rgb_to_perceptual_lab(rgb: np.ndarray) -> np.ndarray:
        """Fast vectorized sRGB uint8 -> CIE L*a*b*-scaled float32 (zero OpenCV dependency)."""
        arr = np.asarray(rgb[..., :3], dtype=np.float32) / 255.0
        lin = np.where(arr > 0.04045, np.power((arr + 0.055) / 1.055, 2.4), arr / 12.92)
        x = (0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]) / 0.95047
        y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
        z = (0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]) / 1.08883

        def _f(t: np.ndarray) -> np.ndarray:
            return np.where(t > 0.008856, np.cbrt(np.maximum(t, 0.0)), 7.787 * t + 16.0 / 116.0)

        fx, fy, fz = _f(x), _f(y), _f(z)
        l_ch = 116.0 * fy - 16.0
        a_ch = 500.0 * (fx - fy)
        b_ch = 200.0 * (fy - fz)
        return np.stack([l_ch, a_ch, b_ch], axis=-1)

    def _connected_component_from_seed(mask: np.ndarray, sv: int, su: int) -> np.ndarray:
        """Extract 4-connected boolean component containing ``(sv, su)`` in pure Python/NumPy."""
        h, w = mask.shape
        comp = np.zeros((h, w), dtype=bool)
        if not mask[sv, su]:
            return comp
        comp[sv, su] = True
        q: deque[tuple[int, int]] = deque([(sv, su)])
        while q:
            r, c = q.popleft()
            if r > 0 and mask[r - 1, c] and not comp[r - 1, c]:
                comp[r - 1, c] = True
                q.append((r - 1, c))
            if r + 1 < h and mask[r + 1, c] and not comp[r + 1, c]:
                comp[r + 1, c] = True
                q.append((r + 1, c))
            if c > 0 and mask[r, c - 1] and not comp[r, c - 1]:
                comp[r, c - 1] = True
                q.append((r, c - 1))
            if c + 1 < w and mask[r, c + 1] and not comp[r, c + 1]:
                comp[r, c + 1] = True
                q.append((r, c + 1))
        return comp

    def measure_region(
        camera: str,
        seed_pixel: Optional[Sequence[float]] = None,
        *,
        box_xyxy: Optional[Sequence[float]] = None,
        tol: float = 22.0,
        exclude_robot: bool = False,
        annotate: bool = False,
        observation: Optional[Observation] = None,
    ) -> dict[str, Any]:
        """Fast zero-API subpixel color-region & principal-axis measurement in ``camera`` (0 ticks).

        Use ``seed_pixel=[u, v]`` (with optional ``box_xyxy=[x0, y0, x1, y1]``) to extract a connected
        uniformly-colored region or held working point,
        or supply ``box_xyxy`` alone to segment the dominant foreground region inside the box against
        its surrounding border. Combine ``measure_region('head', ...)`` + ``measure_region('right_wrist', ...)``
        with ``triangulate(...)`` for sub-millimeter 3D localization of elevated or held features.
        """
        obs = rt.obs if observation is None else observation
        cam = str(camera)
        if cam not in obs.cameras:
            raise ValueError(f"unknown camera {cam!r}")
        frame = obs.cameras[cam]
        rgb = frame.rgb
        h, w = rgb.shape[:2]
        if seed_pixel is None and box_xyxy is None:
            raise ValueError("measure_region requires seed_pixel=[u, v] and/or box_xyxy=[x0, y0, x1, y1]")

        if box_xyxy is not None:
            x0 = int(np.clip(round(float(box_xyxy[0])), 0, w - 2))
            y0 = int(np.clip(round(float(box_xyxy[1])), 0, h - 2))
            x1 = int(np.clip(round(float(box_xyxy[2])), x0 + 2, w))
            y1 = int(np.clip(round(float(box_xyxy[3])), y0 + 2, h))
        else:
            x0, y0, x1, y1 = 0, 0, w, h

        # Compute Lab only on a padded ROI window for <5 ms runtime.
        pad = 16
        wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
        wx1, wy1 = min(w, x1 + pad), min(h, y1 + pad)
        lab_win = _rgb_to_perceptual_lab(rgb[wy0:wy1, wx0:wx1])
        wh, ww = lab_win.shape[:2]

        allowed = np.zeros((wh, ww), dtype=bool)
        allowed[y0 - wy0 : y1 - wy0, x0 - wx0 : x1 - wx0] = True
        if exclude_robot:
            rmask = rt.perceiver.robot_mask(obs, frame)[wy0:wy1, wx0:wx1]
            allowed &= ~rmask

        if seed_pixel is not None:
            u0 = int(round(float(seed_pixel[0])))
            v0 = int(round(float(seed_pixel[1])))
            if not (x0 <= u0 < x1 and y0 <= v0 < y1):
                raise ValueError(f"seed_pixel [{u0}, {v0}] must lie inside region bounds [{x0}, {y0}, {x1}, {y1}]")
            lu, lv = u0 - wx0, v0 - wy0
            # Snap within 3 px to lowest local color gradient so edge clicks still land cleanly inside the feature.
            gx = np.zeros((wh, ww), dtype=np.float32)
            gy = np.zeros((wh, ww), dtype=np.float32)
            gx[:, 1:-1] = np.linalg.norm(lab_win[:, 2:] - lab_win[:, :-2], axis=-1) * 0.5
            gy[1:-1, :] = np.linalg.norm(lab_win[2:, :] - lab_win[:-2, :], axis=-1) * 0.5
            grad = np.hypot(gx, gy)
            best_pt = (lv, lu)
            best_g = float("inf")
            for dv in range(-3, 4):
                for du in range(-3, 4):
                    if dv * dv + du * du > 9:
                        continue
                    rv, cu = lv + dv, lu + du
                    if 0 <= rv < wh and 0 <= cu < ww and allowed[rv, cu] and float(grad[rv, cu]) < best_g:
                        best_g = float(grad[rv, cu])
                        best_pt = (rv, cu)
            sv_l, su_l = best_pt
            patch = lab_win[max(0, sv_l - 1) : min(wh, sv_l + 2), max(0, su_l - 1) : min(ww, su_l + 2)].reshape(-1, 3)
            ref_lab = np.median(patch, axis=0)
            diff = lab_win - ref_lab
            # Weight lightness at 0.45 so specular highlights/shading on curved balls or cylinders do not split the mask.
            dist = np.sqrt((0.45 * diff[..., 0]) ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2)
            cand = allowed & (dist <= max(3.0, float(tol)))
            comp_win = _connected_component_from_seed(cand, sv_l, su_l)
        else:
            # Foreground inside box_xyxy vs surrounding ring background color distribution.
            ring = np.ones((wh, ww), dtype=bool)
            ring[y0 - wy0 : y1 - wy0, x0 - wx0 : x1 - wx0] = False
            if not np.any(ring):
                ring[:2, :] = ring[-2:, :] = ring[:, :2] = ring[:, -2:] = True
            bg_pixels = lab_win[ring]
            bg_med = np.median(bg_pixels, axis=0)
            diff_bg = lab_win - bg_med
            dist_bg = np.sqrt((0.45 * diff_bg[..., 0]) ** 2 + diff_bg[..., 1] ** 2 + diff_bg[..., 2] ** 2)
            fg_cand = allowed & (dist_bg >= max(8.0, float(tol) * 0.75))
            if not np.any(fg_cand):
                return {"status": "not_found", "ok": False, "camera": cam, "reason": "no foreground separated from background in box"}
            # Pick largest connected foreground component weighted toward box center.
            visited = np.zeros((wh, ww), dtype=bool)
            cx_l, cy_l = 0.5 * ((x0 - wx0) + (x1 - wx0)), 0.5 * ((y0 - wy0) + (y1 - wy0))
            best_comp = None
            best_score = -1.0
            ys_fg, xs_fg = np.nonzero(fg_cand)
            for rv, cu in zip(ys_fg.tolist(), xs_fg.tolist()):
                if visited[rv, cu]:
                    continue
                c_mask = _connected_component_from_seed(fg_cand, rv, cu)
                visited |= c_mask
                area = int(c_mask.sum())
                if area < 4:
                    continue
                cy_c, cx_c = np.nonzero(c_mask)
                d_center = math.hypot(float(cx_c.mean()) - cx_l, float(cy_c.mean()) - cy_l)
                sc = area / (1.0 + d_center / max(8.0, 0.25 * max(x1 - x0, y1 - y0)))
                if sc > best_score:
                    best_score = sc
                    best_comp = c_mask
            comp_win = best_comp if best_comp is not None else np.zeros((wh, ww), dtype=bool)

        area_px = int(comp_win.sum())
        if area_px < 3:
            return {"status": "not_found", "ok": False, "camera": cam, "reason": "region too small or empty at seed/box"}

        ys_w, xs_w = np.nonzero(comp_win)
        xs = xs_w.astype(np.float64) + float(wx0)
        ys = ys_w.astype(np.float64) + float(wy0)
        cu = float(xs.mean())
        cv = float(ys.mean())
        pts = np.column_stack([xs - cu, ys - cv])
        if len(pts) >= 2:
            _, vecs = np.linalg.eigh((pts.T @ pts) / float(len(pts)))
            major, minor = vecs[:, 1], vecs[:, 0]
            if major[0] < 0.0 or (major[0] == 0.0 and major[1] < 0.0):
                major = -major
            if major[0] * minor[1] - major[1] * minor[0] < 0.0:
                minor = -minor
        else:
            major, minor = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        along = pts @ major
        across = pts @ minor

        def _end_px(proj: np.ndarray, high: bool) -> list[float]:
            k = max(1, min(15, int(math.ceil(0.03 * len(proj)))))
            idx = np.argpartition(proj, len(proj) - k)[-k:] if high else np.argpartition(proj, k - 1)[:k]
            return [round(float(np.median(xs[idx])), 2), round(float(np.median(ys[idx])), 2)]

        top_i, bot_i = int(np.argmin(ys)), int(np.argmax(ys))
        left_i, right_i = int(np.argmin(xs)), int(np.argmax(xs))
        mean_rgb = [int(round(float(v))) for v in rgb[wy0:wy1, wx0:wx1][comp_win].mean(axis=0)]
        res_out: dict[str, Any] = {
            "status": "measured",
            "ok": True,
            "camera": cam,
            "centroid_pixel": [round(cu, 2), round(cv, 2)],
            "box_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "area_px": area_px,
            "axis_deg": round(float(math.degrees(math.atan2(float(major[1]), float(major[0]))) % 180.0), 1),
            "length_px": round(float(np.ptp(along)) + 1.0, 1),
            "width_px": round(float(np.ptp(across)) + 1.0, 1),
            "extremes_pixel": {
                "top": [round(float(xs[top_i]), 1), round(float(ys[top_i]), 1)],
                "bottom": [round(float(xs[bot_i]), 1), round(float(ys[bot_i]), 1)],
                "left": [round(float(xs[left_i]), 1), round(float(ys[left_i]), 1)],
                "right": [round(float(xs[right_i]), 1), round(float(ys[right_i]), 1)],
                "major_ends": [_end_px(along, False), _end_px(along, True)],
                "minor_ends": [_end_px(across, False), _end_px(across, True)],
            },
            "touches_border": bool(xs.min() <= x0 or ys.min() <= y0 or xs.max() >= x1 - 1 or ys.max() >= y1 - 1),
            "mean_rgb": mean_rgb,
        }
        if annotate:
            tinted = rgb.copy()
            win_view = tinted[wy0:wy1, wx0:wx1]
            win_view[comp_win] = (0.5 * win_view[comp_win] + 0.5 * np.array([255, 40, 255])).astype(np.uint8)
            im = Image.fromarray(tinted)
            dr = ImageDraw.Draw(im)
            dr.line([(cu - 7, cv), (cu + 7, cv)], fill=(60, 255, 90), width=2)
            dr.line([(cu, cv - 7), (cu, cv + 7)], fill=(60, 255, 90), width=2)
            bx0, by0, bx1, by1 = res_out["box_xyxy"]
            dr.rectangle([bx0, by0, bx1, by1], outline=(255, 220, 60), width=2)
            rt._save_diagnostic_image(f"region_{cam}", im)
        return res_out

    def _projection_jacobian(obs: Observation, camera: str, world_pt: np.ndarray, eps_m: float = 1e-4) -> np.ndarray:
        """2x3 local pixels/meter projection Jacobian at ``world_pt``."""
        frame = obs.cameras[str(camera)]
        if frame.intrinsics is None or frame.extrinsics is None:
            raise ValueError(f"camera {camera!r} lacks calibration")
        cols: list[np.ndarray] = []
        for ax in np.eye(3, dtype=np.float64):
            pts = np.vstack([world_pt + eps_m * ax, world_pt - eps_m * ax])
            uv, zs = geo.project_world_points(frame.intrinsics, frame.extrinsics, pts)
            if not (np.all(np.isfinite(uv)) and np.all(zs > 0.01)):
                raise ValueError(f"world_ref projects behind or invalid in camera {camera!r}")
            cols.append((uv[0] - uv[1]) / (2.0 * eps_m))
        return np.column_stack(cols)

    def visual_servo_shift(
        matches: Sequence[Any],
        world_ref: Any,
        *,
        plane_normal: Optional[Sequence[float]] = None,
        gain: float = 1.0,
        max_step_m: float = 0.08,
        observation: Optional[Observation] = None,
    ) -> dict[str, Any]:
        """Closed-loop 3D world correction from observed 2D pixel error in 1 or 2+ cameras (0 ticks).

        - Single view ``('head', uv_current, uv_goal)``: solves the exact planar world shift on the
          plane through ``world_ref`` with normal ``plane_normal`` (default horizontal ``[0, 0, 1]``).
        - Multi-view ``[('head', uv_cur_h, uv_goal_h), ('right_wrist', uv_cur_w, uv_goal_w)]``:
          solves full 3D ``[dx, dy, dz]`` via damped least squares over stacked 2x3 camera Jacobians
          with zero plane assumption — ideal for aligning an elevated held working point or object in 3D!
        """
        obs = rt.obs if observation is None else observation
        ref = rt.memory.resolve_xyz(world_ref)
        g = float(gain)
        cap = float(max_step_m)
        if not (0.0 < g <= 2.0) or cap <= 0.0:
            raise ValueError("gain must be in (0, 2] and max_step_m must be > 0")

        if len(matches) == 3 and isinstance(matches[0], str):
            items = [matches]
        elif len(matches) >= 1:
            items = list(matches)
        else:
            raise ValueError("matches must be (camera, uv_cur, uv_goal) or a non-empty list of such tuples")

        parsed: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        du_init: list[np.ndarray] = []
        for idx, item in enumerate(items):
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError(f"matches[{idx}] must be (camera, uv_current, uv_goal)")
            cam_i = str(item[0])
            if cam_i not in obs.cameras:
                raise ValueError(f"unknown camera {cam_i!r}")
            frame_i = obs.cameras[cam_i]
            if frame_i.intrinsics is None or frame_i.extrinsics is None:
                raise ValueError(f"camera {cam_i!r} lacks calibration")
            uv_cur = finite_vector(item[1], 2, f"matches[{idx}].uv_current")
            uv_goal = finite_vector(item[2], 2, f"matches[{idx}].uv_goal")
            uv_ref0, z_ref0 = geo.project_world_points(frame_i.intrinsics, frame_i.extrinsics, ref.reshape(1, 3))
            if not (np.all(np.isfinite(uv_ref0)) and float(z_ref0[0]) > 0.01):
                raise ValueError(f"world_ref projects behind or invalid in camera {cam_i!r}")
            parsed.append((cam_i, uv_cur, uv_goal, uv_ref0[0]))
            du_init.append(uv_goal - uv_cur)

        du_vec0 = np.concatenate(du_init)
        err_px = float(np.sqrt(np.mean(du_vec0 ** 2)))

        planar = len(parsed) == 1 or plane_normal is not None
        basis: Optional[np.ndarray] = None
        if planar:
            n = np.array([0.0, 0.0, 1.0], dtype=np.float64) if plane_normal is None else finite_vector(plane_normal, 3, "plane_normal")
            nn = float(np.linalg.norm(n))
            if nn < 1e-8:
                raise ValueError("plane_normal must be non-zero")
            n = n / nn
            seed = np.array([1.0, 0.0, 0.0]) if abs(float(n[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
            b1 = np.cross(n, seed)
            b1 /= float(np.linalg.norm(b1))
            b2 = np.cross(n, b1)
            basis = np.column_stack([b1, b2])
            mode = "planar_jacobian"
        else:
            mode = f"multiview_3d_jacobian({len(parsed)}_views)"

        def _residual_at(shift_vec: np.ndarray) -> Optional[np.ndarray]:
            pt = ref + shift_vec
            res_parts: list[np.ndarray] = []
            for cam_i, uv_cur, uv_goal, uv_ref0 in parsed:
                fr = obs.cameras[cam_i]
                uv_p, z_p = geo.project_world_points(fr.intrinsics, fr.extrinsics, pt.reshape(1, 3))
                if not (np.all(np.isfinite(uv_p)) and float(z_p[0]) > 0.01):
                    return None
                uv_pred = uv_cur + (uv_p[0] - uv_ref0)
                res_parts.append(uv_goal - uv_pred)
            return np.concatenate(res_parts)

        raw_shift = np.zeros(3, dtype=np.float64)
        for _ in range(4):
            res_vec = _residual_at(raw_shift)
            if res_vec is None:
                break
            try:
                j_mat = np.vstack([_projection_jacobian(obs, cam_i, ref + raw_shift) for cam_i, _, _, _ in parsed])
            except ValueError:
                break
            if planar and basis is not None:
                jp = j_mat @ basis
                d_alpha = np.linalg.solve(jp.T @ jp + 1e-4 * np.eye(2), jp.T @ res_vec)
                step_3d = basis @ d_alpha
            else:
                jtj = j_mat.T @ j_mat
                reg = max(1e-4, 1e-6 * float(np.trace(jtj))) * np.eye(3)
                step_3d = np.linalg.solve(jtj + reg, j_mat.T @ res_vec)
            cand = raw_shift + step_3d
            if _residual_at(cand) is None:
                break
            raw_shift = cand
            if float(np.linalg.norm(step_3d)) < 1e-6:
                break

        shift = g * raw_shift
        norm = float(np.linalg.norm(shift))
        if norm > cap:
            shift = shift * (cap / norm)
            norm = cap
        final_res = _residual_at(shift)
        pred_res = float(np.sqrt(np.mean(final_res ** 2))) if final_res is not None else err_px
        return {
            "status": "ok",
            "mode": mode,
            "delta_xyz": [round(float(v), 5) for v in shift],
            "corrected_xyz": [round(float(v), 4) for v in (ref + shift)],
            "shift_mm": round(norm * 1000.0, 2),
            "pixel_error_px": round(err_px, 2),
            "predicted_residual_px": round(pred_res, 2),
        }

    return {
        "pixel_ray": pixel_ray,
        "project_world_point": project_world_point,
        "measure_point_3d": measure_point_3d,
        "measure_region": measure_region,
        "pixel_shift_to_world_delta": pixel_shift_to_world_delta,
        "visual_servo_shift": visual_servo_shift,
        "scene_change_report": scene_change_report,
        "ray_plane_points": ray_plane_points,
        "slot_from_pixels": slot_from_pixels,
        "endpoint_on_line_ray": endpoint_on_line_ray,
        "triangulate_landmarks": triangulate_landmarks,
        "triangulate_line_axis": triangulate_line_axis,
    }
