"""Metric multi-view ray triangulation, plane fitting, and elevated shape reconstruction
for calibrated pure-RGB views (adapted from uni-robot-agent tools/scene/triangulation.py & geometry.py).
"""

from __future__ import annotations

from itertools import combinations
import math

import cv2
import numpy as np

from riemann_rua.robot.control.rig import TABLE_Z
from riemann_rua.robot.perception.cameras import Camera
from riemann_rua.robot.perception.rgb import hull
from riemann_rua.robot.perception.rgb.matching import middle_pixel

MIN_RAY_ANGLE_DEG = 1.0
MAX_REPROJECTION_ERROR_PX = 3.0


def _pixels_rc(values, shape):
    points = np.asarray(values)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError("Pixels must be a nonempty list of [row, col] pairs")
    if not np.issubdtype(points.dtype, np.number) or not np.isfinite(points).all():
        raise ValueError("Pixel coordinates must be finite numbers")
    integers = np.round(points).astype(np.int64)
    if (integers < 0).any() or (integers >= np.asarray(shape)).any():
        raise ValueError("Pixel lies outside the source frame")
    return integers


def triangulate(frames, pixels, *, min_ray_angle_deg: float = MIN_RAY_ANGLE_DEG,
                max_reprojection_error_px: float = MAX_REPROJECTION_ERROR_PX) -> dict:
    """Metric triangulation of explicit corresponding pixels in 2 or 3 calibrated RGB views.

    Supports both uni-robot-agent CameraFrame objects (intrinsic_K + T_world_from_optical,
    pixels in [row, col]) and Riemann-RUA Camera / RGBView objects (pixels in (x, y) = (col, row)).
    """
    if len(frames) != len(pixels) or not 2 <= len(frames) <= 3:
        raise ValueError("Triangulation requires 2 or 3 corresponding views")

    # Detect if inputs are Riemann-RUA Camera / View objects
    first = frames[0]
    if isinstance(first, Camera) or hasattr(first, "camera"):
        cams = [f if isinstance(f, Camera) else f.camera for f in frames]
        return triangulate_cameras(
            cams,
            pixels,
            min_ray_angle_deg=min_ray_angle_deg,
            max_reprojection_error_px=max_reprojection_error_px,
        )

    origins, rays, calibrations, selected = [], [], [], []
    for frame, pixel in zip(frames, pixels):
        uv = _pixels_rc([pixel], frame.rgb.shape[:2])[0][::-1].astype(float)
        if frame.intrinsic_K is None or frame.T_world_from_optical is None:
            raise ValueError("Triangulation requires snapshot K and optical-to-world calibration")
        k = np.asarray(frame.intrinsic_K, dtype=float)
        t = np.asarray(frame.T_world_from_optical, dtype=float)
        if (k.shape != (3, 3) or t.shape != (4, 4)
                or not np.isfinite(k).all() or not np.isfinite(t).all()
                or k[0, 0] <= 0 or k[1, 1] <= 0 or abs(np.linalg.det(k)) < 1e-12
                or not np.allclose(k[2], [0, 0, 1], atol=1e-6)
                or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
            raise ValueError("Invalid pinhole K or rigid optical-to-world transform")
        if getattr(frame, "calibration", None) and frame.calibration.get("status") not in (None, "valid"):
            raise ValueError("Snapshot camera calibration is not valid")
        ray = t[:3, :3] @ np.linalg.solve(k, np.r_[uv, 1.0])
        rays.append(ray / np.linalg.norm(ray))
        origins.append(t[:3, 3])
        calibrations.append((k, t))
        selected.append(uv)

    angle = max(np.degrees(np.arccos(np.clip(abs(a @ b), 0.0, 1.0)))
                for a, b in combinations(rays, 2))
    result = {
        "valid": False,
        "reasons": [],
        "ray_angle_deg": float(angle),
        "min_ray_angle_deg": float(min_ray_angle_deg),
        "max_allowed_reprojection_error_px": float(max_reprojection_error_px),
    }
    if angle < min_ray_angle_deg:
        return dict(result, reasons=["insufficient_parallax"])
    projectors = np.array([np.eye(3) - np.outer(ray, ray) for ray in rays])
    try:
        point = np.linalg.solve(projectors.sum(axis=0), np.einsum("nij,nj->i", projectors, origins))
    except np.linalg.LinAlgError:
        return dict(result, reasons=["singular_geometry"])
    if not np.isfinite(point).all():
        return dict(result, reasons=["nonfinite_solution"])
    errors, in_front = [], []
    for (k, t), uv in zip(calibrations, selected):
        optical = t[:3, :3].T @ (point - t[:3, 3])
        in_front.append(bool(optical[2] > 1e-6))
        if not in_front[-1]:
            errors.append(None)
            continue
        projected = k @ optical
        error = float(np.linalg.norm(projected[:2] / projected[2] - uv))
        errors.append(error if np.isfinite(error) else None)
    result.update(reprojection_errors_px=errors, in_front=in_front)
    if not all(in_front):
        result["reasons"].append("not_in_front_of_all_cameras")
    if any(e is None or e > max_reprojection_error_px for e in errors):
        result["reasons"].append("inconsistent_reprojection")
    result["valid"] = not result["reasons"]
    if result["valid"]:
        result["point_xyz"] = point.tolist()
    return result


def triangulate_cameras(cameras: list[Camera], pixels_xy: list[tuple[float, float]], *,
                        min_ray_angle_deg: float = MIN_RAY_ANGLE_DEG,
                        max_reprojection_error_px: float = MAX_REPROJECTION_ERROR_PX) -> dict:
    """Metric multi-view ray triangulation using Riemann-RUA Camera models and (x, y) pixel coordinates."""
    if len(cameras) != len(pixels_xy) or not 2 <= len(cameras) <= 3:
        raise ValueError("Triangulation requires 2 or 3 corresponding cameras and (x, y) pixels")
    origins, rays, selected = [], [], []
    for cam, xy in zip(cameras, pixels_xy):
        u, v = float(xy[0]), float(xy[1])
        o, d = cam.ray((u, v))
        origins.append(o)
        rays.append(d / max(float(np.linalg.norm(d)), 1e-12))
        selected.append((u, v))

    angle = max(float(np.degrees(np.arccos(np.clip(abs(a @ b), 0.0, 1.0))))
                for a, b in combinations(rays, 2))
    result = {
        "valid": False,
        "reasons": [],
        "ray_angle_deg": float(angle),
        "min_ray_angle_deg": float(min_ray_angle_deg),
        "max_allowed_reprojection_error_px": float(max_reprojection_error_px),
    }
    if angle < min_ray_angle_deg:
        return dict(result, reasons=["insufficient_parallax"])
    projectors = np.array([np.eye(3) - np.outer(ray, ray) for ray in rays])
    try:
        point = np.linalg.solve(projectors.sum(axis=0), np.einsum("nij,nj->i", projectors, origins))
    except np.linalg.LinAlgError:
        return dict(result, reasons=["singular_geometry"])
    if not np.isfinite(point).all():
        return dict(result, reasons=["nonfinite_solution"])

    errors, in_front, ray_gaps = [], [], []
    for cam, (u, v), o, d in zip(cameras, selected, origins, rays):
        px_proj, depth = cam.project(point)
        front = bool(depth[0] > 1e-6)
        in_front.append(front)
        if not front:
            errors.append(None)
            continue
        err = float(np.hypot(px_proj[0, 0] - u, px_proj[0, 1] - v))
        errors.append(err if math.isfinite(err) else None)
        vec = point - o
        ray_gaps.append(float(np.linalg.norm(vec - (vec @ d) * d)))

    result.update(
        reprojection_errors_px=errors,
        in_front=in_front,
        gap_m=float(max(ray_gaps) * 2.0) if ray_gaps else math.nan,
        point_xyz=point.tolist(),
    )
    if not all(in_front):
        result["reasons"].append("not_in_front_of_all_cameras")
    if any(e is None or e > max_reprojection_error_px for e in errors):
        result["reasons"].append("inconsistent_reprojection")
    result["valid"] = not result["reasons"]
    return result


def fit_plane(points) -> dict:
    """Fit a 3D support plane (n . x + offset = 0, with n_z >= 0) from >= 3 non-collinear 3D points via SVD."""
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3 or not np.isfinite(xyz).all():
        raise ValueError("Provide at least three finite base-frame points")
    center = xyz.mean(axis=0)
    _, singular, vectors = np.linalg.svd(xyz - center, full_matrices=False)
    if singular[1] < 0.01:
        raise ValueError("Table points need non-collinear spatial coverage")
    normal = vectors[-1]
    if normal[2] < 0:
        normal = -normal
    offset = -float(normal @ center)
    return dict(
        normal=normal.tolist(),
        offset_m=offset,
        z_at_center=float(center[2]),
        residual_rms_m=float(np.sqrt(np.mean((xyz @ normal + offset) ** 2))),
        point_count=len(xyz),
        method="fit_corresponding_table_surface_points",
    )


def triangulate_sights(sights: list[hull.Sight], *,
                       max_reprojection_error_px: float = 6.0) -> dict:
    """Triangulate the 3D center and vertical bounds of an object across 2-3 Sight outlines.

    Uses the primary sight's interior center ray and finds the epipolar-consistent point
    inside each secondary sight's mask so partially occluded or border-touching wrist outlines
    still yield accurate 3D triangulation for elevated handles, knobs, and fixtures.
    """
    if len(sights) < 2:
        return {"valid": False, "reasons": ["fewer_than_two_views"]}
    s0 = sights[0]
    p0 = middle_pixel(s0.mask & ~s0.blind) or middle_pixel(s0.mask)
    if p0 is None:
        return {"valid": False, "reasons": ["empty_primary_mask"]}
    o0, d0 = s0.camera.ray(p0)

    # Sample along primary center ray in front of camera (0.04m to 1.80m)
    ts = np.linspace(0.04, 1.80, 360)
    ray_pts = o0[None, :] + ts[:, None] * d0[None, :]
    keep = np.ones(len(ts), dtype=bool)
    for s in sights[1:]:
        codes = s.look(ray_pts)
        keep &= (codes == hull.IN)

    if np.any(keep):
        valid_pts = ray_pts[keep]
        center_pt = np.median(valid_pts, axis=0)
        pixels = [p0]
        cams = [s0.camera]
        for s in sights[1:3]:
            px_s = s.camera.pixel(center_pt)
            if px_s is None:
                px_s = middle_pixel(s.mask & ~s.blind) or middle_pixel(s.mask)
            if px_s is not None:
                cams.append(s.camera)
                pixels.append(px_s)
        if len(cams) >= 2:
            res = triangulate_cameras(cams, pixels, max_reprojection_error_px=max_reprojection_error_px)
            if res.get("valid"):
                return res

    # Fallback: direct triangulation between middle_pixels of each sight
    cams, pixels = [], []
    for s in sights[:3]:
        px = middle_pixel(s.mask & ~s.blind) or middle_pixel(s.mask)
        if px is not None:
            cams.append(s.camera)
            pixels.append(px)
    if len(cams) < 2:
        return {"valid": False, "reasons": ["insufficient_valid_centroids"]}
    return triangulate_cameras(cams, pixels, max_reprojection_error_px=max_reprojection_error_px)


def triangulate_shape(sights: list[hull.Sight], floor: float = TABLE_Z, *,
                      max_reprojection_error_px: float = 8.0) -> hull.Shape:
    """Construct a 3D hull.Shape from multi-view metric ray triangulation when discrete
    visual-hull slicing fails (e.g. thin elevated drawer handles, microwave handles, stove knobs,
    or fixtures higher than MAX_HEIGHT).
    """
    tri = triangulate_sights(sights, max_reprojection_error_px=max_reprojection_error_px)
    if not tri.get("valid") or "point_xyz" not in tri:
        return hull.Shape(views=[s.cam for s in sights], notes=["multi-view ray triangulation did not converge"])

    center = np.asarray(tri["point_xyz"], dtype=float)
    # Estimate 3D bounding box extents by projecting mask pixels onto planes through the triangulated center
    all_pts = []
    z_vals = []
    for s in sights:
        ys, xs = np.nonzero(s.mask & ~s.blind)
        if len(xs) < 6:
            ys, xs = np.nonzero(s.mask)
        if len(xs) < 4:
            continue
        if len(xs) > 600:
            step = max(1, len(xs) // 600)
            xs, ys = xs[::step], ys[::step]
        o = s.camera.position
        dist = float(np.linalg.norm(center - o))
        dirs = s.camera.rays(np.column_stack([xs, ys]).astype(float))
        # Intersect with fronto-parallel depth at center distance to measure true metric span
        axis = s.camera.axis
        denom = dirs @ axis
        valid = denom > 0.1
        if not np.any(valid):
            continue
        t = ((center - o) @ axis) / denom[valid]
        pts = o[None, :] + t[:, None] * dirs[valid]
        all_pts.append(pts)
        z_vals.append(pts[:, 2])

    if not all_pts:
        return hull.Shape(views=[s.cam for s in sights], notes=["empty mask rays in triangulate_shape"])

    # Use horizontal footprint from the steepest camera (or intersection of xy bounds)
    xy_spans = []
    best_xy_pts = None
    best_steep = 999.0
    for s, pts in zip(sights, all_pts):
        steep = s.steepness(center)
        xy_spans.append((np.percentile(pts[:, 0], [5, 95]), np.percentile(pts[:, 1], [5, 95])))
        if steep < best_steep:
            best_steep = steep
            best_xy_pts = pts[:, :2]

    # Z bounds from the most slanted camera (best vertical resolution)
    best_z_pts = None
    max_slant = -1.0
    for s, pts in zip(sights, all_pts):
        steep = s.steepness(center)
        if steep > max_slant:
            max_slant = steep
            best_z_pts = pts[:, 2]

    z_lo, z_hi = np.percentile(best_z_pts if best_z_pts is not None else np.concatenate(z_vals), [5, 95])
    bottom = float(min(z_lo, center[2] - 0.008)) if center[2] < floor - 0.015 else max(float(floor), float(min(z_lo, center[2] - 0.008)))
    top = float(max(z_hi, center[2] + 0.008, bottom + 0.006))
    height = float(top - bottom)

    if best_xy_pts is not None and len(best_xy_pts) >= 6:
        mid_xy = np.median(best_xy_pts, axis=0)
        cov = np.cov((best_xy_pts - mid_xy).T) if len(best_xy_pts) > 2 else np.eye(2)
        vals, vecs = np.linalg.eigh(cov)
        major, minor = vecs[:, 1], vecs[:, 0]
        a = (best_xy_pts - mid_xy) @ major
        b = (best_xy_pts - mid_xy) @ minor
        a_lo, a_hi = np.percentile(a, [5, 95])
        b_lo, b_hi = np.percentile(b, [5, 95])
        length = float(np.clip(a_hi - a_lo, 0.012, 0.45))
        width = float(np.clip(b_hi - b_lo, 0.010, 0.45))
        if width > length:
            length, width = width, length
            major = minor
        yaw = float(math.degrees(math.atan2(major[1], major[0])))
        while yaw <= -90.0:
            yaw += 180.0
        while yaw > 90.0:
            yaw -= 180.0
    else:
        length = width = 0.035
        yaw = 0.0

    is_round = bool(width > 0 and length / max(width, 1e-6) < 1.15)
    notes = []
    if bottom - floor > 0.015:
        notes.append(f"rests on something {1000.0 * (bottom - floor):.0f} mm above the table")
    explained = {s.cam: 0.90 for s in sights}
    surface = np.vstack(all_pts)
    return hull.Shape(
        views=[s.cam for s in sights],
        center=(float(center[0]), float(center[1]), float(0.5 * (bottom + top))),
        size=(round(length, 4), round(width, 4), round(height, 4)),
        yaw=round(yaw, 1),
        bottom=round(bottom, 4),
        top=round(top, 4),
        round=is_round,
        explained=explained,
        surface=surface,
        notes=notes,
    )


def epipolar_feature_spot(views: dict, cam: str, xy: tuple[float, float], *,
                          floor: float = TABLE_Z) -> dict | None:
    """Search along the 3D ray of pixel (x, y) in other calibrated cameras for small, vertical,
    below-counter, or overhead features (handles, knobs, buttons, corners) and validate the 3D point
    via metric ray triangulation. Parameterized by ray distance t so horizontal and upward rays work.
    """
    if cam not in views or len(views) < 2:
        return None
    v0 = views[cam]
    c0 = v0.camera
    x0, y0 = float(xy[0]), float(xy[1])
    xi0, yi0 = int(round(x0)), int(round(y0))
    rad = 4
    if not (rad <= xi0 < c0.width - rad and rad <= yi0 < c0.height - rad):
        return None
    if v0.robot[yi0, xi0]:
        return None

    lab0 = v0.lab[yi0 - rad:yi0 + rad + 1, xi0 - rad:xi0 + rad + 1].astype(np.float32)
    grey0 = cv2.cvtColor(v0.image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    patch0 = grey0[yi0 - rad:yi0 + rad + 1, xi0 - rad:xi0 + rad + 1].ravel()
    if float(patch0.std()) < 2.5 and float(lab0.reshape(-1, 3).std(axis=0).max()) < 2.5:
        return None
    p0_zm = patch0 - patch0.mean()
    p0_norm = float(np.linalg.norm(p0_zm))
    col0 = np.median(lab0.reshape(-1, 3), axis=0)

    o0, d0 = c0.ray((x0, y0))
    ts = np.linspace(0.10, 1.85, 351)
    pts_3d = o0[None, :] + ts[:, None] * d0[None, :]

    best_match = None
    for other_name, v1 in views.items():
        if other_name == cam:
            continue
        c1 = v1.camera
        px1, depth1 = c1.project(pts_3d)
        inside = (
            (depth1 > 0.03)
            & (px1[:, 0] >= rad) & (px1[:, 0] < c1.width - rad)
            & (px1[:, 1] >= rad) & (px1[:, 1] < c1.height - rad)
        )
        if np.count_nonzero(inside) < 5:
            continue
        idx_in = np.nonzero(inside)[0]
        grey1 = cv2.cvtColor(v1.image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lab1 = v1.lab.astype(np.float32)

        scores = np.full(len(pts_3d), -1.0, dtype=np.float32)
        for idx in idx_in:
            u1, v1_px = int(round(px1[idx, 0])), int(round(px1[idx, 1]))
            if not (rad <= u1 < c1.width - rad and rad <= v1_px < c1.height - rad):
                continue
            if v1.robot[v1_px, u1]:
                continue
            sub_lab = lab1[v1_px - rad:v1_px + rad + 1, u1 - rad:u1 + rad + 1].reshape(-1, 3)
            col1 = np.median(sub_lab, axis=0)
            c_diff = float(np.hypot((col0[0] - col1[0]) * 0.35, np.hypot(col0[1] - col1[1], col0[2] - col1[2])))
            if c_diff > 24.0:
                continue
            sub_g = grey1[v1_px - rad:v1_px + rad + 1, u1 - rad:u1 + rad + 1].ravel()
            g_zm = sub_g - sub_g.mean()
            g_norm = float(np.linalg.norm(g_zm))
            zncc = float(np.dot(p0_zm, g_zm) / (p0_norm * g_norm)) if (p0_norm > 1e-4 and g_norm > 1e-4) else 0.0
            scores[idx] = zncc - 0.015 * max(0.0, c_diff - 6.0)

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score < 0.68:
            continue
        away = np.abs(ts - ts[best_idx]) >= 0.015
        rival = float(np.max(scores[away])) if np.any(away) else -1.0
        if best_score - rival < 0.04:
            continue

        # Parabolic sub-step refinement in t
        t_best = float(ts[best_idx])
        if 0 < best_idx < len(ts) - 1:
            s_prev, s_curr, s_next = float(scores[best_idx - 1]), best_score, float(scores[best_idx + 1])
            if s_prev > -0.5 and s_next > -0.5:
                denom = s_prev - 2.0 * s_curr + s_next
                if denom < -1e-6:
                    dt = float(ts[1] - ts[0])
                    t_best += float(np.clip(0.5 * (s_prev - s_next) / denom, -0.5, 0.5)) * dt

        p_cand = o0 + t_best * d0
        px1_cand = c1.pixel(p_cand)
        if px1_cand is None:
            continue
        tri = triangulate_cameras(
            [c0, c1],
            [(x0, y0), px1_cand],
            min_ray_angle_deg=1.5,
            max_reprojection_error_px=2.5,
        )
        if tri.get("valid") and "point_xyz" in tri:
            if best_match is None or best_score > best_match["score"]:
                best_match = {
                    "point": np.asarray(tri["point_xyz"], dtype=float),
                    "cams": [cam, other_name],
                    "score": best_score,
                    "triangulation": tri,
                }
    return best_match
