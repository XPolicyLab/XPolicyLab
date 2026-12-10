"""Support-plane outline of a segmented flat or sheet-like object: hull, dominant corners, inset pinch points."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from knowin_agent.perception import geometry as geo

# World-frame headings (deg, 0 = +x, counter-clockwise) for the directional extreme points.
EXTREME_HEADINGS_DEG = (0, 45, 90, 135, 180, 225, 270, 315)


def _turn_area(prev_pt: np.ndarray, pt: np.ndarray, next_pt: np.ndarray) -> float:
    return 0.5 * abs(float((pt[0] - prev_pt[0]) * (next_pt[1] - prev_pt[1]) - (next_pt[0] - prev_pt[0]) * (pt[1] - prev_pt[1])))


def dominant_vertices(polygon: np.ndarray, keep: int) -> np.ndarray:
    """Indices of the ``keep`` most significant vertices of a closed polygon (smallest-triangle removal)."""
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    alive = list(range(len(poly)))
    keep = max(3, int(keep))
    while len(alive) > keep:
        areas = [
            _turn_area(poly[alive[i - 1]], poly[alive[i]], poly[alive[(i + 1) % len(alive)]])
            for i in range(len(alive))
        ]
        del alive[int(np.argmin(areas))]
    return np.asarray(alive, dtype=np.intp)


def _interior_angle_deg(prev_pt: np.ndarray, pt: np.ndarray, next_pt: np.ndarray) -> float:
    a = prev_pt - pt
    b = next_pt - pt
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 180.0
    cos_t = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def _inward_direction(prev_pt: np.ndarray, pt: np.ndarray, next_pt: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    a = prev_pt - pt
    b = next_pt - pt
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    b = b / max(float(np.linalg.norm(b)), 1e-9)
    d = a + b
    if float(np.linalg.norm(d)) < 1e-6:
        d = centroid - pt
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    if float(np.dot(d, centroid - pt)) < 0.0:
        d = -d
    return d


def outline_on_plane(
    mask: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    plane_z: float,
    *,
    max_corners: int = 8,
    inset_m: float = 0.02,
) -> dict[str, Any]:
    """Intersect the boundary of ``mask`` with the plane ``z = plane_z`` and summarize its planar shape.

    Returns world-frame ``corners`` (dominant convex-hull vertices, counter-clockwise, each with its
    interior angle and an ``inset_xyz`` point ``inset_m`` inward along the corner bisector), directional
    ``extremes``, the minimum-area oriented box and the area centroid. All points lie on ``plane_z``.
    """
    m = geo.largest_component(geo.fill_mask_holes(np.asarray(mask, dtype=bool)))
    if int(m.sum()) < 30:
        raise ValueError("mask too small for an outline")
    boundary = m & ~geo.binary_erode(m, 1)
    bv, bu = np.nonzero(boundary)
    orig, dirs = geo.world_rays(intrinsics, extrinsics, bu.astype(np.float64), bv.astype(np.float64))
    bpts, bvalid = geo.ray_plane_intersect(orig, dirs, [0.0, 0.0, float(plane_z)])
    if int(bvalid.sum()) < 10:
        raise ValueError("outline does not intersect the plane in front of the camera")
    bxy = bpts[bvalid, :2]
    bpx = np.column_stack([bu, bv])[bvalid]

    iv, iu = np.nonzero(m)
    step = max(1, int(math.sqrt(len(iv) / 4000.0)))
    orig_i, dirs_i = geo.world_rays(intrinsics, extrinsics, iu[::step].astype(np.float64), iv[::step].astype(np.float64))
    ipts, ivalid = geo.ray_plane_intersect(orig_i, dirs_i, [0.0, 0.0, float(plane_z)])
    ixy = ipts[ivalid, :2]
    centroid = ixy.mean(axis=0) if len(ixy) else bxy.mean(axis=0)

    hull = geo.convex_hull_2d(bxy)
    order = dominant_vertices(hull, max_corners) if len(hull) > max_corners else np.arange(len(hull))
    verts = hull[order]
    n = len(verts)
    h, w = m.shape

    def to_pixel(xy: np.ndarray) -> list[float]:
        uv, z = geo.project_world_points(intrinsics, extrinsics, np.array([[xy[0], xy[1], plane_z]]))
        return [round(float(uv[0, 0]), 1), round(float(uv[0, 1]), 1)] if float(z[0]) > 0 else [float("nan")] * 2

    def in_mask(px: list[float]) -> bool:
        if not all(math.isfinite(c) for c in px):
            return False
        u, v = int(round(px[0])), int(round(px[1]))
        return bool(0 <= v < h and 0 <= u < w and m[v, u])

    corners: list[dict[str, Any]] = []
    for i in range(n):
        p_prev, p, p_next = verts[i - 1], verts[i], verts[(i + 1) % n]
        j = int(np.argmin(np.sum((bxy - p) ** 2, axis=1)))
        inset = p + _inward_direction(p_prev, p, p_next, centroid) * float(inset_m)
        inset_px = to_pixel(inset)
        rel = p - centroid
        corners.append({
            "index": i,
            "xyz": [round(float(p[0]), 4), round(float(p[1]), 4), round(float(plane_z), 4)],
            "pixel": [float(bpx[j, 0]), float(bpx[j, 1])],
            "heading_from_centroid_deg": round(math.degrees(math.atan2(rel[1], rel[0])), 1),
            "interior_angle_deg": round(_interior_angle_deg(p_prev, p, p_next), 1),
            "inset_xyz": [round(float(inset[0]), 4), round(float(inset[1]), 4), round(float(plane_z), 4)],
            "inset_pixel": inset_px,
            "inset_in_mask": in_mask(inset_px),
        })

    extremes: dict[str, Any] = {}
    for hdg in EXTREME_HEADINGS_DEG:
        d = np.array([math.cos(math.radians(hdg)), math.sin(math.radians(hdg))])
        j = int(np.argmax(bxy @ d))
        extremes[str(hdg)] = {
            "xyz": [round(float(bxy[j, 0]), 4), round(float(bxy[j, 1]), 4), round(float(plane_z), 4)],
            "pixel": [float(bpx[j, 0]), float(bpx[j, 1])],
        }

    rect = geo.min_area_rect_2d(hull)
    ax = np.array([math.cos(math.radians(rect.angle_deg)), math.sin(math.radians(rect.angle_deg))])
    ay = np.array([-ax[1], ax[0]])
    box = [rect.center + sx * 0.5 * rect.length * ax + sy * 0.5 * rect.width * ay for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    nxt = np.roll(hull, -1, axis=0)
    hull_area = 0.5 * abs(float(np.sum(hull[:, 0] * nxt[:, 1] - nxt[:, 0] * hull[:, 1])))
    return {
        "plane_z": round(float(plane_z), 4),
        "centroid_xyz": [round(float(centroid[0]), 4), round(float(centroid[1]), 4), round(float(plane_z), 4)],
        "hull_area_m2": round(hull_area, 5),
        "solidity": round(float(np.clip(_occupied_area(ixy, hull) / max(hull_area, 1e-9), 0.0, 1.0)), 3),
        "oriented_box": {
            "center_xyz": [round(float(rect.center[0]), 4), round(float(rect.center[1]), 4), round(float(plane_z), 4)],
            "length_m": round(float(rect.length), 4),
            "width_m": round(float(rect.width), 4),
            "long_axis_deg": round(float(rect.angle_deg), 2),
            "corners_xyz": [[round(float(c[0]), 4), round(float(c[1]), 4), round(float(plane_z), 4)] for c in box],
        },
        "corners": corners,
        "extremes": extremes,
        "boundary_points": int(len(bxy)),
    }


def _occupied_area(ixy: np.ndarray, hull: np.ndarray) -> float:
    """Plane area covered by the mask, counted on a grid of 1/60 of the hull extent."""
    if len(ixy) < 3:
        return 0.0
    lo = hull.min(axis=0)
    hi = hull.max(axis=0)
    cell = max(float(np.max(hi - lo)) / 60.0, 1e-4)
    gi = np.floor((ixy - lo) / cell).astype(np.int64)
    occupied = len({(int(a), int(b)) for a, b in gi})
    return occupied * cell * cell
