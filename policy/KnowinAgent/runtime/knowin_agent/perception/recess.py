"""First-principles recess, opening, and cavity geometry analyzer.

Uses strictly general 2D/3D geometry:
1. Largest connected component + topological hole fill to separate outer envelope from openings.
2. Vectorized Euclidean inward convex-hull contraction (``margin = -1.5 px``) on high rim
   pixels to isolate true interior recessed pixels without wall bleed.
3. Honest ``floor_observable`` flag reporting whether interior recess depth is directly
   observed rather than smoothed across an occluded/dark cavity.
4. Zero task-specific divider-rail, lid, or object-class heuristics.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from knowin_agent.backends.base import Observation
from knowin_agent.perception import geometry as geo
from knowin_agent.perception.perceiver import Perceiver
from knowin_agent.perception.types import PerceptionError


def _luminance(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def inspect_cavity(
    perceiver: Perceiver,
    obs: Observation,
    query: str,
    *,
    camera: str = "head",
    pixel: Optional[Sequence[float]] = None,
    support_z: Optional[float] = None,
    min_score: float = 0.35,
) -> dict[str, Any]:
    """Measure an object's outer footprint, rim height, wall thickness, and interior recess."""
    prep, mask = perceiver.prepare_mask(obs, camera, query, pixel=pixel, support_z=support_z, min_score=min_score)
    frame = prep.frame
    assert frame.intrinsics is not None and frame.extrinsics is not None

    clean = geo.largest_component(mask.binary)
    filled = geo.fill_mask_holes(clean)
    hole_mask = filled & ~clean
    eroded = geo.binary_erode(filled, 3)
    if not np.any(eroded):
        eroded = filled

    depth_map = prep.depth
    base_z = float(prep.support_z)
    h, w = frame.shape

    # Compute world Z image inside the filled footprint.
    fy, fx = np.nonzero(filled)
    if len(fy) < 12:
        raise PerceptionError("recess mask too small for geometric analysis")
    z_vals = depth_map[fy, fx]
    valid_d = np.isfinite(z_vals) & (z_vals > 0.04) & (z_vals < 2.2)
    if int(valid_d.sum()) < 12:
        raise PerceptionError("insufficient valid depth inside recess mask")

    pts_all = geo.unproject_depth_pixels(frame.intrinsics, frame.extrinsics, fy[valid_d], fx[valid_d], z_vals[valid_d])
    z_img = np.full((h, w), np.nan, dtype=np.float64)
    z_img[fy[valid_d], fx[valid_d]] = pts_all[:, 2]

    rim_z = float(np.percentile(pts_all[:, 2], 90))
    outer_rect = geo.min_area_rect_2d(pts_all[:, :2])

    # Isolate rim band and contract its convex hull strictly INWARD by 1.5 px (exact Euclidean).
    rim_band = filled & np.isfinite(z_img) & (z_img >= rim_z - 0.012)
    interior_mask = np.zeros_like(filled, dtype=bool)
    floor_observable = False
    floor_z = base_z

    if int(np.count_nonzero(rim_band)) >= 12:
        ry, rx = np.nonzero(rim_band)
        rim_hull = geo.convex_hull_2d(np.column_stack([rx.astype(np.float64), ry.astype(np.float64)]))
        ey, ex = np.nonzero(eroded)
        in_rim = geo.points_in_convex_hull(
            rim_hull,
            np.column_stack([ex.astype(np.float64), ey.astype(np.float64)]),
            margin=-1.5,
        )
        enclosed = np.zeros_like(filled, dtype=bool)
        enclosed[ey[in_rim], ex[in_rim]] = True

        # Depth-based recessed interior: strictly lower than rim by > 8 mm.
        recessed = enclosed & np.isfinite(z_img) & (z_img <= rim_z - 0.008)
        if int(np.count_nonzero(recessed)) >= 16:
            interior_mask = recessed
            floor_z = float(np.percentile(z_img[recessed], 15))
            floor_observable = True

    # Topological hole fallback (rings / handles / open frames).
    if int(np.count_nonzero(interior_mask)) < 16 and int(np.count_nonzero(hole_mask)) >= 12:
        interior_mask = hole_mask
        hole_z = z_img[hole_mask]
        hole_z = hole_z[np.isfinite(hole_z)]
        if len(hole_z) >= 8:
            floor_z = float(np.percentile(hole_z, 25))
            floor_observable = True

    # Pure-RGB luminance shadow fallback for narrow/dark recesses where monocular depth smooths flat.
    if int(np.count_nonzero(interior_mask)) < 16:
        lum = _luminance(frame.rgb)
        e_lum = lum[eroded]
        if len(e_lum) >= 24:
            thresh = float(np.percentile(e_lum, 25))
            dark = eroded & (lum <= thresh) & (lum < float(np.median(e_lum)) - 12.0)
            if int(np.count_nonzero(dark)) >= 12:
                interior_mask = geo.largest_component(dark)
                floor_observable = False

    # Measure interior footprint projected onto the rim plane.
    if int(np.count_nonzero(interior_mask)) >= 12:
        iy, ix = np.nonzero(interior_mask)
        orig, dirs = geo.world_rays(frame.intrinsics, frame.extrinsics, ix.astype(np.float64), iy.astype(np.float64))
        i_pts, i_ok = geo.ray_plane_intersect(orig, dirs, [0.0, 0.0, rim_z], [0.0, 0.0, 1.0])
        if int(i_ok.sum()) >= 6:
            inner_rect = geo.min_area_rect_2d(i_pts[i_ok, :2])
        else:
            inner_rect = outer_rect
    else:
        inner_rect = outer_rect

    wall_est = max(0.0, 0.25 * ((outer_rect.length - inner_rect.length) + (outer_rect.width - inner_rect.width)))
    aspect = inner_rect.length / max(inner_rect.width, 1e-4)
    if int(np.count_nonzero(hole_mask)) >= 12:
        geometry_kind = "through_aperture"
    elif aspect >= 2.2:
        geometry_kind = "elongated_slot"
    elif abs(inner_rect.length - inner_rect.width) <= 0.25 * max(inner_rect.length, 1e-4):
        geometry_kind = "circular_recess"
    else:
        geometry_kind = "rectangular_recess"

    depth_m = max(0.0, rim_z - floor_z) if floor_observable else max(0.0, rim_z - base_z)
    inner_radius_m = 0.25 * (inner_rect.length + inner_rect.width)

    return {
        "status": "measured",
        "kind": geometry_kind,
        "camera": frame.name,
        "obs_id": obs.obs_id,
        "center_xyz": [round(float(inner_rect.center[0]), 4), round(float(inner_rect.center[1]), 4), round(rim_z, 4)],
        "outer_center_xyz": [round(float(outer_rect.center[0]), 4), round(float(outer_rect.center[1]), 4), round(rim_z, 4)],
        "rim_z": round(rim_z, 4),
        "floor_z": round(floor_z, 4),
        "floor_observable": bool(floor_observable),
        "depth_m": round(depth_m, 4),
        "wall_thickness_m": round(wall_est, 4),
        "outer_length_m": round(float(outer_rect.length), 4),
        "outer_width_m": round(float(outer_rect.width), 4),
        "inner_length_m": round(float(inner_rect.length), 4),
        "inner_width_m": round(float(inner_rect.width), 4),
        "inner_radius_m": round(float(inner_radius_m), 4),
        "long_axis_deg": round(float(inner_rect.angle_deg), 2),
        "slot_length_m": round(float(inner_rect.length), 4),
        "slot_width_m": round(float(inner_rect.width), 4),
    }
