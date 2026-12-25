"""First-principles recess, opening, and cavity geometry analyzer.

Uses strictly general 2D/3D geometry:
1. Largest connected component + topological hole fill to separate outer envelope from openings,
   tracking both the horizontal opening plane (``rim_z``) and the full upper structural envelope
   (``top_z``, capturing raised side walls or open covers) plus any unobstructed approach azimuth.
2. Vectorized Euclidean inward convex-hull contraction (``margin = -1.5 px``) on rim pixels to
   isolate interior recessed regions without wall bleed, extracting individual sub-openings
   (``openings``) on multi-compartment receptacles and opposing-ridge centerlines on two-wall slots.
3. Honest ``floor_observable`` flag reporting whether interior recess depth is directly observed
   rather than smoothed across an occluded/dark cavity.
"""

from __future__ import annotations

from collections import deque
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


def _extract_components(mask: np.ndarray, *, min_area: int = 12, max_keep: int = 12) -> list[np.ndarray]:
    """Return boolean masks for all 8-connected components in ``mask`` with ``area >= min_area``."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    comps: list[tuple[int, np.ndarray]] = []
    ys, xs = np.nonzero(mask)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        if visited[r0, c0]:
            continue
        q: deque[tuple[int, int]] = deque([(r0, c0)])
        visited[r0, c0] = True
        pixels: list[tuple[int, int]] = []
        while q:
            r, c = q.popleft()
            pixels.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
        if len(pixels) >= min_area:
            cm = np.zeros((h, w), dtype=bool)
            rr, cc = zip(*pixels)
            cm[np.asarray(rr), np.asarray(cc)] = True
            comps.append((len(pixels), cm))
    comps.sort(key=lambda item: item[0], reverse=True)
    return [cm for _, cm in comps[:max_keep]]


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
    """Measure an object's outer footprint, upper structural height, rim plane, and interior opening(s)."""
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

    fy, fx = np.nonzero(filled)
    if len(fy) < 12:
        raise PerceptionError("recess mask too small for geometric analysis")
    z_vals = depth_map[fy, fx]
    valid_d = np.isfinite(z_vals) & (z_vals > 0.04) & (z_vals < 2.2)
    if int(valid_d.sum()) < 12:
        raise PerceptionError("insufficient valid depth inside recess mask")

    pts_all = geo.unproject_depth_pixels(frame.intrinsics, frame.extrinsics, fy[valid_d], fx[valid_d], z_vals[valid_d])
    # A receptacle resting on base_z cannot physically extend underground; anchor downward monocular scale drift.
    p03_z = float(np.percentile(pts_all[:, 2], 3))
    if math.isfinite(base_z) and p03_z < base_z:
        pts_all = pts_all.copy()
        pts_all[:, 2] += base_z - p03_z
    z_img = np.full((h, w), np.nan, dtype=np.float64)
    z_img[fy[valid_d], fx[valid_d]] = pts_all[:, 2]

    top_z = float(np.percentile(pts_all[:, 2], 99))
    p70_z = float(np.percentile(pts_all[:, 2], 70))
    # Separate horizontal opening deck from any elevated superstructure (e.g., an upright open cover).
    if top_z - p70_z > 0.030:
        deck_pts = pts_all[pts_all[:, 2] <= p70_z + 0.022]
        if len(deck_pts) < 16:
            deck_pts = pts_all
    else:
        deck_pts = pts_all
    rim_z = float(np.percentile(deck_pts[:, 2], 85))
    top_z = max(top_z, rim_z)

    # Fit local linear deck surface z_deck(x, y) over the upper deck plateau (45th..92nd percentile of deck_pts)
    # so gentle monocular depth tilt across an oblique view never floods flat divider walls into recessed openings.
    d_lo = float(np.percentile(deck_pts[:, 2], 45))
    d_hi = float(np.percentile(deck_pts[:, 2], 92))
    plat = deck_pts[(deck_pts[:, 2] >= d_lo - 1e-4) & (deck_pts[:, 2] <= d_hi + 1e-4)]
    z_deck_img = np.full((h, w), rim_z, dtype=np.float64)
    if len(plat) >= 16:
        a_mat = np.column_stack([plat[:, 0], plat[:, 1], np.ones(len(plat), dtype=np.float64)])
        if np.linalg.cond(a_mat) < 5e4:
            coef, _, _, _ = np.linalg.lstsq(a_mat, plat[:, 2], rcond=None)
            if math.hypot(float(coef[0]), float(coef[1])) <= 0.35:
                z_deck_vals = pts_all[:, 0] * float(coef[0]) + pts_all[:, 1] * float(coef[1]) + float(coef[2])
                z_deck_img[fy[valid_d], fx[valid_d]] = z_deck_vals
                rim_z = float(np.median(plat[:, 2]))
                top_z = max(top_z, rim_z)

    outer_rect = geo.min_area_rect_2d(pts_all[:, :2])

    open_azimuth_deg: Optional[float] = None
    high_pts = pts_all[pts_all[:, 2] > rim_z + 0.025]
    if len(high_pts) >= 16:
        high_xy = np.median(high_pts[:, :2], axis=0)
        away_xy = np.asarray(outer_rect.center, dtype=np.float64) - high_xy
        if float(np.linalg.norm(away_xy)) >= 0.020:
            open_azimuth_deg = round(float(math.degrees(math.atan2(float(away_xy[1]), float(away_xy[0])))), 1)

    # Isolate rim band near rim_z and contract its convex hull strictly INWARD by 1.5 px.
    rim_band = filled & np.isfinite(z_img) & (z_img >= rim_z - 0.014) & (z_img <= rim_z + 0.022)
    if int(np.count_nonzero(rim_band)) < 12:
        rim_band = filled & np.isfinite(z_img) & (z_img >= rim_z - 0.014)
    interior_mask = np.zeros_like(filled, dtype=bool)
    sub_components: list[np.ndarray] = []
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

        recessed = enclosed & np.isfinite(z_img) & (z_img <= z_deck_img - 0.010)
        if int(np.count_nonzero(recessed)) < 16:
            recessed = enclosed & np.isfinite(z_img) & (z_img <= rim_z - 0.008)
        if int(np.count_nonzero(recessed)) >= 16:
            sub_components = _extract_components(recessed, min_area=12)
            interior_mask = np.logical_or.reduce(sub_components) if sub_components else recessed
            floor_z = max(base_z, float(np.percentile(z_img[interior_mask], 15)))
            floor_observable = True

    if int(np.count_nonzero(interior_mask)) < 16 and int(np.count_nonzero(hole_mask)) >= 12:
        sub_components = _extract_components(hole_mask, min_area=12)
        interior_mask = np.logical_or.reduce(sub_components) if sub_components else hole_mask
        hole_z = z_img[interior_mask]
        hole_z = hole_z[np.isfinite(hole_z)]
        if len(hole_z) >= 8:
            floor_z = max(base_z, float(np.percentile(hole_z, 25)))
            floor_observable = True

    # Pure-RGB luminance shadow detector for narrow/dark recesses (or multi-well trays where monocular depth
    # smooths most wells flat and detects only a tiny fraction of the enclosed deck).
    enclosed_ref_area = max(1, int(np.count_nonzero(eroded)))
    need_rgb_wells = int(np.count_nonzero(interior_mask)) < 16 or (
        len(sub_components) <= 1 and int(np.count_nonzero(interior_mask)) < int(0.12 * enclosed_ref_area)
    )
    if need_rgb_wells:
        deck_eroded = eroded & (~np.isfinite(z_img) | (z_img <= rim_z + 0.025))
        if int(np.count_nonzero(deck_eroded)) < 24:
            deck_eroded = eroded
        lum = _luminance(frame.rgb)
        e_lum = lum[deck_eroded]
        if len(e_lum) >= 24:
            thresh = float(np.percentile(e_lum, 25))
            dark = deck_eroded & (lum <= thresh) & (lum < float(np.median(e_lum)) - 12.0)
            if int(np.count_nonzero(dark)) >= 12:
                dark_components = _extract_components(dark, min_area=12)
                if dark_components:
                    top_area = int(np.count_nonzero(dark_components[0]))
                    dark_components = [c for c in dark_components if int(np.count_nonzero(c)) >= max(12, int(0.30 * top_area))]
                if int(np.count_nonzero(interior_mask)) < 16 or len(dark_components) > len(sub_components):
                    sub_components = dark_components
                    interior_mask = np.logical_or.reduce(sub_components) if sub_components else geo.largest_component(dark)
                    if not floor_observable:
                        floor_z = base_z

    def _project_mask_rect(cmask: np.ndarray) -> Optional[Any]:
        cy_px, cx_px = np.nonzero(cmask)
        if len(cy_px) < 6:
            return None
        orig, dirs = geo.world_rays(frame.intrinsics, frame.extrinsics, cx_px.astype(np.float64), cy_px.astype(np.float64))
        pts_p, ok_p = geo.ray_plane_intersect(orig, dirs, [0.0, 0.0, rim_z], [0.0, 0.0, 1.0])
        if int(ok_p.sum()) < 6:
            return None
        return geo.min_area_rect_2d(pts_p[ok_p, :2])

    inner_rect = _project_mask_rect(interior_mask) if int(np.count_nonzero(interior_mask)) >= 12 else None
    if inner_rect is None:
        inner_rect = outer_rect

    openings_raw: list[dict[str, Any]] = []
    for comp in sub_components:
        crect = _project_mask_rect(comp)
        if crect is None or min(float(crect.length), float(crect.width)) < 0.008:
            continue
        openings_raw.append(
            {
                "center_xyz": [round(float(crect.center[0]), 4), round(float(crect.center[1]), 4), round(rim_z, 4)],
                "diameter_m": round(0.5 * (float(crect.length) + float(crect.width)), 4),
                "length_m": round(float(crect.length), 4),
                "width_m": round(float(crect.width), 4),
            }
        )
    # Sort individual openings deterministically back-to-front (+Y to -Y), then left-to-right (-X to +X).
    openings_raw.sort(key=lambda item: (-round(item["center_xyz"][1], 2), item["center_xyz"][0]))
    openings = [{"index": idx, **item} for idx, item in enumerate(openings_raw)]

    if open_azimuth_deg is None:
        open_xy = (
            np.mean(np.asarray([item["center_xyz"][:2] for item in openings_raw], dtype=np.float64), axis=0)
            if openings_raw
            else np.asarray(inner_rect.center, dtype=np.float64)
        )
        asym_xy = open_xy - np.asarray(outer_rect.center, dtype=np.float64)
        if float(np.linalg.norm(asym_xy)) >= 0.014:
            open_azimuth_deg = round(float(math.degrees(math.atan2(float(asym_xy[1]), float(asym_xy[0])))), 1)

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

    center_xy = np.asarray(inner_rect.center, dtype=np.float64).copy()
    # For an elongated two-wall slot viewed obliquely, balance center_xy across both unoccluded upper wall ridges.
    if geometry_kind == "elongated_slot" and int(np.count_nonzero(rim_band)) >= 20:
        ry, rx = np.nonzero(rim_band)
        valid_rb = valid_d_map = np.isfinite(depth_map[ry, rx]) & (depth_map[ry, rx] > 0.04)
        if int(valid_d_map.sum()) >= 16:
            rb_pts = geo.unproject_depth_pixels(
                frame.intrinsics, frame.extrinsics, ry[valid_rb], rx[valid_rb], depth_map[ry[valid_rb], rx[valid_rb]]
            )
            ang_rad = math.radians(float(inner_rect.angle_deg))
            minor_ax = np.array([-math.sin(ang_rad), math.cos(ang_rad)], dtype=np.float64)
            offsets = (rb_pts[:, :2] - center_xy) @ minor_ax
            neg = offsets[offsets < -0.15 * max(float(inner_rect.width), 0.01)]
            pos = offsets[offsets > 0.15 * max(float(inner_rect.width), 0.01)]
            if len(neg) >= 6 and len(pos) >= 6:
                ridge_mid = 0.5 * (float(np.median(neg)) + float(np.median(pos)))
                if abs(ridge_mid) <= 0.035:
                    center_xy = center_xy + ridge_mid * minor_ax

    depth_m = max(0.0, rim_z - floor_z) if floor_observable else max(0.0, rim_z - base_z)
    inner_radius_m = 0.25 * (inner_rect.length + inner_rect.width)

    out: dict[str, Any] = {
        "status": "measured",
        "kind": geometry_kind,
        "camera": frame.name,
        "obs_id": obs.obs_id,
        "center_xyz": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4), round(rim_z, 4)],
        "outer_center_xyz": [round(float(outer_rect.center[0]), 4), round(float(outer_rect.center[1]), 4), round(rim_z, 4)],
        "rim_z": round(rim_z, 4),
        "top_z": round(top_z, 4),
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
        "open_azimuth_deg": open_azimuth_deg,
        "openings": openings,
    }
    return out
