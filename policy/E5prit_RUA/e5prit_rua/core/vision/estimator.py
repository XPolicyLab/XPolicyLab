"""Multi-view metric depth anchoring, silhouette refinement, and 3D object estimation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from e5prit_rua.core.robot.schema import CameraFrame, Observation
from e5prit_rua.core.vision import multiview as mv
from e5prit_rua.core.vision.features import render_robot_mask
from e5prit_rua.core.vision.http_clients import _BoundedLru, array_digest
from e5prit_rua.core.vision.models import (
    DepthProvider,
    DetectedObject3D,
    Mask,
    MaskProvider,
    VisionError,
)

_Bounds2D = tuple[tuple[float, float], tuple[float, float]]
_DepthPair = tuple[np.ndarray, dict[str, Any]]
_INVALID_SHIFT = (-1.0, 0.0, 0.0)

_DEFAULT_WORKSPACE: _Bounds2D = ((-0.55, 0.55), (-0.48, 0.25))
_MIN_BASELINE_M = 0.04
_VALID_SCALE_BOUNDS = (0.25, 4.0)
_SCENE_DEPTH_CAP_M = 2.2
_MIN_RELIABLE_Z_M = 0.04
_GRID_CELL_M = 0.01


@dataclass
class CalibratedView:
    """Camera frame paired with metric depth, anchoring provenance, and support elevation."""

    frame: CameraFrame
    depth: np.ndarray
    meta: dict[str, Any]
    support_z: float


@dataclass(frozen=True)
class _CloudStats:
    centroid: np.ndarray
    top_elevation: float
    vertical_span: float
    footprint: Any
    grasp_heading_deg: float
    circular_profile: bool
    axis_endpoints: tuple[list[float], list[float]]
    floor_elevation: float
    box_lo: np.ndarray
    box_hi: np.ndarray


def _normalize_heading_deg(raw_deg: float) -> float:
    """Fold an arbitrary degree heading onto the half-open interval (-180, 180]."""
    wrapped = (float(raw_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def _has_calibration(view: CameraFrame) -> bool:
    return view.intrinsics is not None and view.extrinsics is not None


def _scale_is_plausible(factor: float) -> bool:
    lo, hi = _VALID_SCALE_BOUNDS
    return lo <= factor <= hi


def _require_optics(view: CameraFrame, message: str) -> tuple[np.ndarray, np.ndarray]:
    if view.intrinsics is None or view.extrinsics is None:
        raise VisionError(message)
    return view.intrinsics, view.extrinsics


def _plane_ray_depths(
    view: CameraFrame,
    cols: np.ndarray,
    rows: np.ndarray,
    elevation_z: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    world_dirs = mv.camera_rays(view.intrinsics, cols, rows) @ view.extrinsics[:3, :3].T
    origin = view.extrinsics[:3, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        depths = (elevation_z - float(origin[2])) / world_dirs[:, 2]
    return origin, world_dirs, depths


def _points_inside_bounds(xy_coords: np.ndarray, bounds: _Bounds2D) -> np.ndarray:
    (xmin, xmax), (ymin, ymax) = bounds
    return (
        (xy_coords[:, 0] >= xmin)
        & (xy_coords[:, 0] <= xmax)
        & (xy_coords[:, 1] >= ymin)
        & (xy_coords[:, 1] <= ymax)
    )


def _visible_pixel_mask(
    uv_coords: np.ndarray,
    cam_depths: np.ndarray,
    height: int,
    width: int,
    *,
    border_px: float = 0.0,
    z_floor: float = _MIN_RELIABLE_Z_M,
    z_ceil: float | None = None,
) -> np.ndarray:
    mask = (
        np.isfinite(cam_depths)
        & (cam_depths > z_floor)
        & (uv_coords[:, 0] >= border_px)
        & (uv_coords[:, 0] < width - border_px)
        & (uv_coords[:, 1] >= border_px)
        & (uv_coords[:, 1] < height - border_px)
    )
    if z_ceil is not None:
        mask &= cam_depths < z_ceil
    return mask


def _pixel_indices(uv_coords: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    col_i = np.clip(np.round(uv_coords[:, 0]).astype(np.intp), 0, width - 1)
    row_i = np.clip(np.round(uv_coords[:, 1]).astype(np.intp), 0, height - 1)
    return col_i, row_i


def _pick_mask_for_pixel(candidates: Sequence[Mask], target_uv: Sequence[float] | None = None) -> Mask:
    if not candidates:
        raise VisionError("no segmentation mask matched query")
    if target_uv is None:
        return candidates[0]
    tx, ty = float(target_uv[0]), float(target_uv[1])
    ix, iy = int(round(tx)), int(round(ty))
    overlapping = [
        item
        for item in candidates
        if 0 <= iy < item.binary.shape[0]
        and 0 <= ix < item.binary.shape[1]
        and bool(item.binary[iy, ix])
    ]
    if overlapping:
        return min(overlapping, key=lambda item: (item.area, -item.score))

    def _center_gap(item: Mask) -> float:
        bx_mid = 0.5 * (item.box_xyxy[0] + item.box_xyxy[2])
        by_mid = 0.5 * (item.box_xyxy[1] + item.box_xyxy[3])
        return float(math.hypot(bx_mid - tx, by_mid - ty))

    return min(candidates, key=_center_gap)


def _strip_ego_occlusion(binary: np.ndarray, ego_mask: np.ndarray) -> tuple[np.ndarray, int]:
    dominant = mv.largest_component(binary)
    if not np.any(ego_mask):
        return dominant, 0
    total_px = int(np.count_nonzero(dominant))
    exposed = dominant & (~ego_mask)
    exposed_px = int(np.count_nonzero(exposed))
    if exposed_px < max(12, int(0.15 * total_px)):
        return dominant, 0
    return mv.largest_component(exposed), total_px - exposed_px


def _fit_depth_alignment(
    source_depth: np.ndarray,
    sample_rows: np.ndarray,
    sample_cols: np.ndarray,
    anchor_depths: np.ndarray,
) -> _DepthPair | None:
    if len(anchor_depths) < 4:
        return None
    height, width = source_depth.shape
    rr = np.clip(np.round(sample_rows).astype(np.intp), 0, height - 1)
    cc = np.clip(np.round(sample_cols).astype(np.intp), 0, width - 1)
    measured = source_depth[rr, cc]
    valid = (
        np.isfinite(measured)
        & (measured > _MIN_RELIABLE_Z_M)
        & np.isfinite(anchor_depths)
        & (anchor_depths > _MIN_RELIABLE_Z_M)
    )
    z_meas, z_ref = measured[valid], anchor_depths[valid]
    if len(z_meas) < 4:
        return None

    scale_samples = z_ref / z_meas
    median_scale = float(np.median(scale_samples))
    if not _scale_is_plausible(median_scale):
        return None
    consistent = np.abs(scale_samples - median_scale) <= 0.12 * median_scale
    if int(consistent.sum()) < 4:
        return None
    kept_m, kept_r = z_meas[consistent], z_ref[consistent]
    base_err = float(np.median(np.abs(median_scale * kept_m - kept_r)))

    # Switch to a linear fit only when depth relief spans enough range with low conditioning.
    spread = float(np.percentile(kept_m, 90) - np.percentile(kept_m, 10))
    if len(kept_m) >= 6 and spread >= 0.08:
        design = np.column_stack([kept_m, np.ones_like(kept_m)])
        if np.linalg.cond(design) < 80.0:
            slope, bias = (float(v) for v in np.linalg.lstsq(design, kept_r, rcond=None)[0])
            lin_err = float(np.median(np.abs(slope * kept_m + bias - kept_r)))
            if _scale_is_plausible(slope) and abs(bias) <= 0.15 and lin_err <= base_err + 0.002:
                adjusted = slope * source_depth + bias
                adjusted[adjusted <= 0.02] = np.nan
                return adjusted, {
                    "scale": round(slope, 4),
                    "offset": round(bias, 4),
                    "inliers": int(len(kept_m)),
                    "med_err_mm": round(lin_err * 1000.0, 2),
                    "scene_source": "stereo_affine",
                }

    scaled = median_scale * source_depth
    return scaled, {
        "scale": round(median_scale, 4),
        "inliers": int(len(kept_m)),
        "med_err_mm": round(base_err * 1000.0, 2),
        "scene_source": "stereo_scale",
    }


def _box_iou_from_percentiles(
    u_pts: np.ndarray,
    v_pts: np.ndarray,
    ref_bounds: tuple[float, float, float, float],
    ref_area: float,
) -> float:
    ref_u0, ref_u1, ref_v0, ref_v1 = ref_bounds
    pu0, pu1 = float(np.percentile(u_pts, 5)), float(np.percentile(u_pts, 95))
    pv0, pv1 = float(np.percentile(v_pts, 5)), float(np.percentile(v_pts, 95))
    ov_w = max(0.0, min(ref_u1, pu1) - max(ref_u0, pu0) + 1.0)
    ov_h = max(0.0, min(ref_v1, pv1) - max(ref_v0, pv0) + 1.0)
    shared = ov_w * ov_h
    proj_area = max(1.0, (pu1 - pu0 + 1.0) * (pv1 - pv0 + 1.0))
    return shared / max(1.0, ref_area + proj_area - shared)


def _score_ray_shift(
    delta_z: float,
    anchor_origin: np.ndarray,
    unit_rays_world: np.ndarray,
    base_depths: np.ndarray,
    peer: CameraFrame,
    peer_robot: np.ndarray,
    peer_exact: np.ndarray,
    peer_dilated: np.ndarray,
    *,
    peer_bounds: tuple[float, float, float, float],
    peer_area: float,
    blend_box_iou: bool,
    min_projected: int,
) -> tuple[float, float, float]:
    shifted_z = base_depths + delta_z
    if np.any(shifted_z <= _MIN_RELIABLE_Z_M):
        return _INVALID_SHIFT
    world_try = anchor_origin + shifted_z[:, None] * unit_rays_world
    proj_uv, proj_z = mv.project_world_points(peer.intrinsics, peer.extrinsics, world_try)
    ph, pw = peer.shape
    vis = _visible_pixel_mask(proj_uv, proj_z, ph, pw, z_floor=_MIN_RELIABLE_Z_M)
    if int(vis.sum()) < min_projected:
        return _INVALID_SHIFT
    ui, vi = _pixel_indices(proj_uv[vis], pw, ph)
    clear = ~peer_robot[vi, ui]
    if int(clear.sum()) < 8:
        return _INVALID_SHIFT
    u_ok, v_ok = ui[clear], vi[clear]
    exact_hit = float(peer_exact[v_ok, u_ok].mean())
    dil_hit = float(peer_dilated[v_ok, u_ok].mean())
    if blend_box_iou:
        iou = _box_iou_from_percentiles(u_ok, v_ok, peer_bounds, peer_area)
        raw_score = 0.70 * exact_hit + 0.30 * iou
    else:
        raw_score = 0.85 * exact_hit + 0.15 * dil_hit
    penalty = 0.05 * (delta_z / 0.05) ** 2
    return raw_score - penalty, exact_hit, dil_hit


def _optimize_ray_shift(
    anchor_origin: np.ndarray,
    unit_rays_world: np.ndarray,
    base_depths: np.ndarray,
    peer: CameraFrame,
    peer_robot: np.ndarray,
    peer_exact: np.ndarray,
    peer_dilated: np.ndarray,
    peer_bounds: tuple[float, float, float, float],
    peer_area: float,
    blend_box_iou: bool,
) -> tuple[float, bool]:
    min_proj = max(8, int(0.30 * len(base_depths)))
    kwargs = dict(
        anchor_origin=anchor_origin,
        unit_rays_world=unit_rays_world,
        base_depths=base_depths,
        peer=peer,
        peer_robot=peer_robot,
        peer_exact=peer_exact,
        peer_dilated=peer_dilated,
        peer_bounds=peer_bounds,
        peer_area=peer_area,
        blend_box_iou=blend_box_iou,
        min_projected=min_proj,
    )
    baseline = _score_ray_shift(0.0, **kwargs)
    if baseline[1] >= 0.94:
        return 0.0, False
    best_score, best_exact, best_dil = baseline
    best_shift = 0.0
    for candidate in np.linspace(-0.045, 0.045, 19):
        step = float(candidate)
        trial = _score_ray_shift(step, **kwargs)
        if trial[0] > best_score:
            best_score, best_exact, best_dil = trial
            best_shift = step
    for candidate in np.linspace(best_shift - 0.005, best_shift + 0.005, 11):
        step = float(candidate)
        trial = _score_ray_shift(step, **kwargs)
        if trial[0] > best_score:
            best_score, best_exact, best_dil = trial
            best_shift = step
    accepted = (
        best_score >= baseline[0] + 0.04
        and best_exact >= baseline[1] + 0.03
        and 0.55 <= best_dil
    )
    return (best_shift, True) if accepted else (0.0, False)


def _summarize_cloud(world_pts: np.ndarray, floor_z: float) -> _CloudStats:
    peak_z = float(np.percentile(world_pts[:, 2], 88))
    elevation_span = max(0.0, peak_z - floor_z)
    band_cutoff = peak_z - max(0.015, 0.35 * elevation_span)
    crown_pts = world_pts[world_pts[:, 2] >= band_cutoff]
    if len(crown_pts) < 6:
        crown_pts = world_pts
    obb = mv.min_area_rect_2d(crown_pts[:, :2])
    cx, cy = float(obb.center[0]), float(obb.center[1])
    centroid = np.array([cx, cy, floor_z + 0.5 * elevation_span], dtype=np.float64)
    heading = _normalize_heading_deg(obb.angle_deg + 90.0)
    is_circular = bool(obb.length <= 1.22 * max(obb.width, 1e-4))
    theta = math.radians(obb.angle_deg)
    half_span = 0.5 * float(obb.length)
    dx, dy = half_span * math.cos(theta), half_span * math.sin(theta)
    end_neg = [round(cx - dx, 4), round(cy - dy, 4), round(peak_z, 4)]
    end_pos = [round(cx + dx, 4), round(cy + dy, 4), round(peak_z, 4)]
    low_z = float(np.percentile(world_pts[:, 2], 10))
    lo_corner = np.percentile(world_pts, 5, axis=0)
    hi_corner = np.percentile(world_pts, 95, axis=0)
    return _CloudStats(
        centroid=centroid,
        top_elevation=peak_z,
        vertical_span=elevation_span,
        footprint=obb,
        grasp_heading_deg=heading,
        circular_profile=is_circular,
        axis_endpoints=(end_neg, end_pos),
        floor_elevation=low_z,
        box_lo=lo_corner,
        box_hi=hi_corner,
    )


def _rasterize_clearance_grid(
    world_pts: np.ndarray,
    support_z: float,
    x_span: tuple[float, float],
    y_span: tuple[float, float],
    cell_m: float = _GRID_CELL_M,
) -> tuple[np.ndarray, np.ndarray, float, float, int, int]:
    gx_min, gx_max = float(x_span[0]), float(x_span[1])
    gy_min, gy_max = float(y_span[0]), float(y_span[1])
    cols = max(4, int(round((gx_max - gx_min) / cell_m)))
    rows = max(4, int(round((gy_max - gy_min) / cell_m)))
    inside = (
        (world_pts[:, 0] >= gx_min)
        & (world_pts[:, 0] < gx_max)
        & (world_pts[:, 1] >= gy_min)
        & (world_pts[:, 1] < gy_max)
    )
    scoped = world_pts[inside]
    if len(scoped) < 20:
        raise VisionError("insufficient workspace depth samples")
    ci = np.clip(((scoped[:, 0] - gx_min) / cell_m).astype(np.intp), 0, cols - 1)
    ri = np.clip(((scoped[:, 1] - gy_min) / cell_m).astype(np.intp), 0, rows - 1)
    observed = np.zeros((rows, cols), dtype=bool)
    blocked = np.zeros((rows, cols), dtype=bool)
    observed[ri, ci] = True
    raised = scoped[:, 2] > (support_z + 0.014)
    blocked[ri[raised], ci[raised]] = True
    return observed, blocked, gx_min, gy_min, cols, rows


def _nearest_clearance_m(
    query_xy: np.ndarray,
    obstacle_xy: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    if len(obstacle_xy) == 0:
        return np.full(len(query_xy), 0.25, dtype=np.float64)
    clearances = np.full(len(query_xy), 1.0, dtype=np.float64)
    for offset in range(0, len(query_xy), chunk_size):
        slice_xy = query_xy[offset : offset + chunk_size]
        diff = slice_xy[:, None, :] - obstacle_xy[None, :, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        clearances[offset : offset + len(slice_xy)] = np.sqrt(np.min(dist_sq, axis=1))
    return clearances


class SceneEstimator:
    """Fuses open-vocabulary masks, stereo tie points, and depth into metric 3D poses."""

    def __init__(
        self,
        segmenter: MaskProvider,
        depth_source: DepthProvider | None = None,
        *,
        table_z: float | None = None,
        workspace_xy: _Bounds2D | None = None,
        kinematic_model: Any | None = None,
    ) -> None:
        self.segmenter = segmenter
        self.depth_source = depth_source
        self.table_z: float | None = None if table_z is None else float(table_z)
        self.workspace_xy: _Bounds2D = workspace_xy or _DEFAULT_WORKSPACE
        self.kinematic_model = kinematic_model
        self._depth_memo = _BoundedLru(maxsize=16)
        self._ego_mask_memo = _BoundedLru(maxsize=32)

    # --- lifecycle & cache controls ---

    def clear_cache(self) -> None:
        self._depth_memo.clear()
        self._ego_mask_memo.clear()

    def set_support_plane(
        self,
        table_z: float,
        workspace_xy: _Bounds2D | None = None,
    ) -> None:
        elevation = float(table_z)
        if math.isfinite(elevation):
            self.table_z = elevation
        if workspace_xy is not None:
            self.workspace_xy = workspace_xy
        self._depth_memo.clear()

    # --- high-level object & surface queries ---

    def locate(
        self,
        obs: Observation,
        query: str,
        *,
        camera: str = "head",
        pixel: Sequence[float] | None = None,
        support_z: float | None = None,
        min_score: float = 0.40,
        stereo_refine: bool = True,
        multiview_carve: bool = True,
    ) -> DetectedObject3D:
        """Detect and measure the top matching object inside the requested camera."""
        view, target_mask = self.prepare_mask(
            obs, camera, query, pixel=pixel, support_z=support_z, min_score=min_score
        )
        return self.measure_mask(
            obs,
            view,
            target_mask,
            query=query,
            min_score=min_score,
            use_stereo_refinement=stereo_refine,
            use_multiview_carving=multiview_carve,
        )

    def locate_all(
        self,
        obs: Observation,
        query: str,
        *,
        camera: str = "head",
        support_z: float | None = None,
        min_score: float = 0.35,
        max_instances: int = 8,
        stereo_refine: bool = True,
        multiview_carve: bool = True,
    ) -> list[tuple[Mask, DetectedObject3D]]:
        """Measure all matching masks left-to-right in image coordinates."""
        frame = self._require_camera(obs, camera)
        detections = self.segmenter.segment(frame, query, min_score=min_score)
        if not detections:
            return []
        calibrated = self._build_view(obs, frame, support_z=support_z)
        cap = max(1, int(max_instances))
        sorted_masks = sorted(
            detections[:cap],
            key=lambda item: 0.5 * (item.box_xyxy[0] + item.box_xyxy[2]),
        )
        measured: list[tuple[Mask, DetectedObject3D]] = []
        for candidate in sorted_masks:
            try:
                est = self.measure_mask(
                    obs,
                    calibrated,
                    candidate,
                    query=query,
                    min_score=min_score,
                    use_stereo_refinement=stereo_refine,
                    use_multiview_carving=multiview_carve,
                )
            except VisionError:
                continue
            measured.append((candidate, est))
        return measured

    def stereo_locate(
        self,
        obs: Observation,
        query: str,
        *,
        camera: str | None = None,
        pixel: Sequence[float] | None = None,
        support_z: float | None = None,
        min_score: float = 0.40,
    ) -> DetectedObject3D:
        """Probe cameras sequentially with stereo refinement enabled."""
        sequence = (camera,) if camera is not None else ("head", "left_wrist", "right_wrist")
        failure: Exception | None = None
        for idx, cam_name in enumerate(sequence):
            if cam_name not in obs.cameras:
                continue
            try:
                return self.locate(
                    obs,
                    query,
                    camera=cam_name,
                    pixel=pixel if idx == 0 else None,
                    support_z=support_z,
                    min_score=min_score,
                    stereo_refine=True,
                )
            except VisionError as exc:
                failure = exc
        raise VisionError(f"localize_stereo failed for {query!r}: {failure}")

    def find_clear_surface(
        self,
        obs: Observation,
        *,
        near_xyz: Sequence[float] | None = None,
        radius_m: float = 0.055,
        camera: str = "head",
        x_bounds: tuple[float, float] = (-0.42, 0.42),
        y_bounds: tuple[float, float] = (-0.34, 0.22),
    ) -> dict[str, Any]:
        """Return a collision-free patch coordinate on the active support plane."""
        frame = self._require_camera(obs, camera)
        if not _has_calibration(frame):
            raise VisionError(f"camera {camera!r} lacks calibration")
        floor_z = float(self.table_z if self.table_z is not None else 0.0)
        depth_field, depth_meta = self.calibrated_scene_depth(obs, frame)
        ego = self.robot_mask(obs, frame)
        height, width = frame.shape
        grid_r, grid_c = np.meshgrid(
            np.arange(8, height - 8, 4),
            np.arange(8, width - 8, 4),
            indexing="ij",
        )
        rf, cf = grid_r.ravel(), grid_c.ravel()
        sampled_z = depth_field[rf, cf]
        usable = np.isfinite(sampled_z) & (sampled_z > 0.05) & (sampled_z < _SCENE_DEPTH_CAP_M) & (~ego[rf, cf])
        if int(usable.sum()) < 30:
            raise VisionError("insufficient unoccluded depth samples to map clear surface")
        cloud = mv.unproject_depth_pixels(frame.intrinsics, frame.extrinsics, rf[usable], cf[usable], sampled_z[usable])

        observed, blocked, gx_min, gy_min, _, _ = _rasterize_clearance_grid(
            cloud, floor_z, x_bounds, y_bounds, _GRID_CELL_M
        )
        req_radius = float(radius_m)
        pad_cells = max(1, int(math.ceil(req_radius / _GRID_CELL_M)))
        free_cells = observed & (~mv.binary_dilate(blocked, pad_cells))
        if not np.any(free_cells):
            free_cells = observed & (~mv.binary_dilate(blocked, max(1, pad_cells - 2)))
        if not np.any(free_cells):
            return {"status": "none_found", "support_z": round(floor_z, 4), "radius_m": round(req_radius, 4)}

        fy, fx = np.nonzero(free_cells)
        free_xy = np.column_stack([gx_min + (fx + 0.5) * _GRID_CELL_M, gy_min + (fy + 0.5) * _GRID_CELL_M])
        oy, ox = np.nonzero(blocked)
        obs_xy = (
            np.column_stack([gx_min + (ox + 0.5) * _GRID_CELL_M, gy_min + (oy + 0.5) * _GRID_CELL_M])
            if len(ox) > 0
            else np.empty((0, 2), dtype=np.float64)
        )
        gaps = _nearest_clearance_m(free_xy, obs_xy)
        if near_xyz is not None:
            anchor_xy = np.asarray(near_xyz[:2], dtype=np.float64)
            travel = np.linalg.norm(free_xy - anchor_xy[None, :], axis=1)
            cost = travel - 0.35 * np.minimum(gaps, req_radius + 0.04)
            chosen = int(np.argmin(cost))
        else:
            chosen = int(np.argmax(gaps))
        target_xy = free_xy[chosen]
        return {
            "status": "found",
            "xyz": [round(float(target_xy[0]), 4), round(float(target_xy[1]), 4), round(floor_z, 4)],
            "clearance_m": round(float(gaps[chosen]), 4),
            "requested_radius_m": round(req_radius, 4),
            "depth_source": depth_meta.get("scene_source"),
        }

    # --- calibration, projection & per-mask estimation ---

    def robot_mask(
        self,
        obs: Observation,
        frame: CameraFrame,
        *,
        margin_px: int | None = None,
    ) -> np.ndarray:
        """Return a cached projection mask over robot links visible in ``frame``."""
        if self.kinematic_model is None or not _has_calibration(frame):
            return np.zeros(frame.shape, dtype=bool)
        memo_key = (obs.obs_id, frame.name, margin_px, array_digest(frame.extrinsics))
        return self._ego_mask_memo.get(
            memo_key,
            lambda: render_robot_mask(self.kinematic_model, obs, frame, margin_px=margin_px),
        )

    def ray_plane_point(
        self,
        frame: CameraFrame,
        uv: Sequence[float],
        plane_z: float,
    ) -> np.ndarray | None:
        """Intersect a back-projected camera ray with the horizontal plane z = plane_z."""
        if not _has_calibration(frame):
            return None
        px_u = np.array([float(uv[0])])
        px_v = np.array([float(uv[1])])
        origins, directions = mv.world_rays(frame.intrinsics, frame.extrinsics, px_u, px_v)
        anchor = np.array([0.0, 0.0, float(plane_z)], dtype=np.float64)
        intersections, ok_flags = mv.ray_plane_intersect(origins, directions, anchor, (0.0, 0.0, 1.0))
        if not bool(ok_flags[0]) or not np.all(np.isfinite(intersections[0])):
            return None
        return intersections[0]

    def calibrate_support_plane(self, obs: Observation) -> dict[str, Any] | None:
        """Refine tabletop elevation from low-percentile stereo points inside workspace bounds."""
        head = obs.cameras.get("head")
        if head is None or not _has_calibration(head):
            return None
        peers = self._gather_peer_views(obs, head)
        if not peers:
            return None
        head_ego = self.robot_mask(obs, head)
        peer_ego = {view.name: self.robot_mask(obs, view) for view in peers}
        _, _, _, triangulated = mv.stereo_tie_points(
            head,
            peers,
            ref_exclude_mask=head_ego,
            other_exclude_masks=peer_ego,
            target_count=32,
            max_candidates=96,
        )
        if len(triangulated) < 6:
            return None
        ws_pts = triangulated[_points_inside_bounds(triangulated[:, :2], self.workspace_xy)]
        if len(ws_pts) < 6:
            return None
        # Anchor near the 10th percentile so objects on the surface do not bias the estimate up.
        p10_z = float(np.percentile(ws_pts[:, 2], 10))
        band = np.abs(ws_pts[:, 2] - p10_z) <= 0.012
        inlier_count = int(band.sum())
        if inlier_count < 5:
            return None
        candidate_z = float(np.median(ws_pts[band, 2]))
        if self.table_z is not None:
            if candidate_z > self.table_z + 0.006 or candidate_z < self.table_z - 0.015:
                return None
        self.table_z = candidate_z
        self._depth_memo.clear()
        return {"support_z": round(candidate_z, 4), "inliers": inlier_count, "source": "multi_view_stereo"}

    def calibrated_scene_depth(self, obs: Observation, frame: CameraFrame) -> _DepthPair:
        """Return cached metric scene depth for ``frame`` using stereo, cross-view, or plane cues."""
        if not _has_calibration(frame):
            raise VisionError(f"camera {frame.name!r} lacks optical calibration")
        peers = self._gather_peer_views(obs, frame)
        peer_digest = tuple((p.name, array_digest(p.rgb), array_digest(p.extrinsics)) for p in peers)
        mode_tag = "rgb_only" if self.depth_source is None else "rgbd"
        rounded_table = None if self.table_z is None else round(self.table_z, 4)
        cache_key = (
            mode_tag,
            obs.obs_id,
            frame.name,
            array_digest(frame.rgb),
            array_digest(frame.extrinsics),
            peer_digest,
            rounded_table,
        )
        return self._depth_memo.get(cache_key, lambda: self._anchor_depth_map(obs, frame, peers))

    def prepare_mask(
        self,
        obs: Observation,
        camera: str,
        query: str,
        *,
        pixel: Sequence[float] | None = None,
        support_z: float | None = None,
        min_score: float = 0.40,
    ) -> tuple[CalibratedView, Mask]:
        frame = self._require_camera(obs, camera)
        detections = self.segmenter.segment(frame, query, min_score=min_score)
        chosen = _pick_mask_for_pixel(detections, target_uv=pixel)
        view = self._build_view(obs, frame, support_z=support_z)
        return view, chosen

    def measure_mask(
        self,
        obs: Observation,
        prep: CalibratedView,
        mask: Mask,
        *,
        query: str | None = None,
        min_score: float = 0.40,
        use_stereo_refinement: bool = True,
        use_multiview_carving: bool = True,
    ) -> DetectedObject3D:
        """Convert one segmented mask within a calibrated view into a 3D object estimate."""
        frame = prep.frame
        intrinsics, extrinsics = _require_optics(frame, f"camera {frame.name!r} lacks calibration")
        ego = self.robot_mask(obs, frame)
        clean_mask, stripped_px = _strip_ego_occlusion(mask.binary, ego)
        shrunk = mv.binary_erode(clean_mask, 2)
        sample_region = shrunk if int(np.count_nonzero(shrunk)) >= 12 else clean_mask
        rows, cols = np.nonzero(sample_region)
        if len(rows) < 4:
            raise VisionError(f"mask too small ({len(rows)} px)")

        depth_copy = prep.depth.copy()
        info = dict(prep.meta)
        if stripped_px > 0:
            info["occlusion_masked_px"] = stripped_px
        if use_stereo_refinement:
            self._apply_local_stereo_offset(obs, frame, sample_region, ego, depth_copy, info)

        raw_z = depth_copy[rows, cols]
        good = np.isfinite(raw_z) & (raw_z > _MIN_RELIABLE_Z_M) & (raw_z < _SCENE_DEPTH_CAP_M)
        if int(good.sum()) < 4:
            raise VisionError("insufficient valid depth samples inside object mask")
        rv, cv, zv = rows[good], cols[good], raw_z[good]
        if use_multiview_carving and query:
            cloud, carve_info = self._carve_with_peer_views(obs, frame, rv, cv, zv, query, min_score=min_score)
            info.update(carve_info)
        else:
            cloud = mv.unproject_depth_pixels(intrinsics, extrinsics, rv, cv, zv)
            info.setdefault("views_confirmed", 1)

        floor_z = float(prep.support_z)
        stats = _summarize_cloud(cloud, floor_z)
        payload = {
            **info,
            "min_z": round(stats.floor_elevation, 4),
            "endpoint_a_xyz": stats.axis_endpoints[0],
            "endpoint_b_xyz": stats.axis_endpoints[1],
            "bbox_min_xyz": [round(float(val), 4) for val in stats.box_lo],
            "bbox_max_xyz": [round(float(val), 4) for val in stats.box_hi],
            "mask_score": round(mask.score, 3),
            "mask_pixels": mask.area,
            "is_round": stats.circular_profile,
        }
        return DetectedObject3D(
            center_xyz=stats.centroid,
            top_z=stats.top_elevation,
            height_m=stats.vertical_span,
            length_m=stats.footprint.length,
            width_m=stats.footprint.width,
            long_axis_deg=stats.footprint.angle_deg,
            grasp_yaw_deg=stats.grasp_heading_deg,
            support_z=floor_z,
            camera=frame.name,
            meta=payload,
        )

    # --- private scene & depth helpers ---

    def _require_camera(self, obs: Observation, camera: str) -> CameraFrame:
        if camera not in obs.cameras:
            raise VisionError(f"unknown camera {camera!r}")
        return obs.cameras[camera]

    def _build_view(self, obs: Observation, frame: CameraFrame, *, support_z: float | None) -> CalibratedView:
        depth_arr, depth_info = self.calibrated_scene_depth(obs, frame)
        base_z = float(support_z) if support_z is not None else float(self.table_z if self.table_z is not None else 0.0)
        return CalibratedView(frame=frame, depth=depth_arr, meta=depth_info, support_z=base_z)

    def _gather_peer_views(self, obs: Observation, anchor: CameraFrame) -> list[CameraFrame]:
        peers: list[CameraFrame] = []
        if anchor.extrinsics is None:
            return peers
        anchor_pos = anchor.extrinsics[:3, 3]
        for label, other in obs.cameras.items():
            if label == anchor.name or not _has_calibration(other):
                continue
            sep_m = float(np.linalg.norm(other.extrinsics[:3, 3] - anchor_pos))
            if sep_m >= _MIN_BASELINE_M:
                peers.append(other)
        return peers

    def _anchor_depth_map(self, obs: Observation, frame: CameraFrame, peers: list[CameraFrame]) -> _DepthPair:
        if self.depth_source is None:
            return self._synthesize_planar_depth(obs, frame, peers)
        raw_in = self.depth_source.depth(frame)
        if raw_in is None:
            raise VisionError(f"depth source returned None for camera {frame.name!r}")
        raw_arr = np.asarray(raw_in, dtype=np.float64)
        if peers:
            ego_ref = self.robot_mask(obs, frame)
            ego_peers = {p.name: self.robot_mask(obs, p) for p in peers}
            rs, cs, zs, _ = mv.stereo_tie_points(
                frame,
                peers,
                ref_exclude_mask=ego_ref,
                other_exclude_masks=ego_peers,
                target_count=20,
                max_candidates=80,
            )
            stereo_fit = _fit_depth_alignment(raw_arr, rs, cs, zs)
            if stereo_fit is not None:
                return stereo_fit
        if frame.name != "head":
            propagated = self._transfer_head_scale(obs, frame, raw_arr)
            if propagated is not None:
                return propagated
        plane_fit = self._estimate_plane_scale(obs, frame, raw_arr)
        if plane_fit is not None:
            factor, support_count = plane_fit
            return factor * raw_arr, {
                "scene_source": "table_scale",
                "scale": round(factor, 4),
                "inliers": support_count,
            }
        return raw_arr, {"scene_source": "unanchored"}

    def _estimate_plane_scale(
        self,
        obs: Observation,
        frame: CameraFrame,
        raw_arr: np.ndarray,
    ) -> tuple[float, int] | None:
        if self.table_z is None or not _has_calibration(frame):
            return None
        height, width = frame.shape
        rr, cc = np.meshgrid(
            np.linspace(12, height - 12, 24, dtype=int),
            np.linspace(12, width - 12, 32, dtype=int),
            indexing="ij",
        )
        rf, cf = rr.ravel(), cc.ravel()
        clear_px = ~self.robot_mask(obs, frame)[rf, cf]
        z_meas = raw_arr[rf, cf]
        cam_origin, world_dirs, expected_z = _plane_ray_depths(frame, cf, rf, self.table_z)
        admissible = (
            clear_px
            & np.isfinite(z_meas)
            & (z_meas > 0.05)
            & np.isfinite(expected_z)
            & (expected_z > 0.05)
            & (expected_z < _SCENE_DEPTH_CAP_M)
            & (world_dirs[:, 2] < -0.15)
        )
        if int(admissible.sum()) < 24:
            return None
        hit_xy = cam_origin[:2] + expected_z[admissible, None] * world_dirs[admissible, :2]
        inside = _points_inside_bounds(hit_xy, self.workspace_xy)
        if int(inside.sum()) < 20:
            return None
        ratios = expected_z[admissible][inside] / z_meas[admissible][inside]
        # Background plane points sit near the high ratio quantile relative to elevated clutter.
        p80 = float(np.percentile(ratios, 80))
        cluster = np.abs(ratios - p80) <= 0.06 * p80
        count = int(cluster.sum())
        if count < 14:
            return None
        factor = float(np.median(ratios[cluster]))
        return (factor, count) if _scale_is_plausible(factor) else None

    def _transfer_head_scale(self, obs: Observation, frame: CameraFrame, raw_arr: np.ndarray) -> _DepthPair | None:
        """Propagate metric scale from the calibrated head camera via a coarse Z-buffer."""
        if frame.name == "head" or "head" not in obs.cameras or not _has_calibration(frame):
            return None
        head_cam = obs.cameras["head"]
        if not _has_calibration(head_cam):
            return None
        head_z, head_info = self.calibrated_scene_depth(obs, head_cam)
        if head_info.get("scene_source") == "unanchored":
            return None
        hh, hw = head_cam.shape
        rr, cc = np.meshgrid(np.arange(8, hh - 8, 4), np.arange(8, hw - 8, 4), indexing="ij")
        rf, cf = rr.ravel(), cc.ravel()
        zh = head_z[rf, cf]
        good = np.isfinite(zh) & (zh > 0.05) & (zh < 2.0)
        if int(good.sum()) < 40:
            return None
        pts_world = mv.unproject_depth_pixels(head_cam.intrinsics, head_cam.extrinsics, rf[good], cf[good], zh[good])
        uv_t, z_t = mv.project_world_points(frame.intrinsics, frame.extrinsics, pts_world)
        fh, fw = frame.shape
        vis = _visible_pixel_mask(uv_t, z_t, fh, fw, border_px=4.0, z_floor=_MIN_RELIABLE_Z_M, z_ceil=1.5)
        if int(vis.sum()) < 24:
            return None
        ui = np.round(uv_t[vis, 0]).astype(np.intp)
        vi = np.round(uv_t[vis, 1]).astype(np.intp)
        coarse_z: dict[tuple[int, int], float] = {}
        for px_u, px_v, depth_val in zip(ui, vi, z_t[vis]):
            bin_key = (int(px_v // 4), int(px_u // 4))
            existing = coarse_z.get(bin_key)
            if existing is None or depth_val < existing:
                coarse_z[bin_key] = float(depth_val)
        if len(coarse_z) < 12:
            return None
        samples: list[float] = []
        for (bv, bu), pred_z in coarse_z.items():
            obs_z = float(raw_arr[min(fh - 1, bv * 4), min(fw - 1, bu * 4)])
            if math.isfinite(obs_z) and obs_z > _MIN_RELIABLE_Z_M:
                samples.append(pred_z / obs_z)
        if len(samples) < 12:
            return None
        ratio_vec = np.asarray(samples, dtype=np.float64)
        factor = float(np.median(ratio_vec))
        if not _scale_is_plausible(factor):
            return None
        if float(np.median(np.abs(ratio_vec - factor))) > 0.14 * factor:
            return None
        return factor * raw_arr, {
            "scene_source": "cross_view_head",
            "scale": round(factor, 4),
            "inliers": len(samples),
        }

    def _synthesize_planar_depth(self, obs: Observation, frame: CameraFrame, peers: list[CameraFrame]) -> _DepthPair:
        if not _has_calibration(frame):
            raise VisionError(f"camera {frame.name!r} lacks calibration")
        height, width = frame.shape
        plane_z = 0.0 if self.table_z is None else float(self.table_z)
        grid_c, grid_r = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        _, _, raw_z = _plane_ray_depths(frame, grid_c.ravel(), grid_r.ravel(), plane_z)
        field = np.where(np.isfinite(raw_z) & (raw_z > _MIN_RELIABLE_Z_M) & (raw_z < 2.5), raw_z, np.nan).reshape(
            height, width
        )
        if peers:
            ego_ref = self.robot_mask(obs, frame)
            ego_peers = {p.name: self.robot_mask(obs, p) for p in peers}
            rs, cs, zs, _ = mv.stereo_tie_points(
                frame,
                peers,
                prior_depth=field,
                ref_exclude_mask=ego_ref,
                other_exclude_masks=ego_peers,
                target_count=24,
            )
            if len(zs) >= 4:
                for row_f, col_f, depth_f in zip(rs, cs, zs):
                    r_lo, r_hi = max(0, int(row_f) - 6), min(height, int(row_f) + 7)
                    c_lo, c_hi = max(0, int(col_f) - 6), min(width, int(col_f) + 7)
                    tile = field[r_lo:r_hi, c_lo:c_hi]
                    val = float(depth_f)
                    field[r_lo:r_hi, c_lo:c_hi] = np.where(np.isfinite(tile), np.minimum(tile, val), val)
                return field, {"scene_source": "stereo_planar", "stereo_inliers": int(len(zs))}
        return field, {"scene_source": "planar_only", "stereo_inliers": 0}

    def _apply_local_stereo_offset(
        self,
        obs: Observation,
        frame: CameraFrame,
        sample_region: np.ndarray,
        ego_mask: np.ndarray,
        depth_buf: np.ndarray,
        info: dict[str, Any],
    ) -> None:
        peers = self._gather_peer_views(obs, frame)
        if not peers:
            return
        ego_peers = {p.name: self.robot_mask(obs, p) for p in peers}
        rs, cs, zs, _ = mv.stereo_tie_points(
            frame,
            peers,
            prior_depth=depth_buf,
            mask=sample_region,
            ref_exclude_mask=ego_mask,
            other_exclude_masks=ego_peers,
            target_count=10,
            max_candidates=32,
            grid_rows=3,
            grid_cols=3,
        )
        if len(zs) < 3:
            return
        est_z = depth_buf[rs.astype(np.intp), cs.astype(np.intp)]
        ok = np.isfinite(est_z) & (est_z > _MIN_RELIABLE_Z_M)
        if int(ok.sum()) < 3:
            return
        bias = float(np.median(zs[ok] - est_z[ok]))
        if abs(bias) <= 0.08:
            depth_buf[sample_region] = depth_buf[sample_region] + bias
            info["object_stereo_shift_mm"] = round(bias * 1000.0, 2)

    def _match_peer_silhouette(
        self,
        obs: Observation,
        peer: CameraFrame,
        query: str,
        min_score: float,
        center_world: np.ndarray,
        sub_world: np.ndarray,
    ) -> tuple[Mask, np.ndarray, np.ndarray] | None:
        if not _has_calibration(peer):
            return None
        ph, pw = peer.shape
        uv_c, z_c = mv.project_world_points(peer.intrinsics, peer.extrinsics, center_world.reshape(1, 3))
        if (
            not np.isfinite(z_c[0])
            or float(z_c[0]) <= _MIN_RELIABLE_Z_M
            or not (6.0 <= float(uv_c[0, 0]) < pw - 6.0 and 6.0 <= float(uv_c[0, 1]) < ph - 6.0)
        ):
            return None
        peer_ego = self.robot_mask(obs, peer)
        if bool(peer_ego[int(round(float(uv_c[0, 1]))), int(round(float(uv_c[0, 0])))]):
            return None
        try:
            peer_masks = self.segmenter.segment(peer, query, min_score=max(0.25, float(min_score) - 0.12))
        except Exception:
            return None
        if not peer_masks:
            return None
        uv_s, z_s = mv.project_world_points(peer.intrinsics, peer.extrinsics, sub_world)
        vis = _visible_pixel_mask(uv_s, z_s, ph, pw, z_floor=_MIN_RELIABLE_Z_M)
        if int(vis.sum()) < max(8, int(0.30 * len(sub_world))):
            return None
        ui, vi = _pixel_indices(uv_s[vis], pw, ph)
        clear = ~peer_ego[vi, ui]
        if int(clear.sum()) < 8:
            return None
        u_clear, v_clear = ui[clear], vi[clear]
        chosen: Mask | None = None
        top_overlap = 0.0
        for candidate in peer_masks:
            expanded = mv.binary_dilate(candidate.binary, 4)
            overlap = float(expanded[v_clear, u_clear].mean())
            if overlap > top_overlap:
                top_overlap = overlap
                chosen = candidate
        if chosen is None or top_overlap < 0.20:
            return None
        pad = max(2, int(round(pw / 160.0)))
        return chosen, mv.binary_dilate(chosen.binary, pad), peer_ego

    def _carve_with_peer_views(
        self,
        obs: Observation,
        frame: CameraFrame,
        rows: np.ndarray,
        cols: np.ndarray,
        depths: np.ndarray,
        query: str,
        *,
        min_score: float = 0.35,
    ) -> _DepthPair:
        """Refine ray depth offset and reject tail points outside companion silhouettes."""
        intrinsics, extrinsics = _require_optics(frame, f"camera {frame.name!r} lacks calibration")
        cloud = mv.unproject_depth_pixels(intrinsics, extrinsics, rows, cols, depths)
        summary: dict[str, Any] = {"views_confirmed": 1}
        peers = self._gather_peer_views(obs, frame)
        if not peers or len(cloud) < 12:
            return cloud, summary

        unit_rays = mv.camera_rays(intrinsics, cols, rows) @ extrinsics[:3, :3].T
        cam_origin = extrinsics[:3, 3]
        stride = max(1, len(cloud) // 300)
        sample_idx = np.arange(0, len(cloud), stride)
        cloud_med = np.median(cloud, axis=0)

        verified_names = [frame.name]
        applied_shift = 0.0
        ratios: list[float] = []
        retained = np.ones(len(cloud), dtype=bool)

        for peer in peers:
            probe_pts = cam_origin + (depths[sample_idx] + applied_shift)[:, None] * unit_rays[sample_idx]
            matched = self._match_peer_silhouette(obs, peer, query, min_score, cloud_med, probe_pts)
            if matched is None:
                continue
            peer_mask, peer_dil, peer_ego = matched
            ph, pw = peer.shape
            my, mx = np.nonzero(peer_mask.binary)
            b_u0, b_u1 = float(np.percentile(mx, 5)), float(np.percentile(mx, 95))
            b_v0, b_v1 = float(np.percentile(my, 5)), float(np.percentile(my, 95))
            b_area = max(1.0, (b_u1 - b_u0 + 1.0) * (b_v1 - b_v0 + 1.0))
            edge_clip = bool(
                int(mx.min()) <= 2 or int(mx.max()) >= pw - 3 or int(my.min()) <= 2 or int(my.max()) >= ph - 3
            )
            ego_overlap = float(peer_ego[my, mx].mean()) > 0.05 if len(mx) else True
            allow_iou = (not edge_clip) and (not ego_overlap)

            if len(verified_names) == 1:
                delta, updated = _optimize_ray_shift(
                    cam_origin,
                    unit_rays[sample_idx],
                    depths[sample_idx],
                    peer,
                    peer_ego,
                    peer_mask.binary,
                    peer_dil,
                    (b_u0, b_u1, b_v0, b_v1),
                    b_area,
                    allow_iou,
                )
                if updated:
                    applied_shift = delta
                    cloud = cam_origin + (depths + applied_shift)[:, None] * unit_rays

            uv_full, z_full = mv.project_world_points(peer.intrinsics, peer.extrinsics, cloud)
            vis_full = _visible_pixel_mask(uv_full, z_full, ph, pw, z_floor=_MIN_RELIABLE_Z_M)
            if int(vis_full.sum()) < 12:
                continue
            ua, va = _pixel_indices(uv_full, pw, ph)
            testable = vis_full & (~peer_ego[va, ua])
            if int(testable.sum()) < 12:
                continue
            hit_flags = peer_dil[va, ua]
            hit_rate = float(hit_flags[testable].mean())
            if hit_rate >= 0.35:
                proposed = retained & (~testable | hit_flags)
                if int(proposed.sum()) >= max(12, int(0.30 * len(cloud))):
                    retained = proposed
                verified_names.append(peer.name)
                ratios.append(hit_rate)

        if len(verified_names) > 1:
            cloud = cloud[retained]
            summary["views_confirmed"] = len(verified_names)
            summary["confirmed_cameras"] = verified_names
            summary["reproj_inlier_ratio"] = round(float(min(ratios)), 3)
            if abs(applied_shift) > 1e-4:
                summary["multiview_depth_shift_mm"] = round(applied_shift * 1000.0, 2)
        return cloud, summary

    # Compatibility aliases for external callers in ops/spatial_math.py and engine/controller.py.
    _companion_frames = _gather_peer_views

    def _select_mask(self, masks: Sequence[Mask], *, pixel: Sequence[float] | None = None) -> Mask:
        return _pick_mask_for_pixel(masks, target_uv=pixel)
