"""Validate image-aligned RGB estimates before using them as world geometry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from disproof_rua.types import CameraFrame
from .library import connected_surface, project_depth


@dataclass(frozen=True)
class SurfaceView:
    """An estimated point grid and the pixels another calibrated view supports."""
    points: np.ndarray
    valid: np.ndarray
    intrinsics: np.ndarray


def pixels_from_world(points: np.ndarray, view: CameraFrame, intrinsics: np.ndarray) -> tuple:
    local = (points - view.world_from_camera[:3, 3]) @ view.world_from_camera[:3, :3]
    homogeneous = local @ intrinsics.T
    with np.errstate(divide='ignore', invalid='ignore'):
        xy = homogeneous[:, :2] / homogeneous[:, 2:]
    return xy, local[:, 2]


def validated_surfaces(frames: list[CameraFrame], estimates: list[dict]) -> list[SurfaceView]:
    """Retain only positive camera distances corroborated by another view."""
    if len(frames) < 2 or len(frames) != len(estimates):
        raise ValueError('Surface reconstruction needs aligned estimates from at least two views')
    depths, matrices, clouds, candidates = [], [], [], []
    for frame, estimate in zip(frames, estimates):
        depth = np.asarray(estimate['depth_m'], dtype=np.float32)
        intrinsics = np.asarray(estimate['intrinsics'], dtype=float)
        confidence = np.asarray(estimate['confidence'], dtype=np.float32)
        if (depth.ndim != 2 or not depth.size or confidence.shape != depth.shape
                or intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
                or min(intrinsics[0, 0], intrinsics[1, 1]) <= 1
                or not np.allclose(intrinsics[2], [0., 0., 1.])):
            raise ValueError('Invalid image coordinates or grid returned by reconstruction')
        valid = np.isfinite(depth) & (depth > .03) & (depth < 5.) & np.isfinite(confidence) & (confidence > 0)
        if valid.any():
            valid &= confidence >= np.quantile(confidence[valid], .15)
        depths.append(depth)
        matrices.append(intrinsics)
        candidates.append(valid)
        # Mask before projecting to avoid propagating infinite points.
        clouds.append(project_depth(np.where(valid, depth, np.nan), intrinsics, frame.world_from_camera))

    result = []
    for index, (first, cloud, valid, intrinsics) in enumerate(zip(frames, clouds, candidates, matrices)):
        points = cloud[valid]
        supported = np.zeros(len(points), dtype=bool)
        first_origin = first.world_from_camera[:3, 3]
        for other, (view, depth, matrix, candidate) in enumerate(zip(frames, depths, matrices, candidates)):
            if other == index or not len(points):
                continue
            other_origin = view.world_from_camera[:3, 3]
            if np.linalg.norm(first_origin - other_origin) < .02:
                continue
            xy, z = pixels_from_world(points, view, matrix)
            height, width = depth.shape
            visible = ((z > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < width - .5)
                       & (xy[:, 1] >= 0) & (xy[:, 1] < height - .5))
            ids = np.flatnonzero(visible)
            if not len(ids):
                continue
            u, v = np.rint(xy[ids]).astype(int).T
            ray = points[ids] - first_origin
            companion = points[ids] - other_origin
            sine = np.linalg.norm(np.cross(ray, companion), axis=1) / (
                np.linalg.norm(ray, axis=1) * np.linalg.norm(companion, axis=1))
            agree = (candidate[v, u] & (sine >= np.sin(np.deg2rad(1.5)))
                     & (np.abs(depth[v, u] - z[ids]) < np.maximum(.012, .025 * z[ids])))
            supported[ids[agree]] = True
        accepted = np.zeros(valid.shape, dtype=bool)
        accepted[valid] = supported
        result.append(SurfaceView(cloud, accepted, intrinsics))
    return result


def sampled_points(points: np.ndarray, limit: int) -> np.ndarray:
    if len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit, dtype=int)]
    return points.astype(np.float32, copy=False)


def select_surface(frame: CameraFrame, surface: SurfaceView, mask: np.ndarray, *,
                   seed: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Transfer the source-image mask through intrinsics, not an assumed resize."""
    if mask.dtype != np.bool_ or mask.shape != frame.rgb.shape[:2] or not mask.any():
        raise ValueError('Foreground mask must select pixels of the reference RGB image')
    rows, cols = np.indices(surface.valid.shape)
    pixels = np.stack((cols, rows, np.ones_like(rows)), axis=-1)
    mapped = pixels @ (frame.intrinsics @ np.linalg.inv(surface.intrinsics)).T
    uv = mapped[..., :2] / mapped[..., 2:]
    height, width = mask.shape
    in_frame = ((uv[..., 0] >= 0) & (uv[..., 0] < width - .5)
                & (uv[..., 1] >= 0) & (uv[..., 1] < height - .5))
    wanted = np.zeros(surface.valid.shape, dtype=bool)
    u, v = np.rint(uv[in_frame]).astype(int).T
    wanted[in_frame] = mask[v, u]
    valid = surface.valid & wanted
    coverage = float(np.count_nonzero(valid) / max(1, np.count_nonzero(wanted)))
    if coverage < .10 or np.count_nonzero(valid) < 9:
        raise ValueError('Too little of the selected surface is supported by another view; change viewpoint')
    pixel = None
    if seed is not None:
        point = np.asarray(seed, dtype=float) * [width / 1000, height / 1000]
        sy, sx = np.nonzero(valid)
        distances = np.linalg.norm(uv[sy, sx] - point, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > max(4.0, .025 * min(height, width)):
            raise ValueError('The selected point is not supported by another calibrated view')
        pixel = int(sx[nearest]), int(sy[nearest])
    selected = connected_surface(surface.points, valid, pixel)
    coverage = float(np.count_nonzero(selected) / max(1, np.count_nonzero(wanted)))
    if coverage < .10:
        raise ValueError('Only a small separated component could be reconstructed; tighten the prompt')
    points = surface.points[selected]
    background = surface.points[surface.valid & ~selected]
    return sampled_points(points, 20_000), sampled_points(background, 12_000), coverage
