"""Triangulate corresponding pixels across calibrated camera poses."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


_MIN_RAY_ANGLE_DEG = 2.0
_MAX_REPROJECTION_RMSE_PX = 3.0
_MAX_REPROJECTION_ERROR_PX = 6.0


@dataclass(frozen=True)
class RayObservation:
    pixel: tuple[float, float]
    intrinsics: np.ndarray
    world_from_camera: np.ndarray


@dataclass(frozen=True)
class PointEstimate:
    position_m: np.ndarray
    reprojection_rmse_px: float
    view_count: int


def validate_calibration(intrinsics: np.ndarray, world_from_camera: np.ndarray) -> None:
    """Require usable intrinsics and a rigid camera-to-world transform."""
    if (intrinsics.shape != (3, 3) or world_from_camera.shape != (4, 4)
            or not np.isfinite(intrinsics).all() or not np.isfinite(world_from_camera).all()
            or min(intrinsics[0, 0], intrinsics[1, 1]) <= 1.
            or abs(np.linalg.det(intrinsics)) < 1e-12):
        raise ValueError('Observation needs usable camera calibration')
    rotation = world_from_camera[:3, :3]
    if (not np.allclose(world_from_camera[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or np.linalg.det(rotation) <= 0):
        raise ValueError('Camera calibration needs a rigid world_from_camera transform')


def triangulate(observations: Sequence[RayObservation]) -> PointEstimate | None:
    """Fit one point to measured RGB rays; reject inconsistent or unusable views.

    Pixels use the calibration's (u, v) convention and camera +Z is forward.
    Camera translations and the returned point use metres in the world frame.
    Multiple poses of the same camera are valid observations.
    """
    count = len(observations)
    if count < 2:
        return None

    try:
        pixels = np.asarray([obs.pixel for obs in observations], dtype=float)
        intrinsics = np.asarray([obs.intrinsics for obs in observations], dtype=float)
        transforms = np.asarray([obs.world_from_camera for obs in observations], dtype=float)
        for intrinsic, transform in zip(intrinsics, transforms):
            validate_calibration(intrinsic, transform)
    except (TypeError, ValueError):
        return None
    if pixels.shape != (count, 2) or not np.isfinite(pixels).all():
        return None

    rotations = transforms[:, :3, :3]
    origins = transforms[:, :3, 3]

    homogeneous_pixels = np.column_stack((pixels, np.ones(count)))
    try:
        camera_rays = np.linalg.solve(intrinsics, homogeneous_pixels[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(camera_rays).all() or np.any(camera_rays[:, 2] <= 0):
        return None
    world_rays = np.einsum('nij,nj->ni', rotations, camera_rays)
    world_rays /= np.linalg.norm(world_rays, axis=1, keepdims=True)
    max_alignment = np.cos(np.deg2rad(_MIN_RAY_ANGLE_DEG))
    if (np.max(np.linalg.norm(origins - origins[0], axis=1)) <= 1e-5
            or np.all(np.abs(world_rays @ world_rays.T) >= max_alignment)):
        return None

    # Project onto the plane perpendicular to each ray. The least-squares
    # point minimizes the sum of squared perpendicular distances to the rays.
    projectors = np.eye(3) - world_rays[:, :, None] * world_rays[:, None, :]
    reference = origins.mean(axis=0)
    try:
        offset = np.linalg.solve(projectors.sum(axis=0),
                                 np.einsum('nij,nj->i', projectors, origins - reference))
    except np.linalg.LinAlgError:
        return None
    position = reference + offset

    camera_points = np.einsum('nji,nj->ni', rotations, position - origins)
    if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 1e-6):
        return None
    projected = np.einsum('nij,nj->ni', intrinsics, camera_points)
    if np.any(np.abs(projected[:, 2]) <= 1e-12):
        return None
    errors = np.linalg.norm(projected[:, :2] / projected[:, 2, None] - pixels, axis=1)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    if (not np.isfinite(rmse) or rmse > _MAX_REPROJECTION_RMSE_PX
            or np.max(errors) > _MAX_REPROJECTION_ERROR_PX):
        return None
    return PointEstimate(position, rmse, count)
