"""Pinhole camera reprojection."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

PINHOLE_REPROJECTION_VERSION = "pinhole_reprojection_v1"


class PinholeImageReprojector:
    """Reproject images from a source intrinsic to a fixed virtual camera."""

    def __init__(
        self,
        output_size: Sequence[int],
        output_intrinsic: Sequence[Sequence[float]] | np.ndarray,
    ) -> None:
        if len(output_size) != 2:
            raise ValueError("output_size must contain width and height")
        width, height = output_size
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in (width, height)):
            raise TypeError("output_size values must be integers")
        if width <= 0 or height <= 0:
            raise ValueError("output_size values must be positive")

        self.output_size = (int(width), int(height))
        self.output_intrinsic = _homogeneous_intrinsic(output_intrinsic, name="output_intrinsic")

        u, v = np.arange(width), np.arange(height)
        u = np.repeat(u[None], height, axis=0)
        v = np.repeat(v[:, None], width, axis=1)
        pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
        self._output_rays = pixels @ np.linalg.inv(self.output_intrinsic[:3, :3]).T

    def reproject(
        self,
        image: np.ndarray,
        source_intrinsic: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        """Remap the input image onto the target camera grid."""

        values = np.asarray(image)
        if values.ndim not in (2, 3) or any(size <= 0 for size in values.shape[:2]):
            raise ValueError("image must be a non-empty HxW or HxWxC array")
        source = _homogeneous_intrinsic(source_intrinsic, name="source_intrinsic")
        source_pixels = (self._output_rays @ source[:3, :3].T).astype(np.float32)
        return cv2.remap(
            values,
            source_pixels[..., 0],
            source_pixels[..., 1],
            cv2.INTER_LINEAR,
        )


def _homogeneous_intrinsic(
    value: Sequence[Sequence[float]] | np.ndarray,
    *,
    name: str,
) -> np.ndarray:
    try:
        intrinsic = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric") from error
    if intrinsic.shape not in ((3, 3), (3, 4), (4, 4)):
        raise ValueError(f"{name} must have shape [3, 3], [3, 4], or [4, 4]")
    if not np.isfinite(intrinsic).all():
        raise ValueError(f"{name} contains NaN or infinity")
    camera_matrix = intrinsic[:3, :3]
    if abs(np.linalg.det(camera_matrix)) < 1e-12:
        raise ValueError(f"{name} camera matrix must be invertible")

    homogeneous = np.eye(4, dtype=np.float64)
    homogeneous[:3, :3] = camera_matrix
    return homogeneous
