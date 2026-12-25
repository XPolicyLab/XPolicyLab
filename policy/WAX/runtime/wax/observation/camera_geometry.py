"""WAX camera geometry and image preprocessing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

VIRTUAL_CAMERA = "virtual_camera"
WO_VIRTUAL_CAMERA = "wo_virtual_camera"
DEFAULT_CAMERA_TYPE = VIRTUAL_CAMERA
SUPPORTED_CAMERA_TYPES = (VIRTUAL_CAMERA, WO_VIRTUAL_CAMERA)

WO_VIRTUAL_CAMERA_ASPECT = (5, 4)
WO_VIRTUAL_CAMERA_VIEW_WH = (320, 256)
WO_VIRTUAL_CAMERA_WRIST_WH = (160, 128)

VIRTUAL_CAMERA_COMPOSED_MAIN_WH = (320, 256)
VIRTUAL_CAMERA_COMPOSED_WRIST_WH = (160, 128)

PRINCIPAL_POINT_CROP_VERSION = "principal_point_aspect_crop_v1"
ASPECT_PAD_RESIZE_VERSION = "aspect_pad_resize_v1"


def resolve_camera_type(config: Mapping | None) -> str:
    """Validate the requested camera type or use the default."""

    camera_type = DEFAULT_CAMERA_TYPE if config is None else config.get(
        "camera_type", DEFAULT_CAMERA_TYPE
    )
    if camera_type not in SUPPORTED_CAMERA_TYPES:
        raise ValueError(
            f"camera_type must be one of {SUPPORTED_CAMERA_TYPES}, got {camera_type!r}"
        )
    return camera_type


def camera_view_sizes(camera_type: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ``(main_wh, wrist_wh)`` for the requested mosaic geometry."""

    camera_type = resolve_camera_type({"camera_type": camera_type})
    if camera_type == WO_VIRTUAL_CAMERA:
        return WO_VIRTUAL_CAMERA_VIEW_WH, WO_VIRTUAL_CAMERA_WRIST_WH
    return VIRTUAL_CAMERA_COMPOSED_MAIN_WH, VIRTUAL_CAMERA_COMPOSED_WRIST_WH


def aspect_pad_widths(
    image_shape: Sequence[int],
    target_aspect: Sequence[float],
) -> tuple[int, int, int, int]:
    """Return symmetric ``left, top, right, bottom`` padding for an aspect ratio.

    The result never crops or stretches the source image. Integer target-aspect
    pairs produce an exactly matching padded canvas whenever possible.
    """

    if len(target_aspect) != 2:
        raise ValueError("target_aspect must contain width and height")
    aspect_width, aspect_height = (float(value) for value in target_aspect)
    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError("target_aspect values must be positive")
    height, width = image_shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"image dimensions must be positive: {image_shape}")

    if aspect_width.is_integer() and aspect_height.is_integer():
        aspect_width_int = int(aspect_width)
        aspect_height_int = int(aspect_height)
        unit = max(
            (width + aspect_width_int - 1) // aspect_width_int,
            (height + aspect_height_int - 1) // aspect_height_int,
        )
        canvas_width = unit * aspect_width_int
        canvas_height = unit * aspect_height_int
    elif width / height >= aspect_width / aspect_height:
        canvas_width = width
        canvas_height = int(np.ceil(width * aspect_height / aspect_width))
    else:
        canvas_height = height
        canvas_width = int(np.ceil(height * aspect_width / aspect_height))

    pad_width = canvas_width - width
    pad_height = canvas_height - height
    left = pad_width // 2
    top = pad_height // 2
    return left, top, pad_width - left, pad_height - top


def principal_point_crop_box(
    image_shape: Sequence[int],
    intrinsic: Sequence[Sequence[float]] | np.ndarray,
    target_aspect: Sequence[float],
) -> tuple[int, int, int, int]:
    """Compute a bounded principal-point-centred crop ``left, top, right, bottom``."""

    if len(target_aspect) != 2:
        raise ValueError("target_aspect must contain width and height")
    aspect_width, aspect_height = (float(value) for value in target_aspect)
    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError("target_aspect values must be positive")
    target_ratio = aspect_width / aspect_height

    height, width = image_shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"image dimensions must be positive: {image_shape}")
    intrinsic = np.asarray(intrinsic)
    if intrinsic.ndim != 2 or intrinsic.shape[0] < 3 or intrinsic.shape[1] < 3:
        raise ValueError(f"intrinsic must be at least 3x3, got {intrinsic.shape}")

    if width / height >= target_ratio:
        crop_height = height
        crop_width = min(width, round(height * target_ratio))
    else:
        crop_width = width
        crop_height = min(height, round(width / target_ratio))

    center_x = float(intrinsic[0, 2])
    center_y = float(intrinsic[1, 2])
    if not np.isfinite(center_x) or not np.isfinite(center_y):
        raise ValueError("intrinsic principal point must contain finite coordinates")
    left = min(max(round(center_x - crop_width / 2), 0), width - crop_width)
    top = min(max(round(center_y - crop_height / 2), 0), height - crop_height)
    return left, top, left + crop_width, top + crop_height


class PrincipalPointCropResize:
    """Principal-point crop followed by ordinary OpenCV resize for inference."""

    def __init__(
        self,
        output_size: Sequence[int] = (384, 224),
        target_aspect: Sequence[float] = (12, 7),
    ) -> None:
        if len(output_size) != 2:
            raise ValueError("output_size must contain width and height")
        self.output_size = tuple(int(value) for value in output_size)
        if any(value <= 0 for value in self.output_size):
            raise ValueError("output_size values must be positive")
        self.target_aspect = tuple(float(value) for value in target_aspect)

    def transform(
        self,
        image: np.ndarray,
        intrinsic: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        values = np.asarray(image)
        if values.ndim not in (2, 3):
            raise ValueError(f"image must be HxW or HxWxC, got {values.shape}")
        left, top, right, bottom = principal_point_crop_box(
            values.shape,
            intrinsic,
            self.target_aspect,
        )
        return cv2.resize(
            np.ascontiguousarray(values[top:bottom, left:right]),
            self.output_size,
        )

    def reproject(
        self,
        image: np.ndarray,
        source_intrinsic: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        """Match the existing deployment preprocessor interface."""

        return self.transform(image, source_intrinsic)


class AspectPadResize:
    """Symmetrically zero-pad an image to an aspect ratio, then resize it."""

    def __init__(
        self,
        output_size: Sequence[int] = WO_VIRTUAL_CAMERA_VIEW_WH,
        target_aspect: Sequence[float] = WO_VIRTUAL_CAMERA_ASPECT,
    ) -> None:
        if len(output_size) != 2:
            raise ValueError("output_size must contain width and height")
        self.output_size = tuple(int(value) for value in output_size)
        if any(value <= 0 for value in self.output_size):
            raise ValueError("output_size values must be positive")
        self.target_aspect = tuple(float(value) for value in target_aspect)

    def transform(
        self,
        image: np.ndarray,
        intrinsic: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        del intrinsic  # Kept for the shared deployment preprocessor interface.
        values = np.asarray(image)
        if values.ndim not in (2, 3):
            raise ValueError(f"image must be HxW or HxWxC, got {values.shape}")
        left, top, right, bottom = aspect_pad_widths(
            values.shape,
            self.target_aspect,
        )
        padded = cv2.copyMakeBorder(
            values,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=0,
        )
        return cv2.resize(np.ascontiguousarray(padded), self.output_size)

    def reproject(
        self,
        image: np.ndarray,
        source_intrinsic: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        return self.transform(image, source_intrinsic)
