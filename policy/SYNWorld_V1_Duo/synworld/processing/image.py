"""RGB preprocessing for the SYNWorld-V1 three-camera input."""

import cv2
import numpy as np
from numpy.typing import NDArray

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def compose_observation_rgb(observation: dict) -> NDArray[np.uint8]:
    """Resize the decoded 4:3 camera views and crop the assembled image to [512, 448, 3]."""
    canvas = np.empty((513, 456, 3), dtype=np.uint8)
    panels = (canvas[:342], canvas[342:, :228], canvas[342:, 228:])
    for name, panel in zip(CAMERAS, panels, strict=True):
        image = np.asarray(observation["vision"][name]["color"])
        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
            or image.shape[1] * 3 != image.shape[0] * 4
        ):
            raise ValueError(f"{name} must be a decoded 4:3 uint8 RGB image")
        height, width = panel.shape[:2]
        cv2.resize(image, (width, height), dst=panel, interpolation=cv2.INTER_AREA)
    return canvas[:512, 4:452].copy()
