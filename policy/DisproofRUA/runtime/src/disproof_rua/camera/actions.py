"""Device capabilities required by the public camera classes."""
from abc import ABC, abstractmethod

import numpy as np

from disproof_rua.types import CameraFrame


class CameraCapture(ABC):
    @abstractmethod
    def capture(self, *, camera: str) -> CameraFrame:
        """Return this camera's RGB/depth, calibration and sample sequence."""
        ...


class ImageSegmentation(ABC):
    @abstractmethod
    def segment_mask(self, frame: CameraFrame, bbox: tuple[float, float, float, float],
                     seed: tuple[float, float] | None = None) -> dict:
        """Predict a mask from frame.rgb and a box/point prompt in 0..1000 coordinates.

        Return mask, score and model provenance. Depth and calibration are not
        model inputs; shared camera Skills use them for physical measurement.
        """
        ...


class SurfaceReconstruction(ABC):
    @abstractmethod
    def reconstruct_surface(self, frame: CameraFrame, mask: np.ndarray, *,
                            seed: tuple[float, float] | None = None) -> dict:
        """Estimate visible target and background XYZ using synchronized calibrated RGB.

        Keep calculated geometry separate from the original sensor frame.
        Report its source, support, and exact reference image sequence.
        """
        ...
