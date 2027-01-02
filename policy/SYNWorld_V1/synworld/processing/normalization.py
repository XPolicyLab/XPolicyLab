"""Per-channel FP32 normalization for physical measurements and predictions."""

from dataclasses import dataclass

import numpy as np

from .kinematics import FloatArray


@dataclass(frozen=True)
class Normalization:
    """Mean and positive scale for one group of active action channels."""

    mean: FloatArray
    scale: FloatArray

    @classmethod
    def load(cls, stats: dict, name: str, width: int) -> Normalization:
        """Validate one group of checkpoint statistics before any observations arrive."""
        try:
            group = stats[name]
            mean = np.asarray(group["mean"], dtype=np.float32)
            scale = np.asarray(group["scale"], dtype=np.float32)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Missing or malformed statistics for {name}") from exc
        if (
            mean.shape != (width,)
            or scale.shape != (width,)
            or not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError(f"Expected {width} finite means and positive finite scales for {name}")
        return cls(mean, scale)

    def normalize(self, values: FloatArray) -> FloatArray:
        """Standardize the final axis of a measurement array."""
        return (values - self.mean) / self.scale

    def denormalize(self, values: FloatArray, channels: slice = slice(None)) -> FloatArray:
        """Restore physical units for all channels or a selected subset."""
        return values * self.scale[channels] + self.mean[channels]
