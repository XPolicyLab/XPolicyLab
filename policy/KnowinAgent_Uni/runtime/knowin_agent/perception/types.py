"""Core perception data contracts and protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np

from knowin_agent.backends.base import CameraFrame


class PerceptionError(RuntimeError):
    """Raised when a perception measurement cannot be grounded reliably."""


@dataclass(frozen=True)
class Mask:
    binary: np.ndarray
    score: float
    box_xyxy: tuple[float, float, float, float]
    label: str = ""

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.binary))


@dataclass
class ObjectPose:
    center_xyz: np.ndarray
    top_z: float
    height_m: float
    length_m: float
    width_m: float
    long_axis_deg: float
    grasp_yaw_deg: float
    support_z: float
    camera: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def xyz(self) -> list[float]:
        return [round(float(self.center_xyz[0]), 4), round(float(self.center_xyz[1]), 4), round(float(self.top_z), 4)]

    def as_dict(self) -> dict[str, Any]:
        return {
            "center_xyz": [round(float(v), 4) for v in self.center_xyz],
            "top_z": round(float(self.top_z), 4),
            "height_m": round(float(self.height_m), 4),
            "length_m": round(float(self.length_m), 4),
            "width_m": round(float(self.width_m), 4),
            "long_axis_deg": round(float(self.long_axis_deg), 2),
            "grasp_yaw_deg": round(float(self.grasp_yaw_deg), 2),
            "support_z": round(float(self.support_z), 4),
            "camera": self.camera,
            **({"meta": dict(self.meta)} if self.meta else {}),
        }


class Segmenter(Protocol):
    def segment(self, frame: CameraFrame, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Mask]:
        ...


class DepthSource(Protocol):
    def depth(self, frame: CameraFrame) -> Optional[np.ndarray]:
        ...
