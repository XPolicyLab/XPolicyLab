"""Value types and backend protocol contracts for 3D visual perception."""

from __future__ import annotations

import dataclasses as dc
from typing import Any, Protocol

from numpy import asarray, ndarray

from e5prit_rua.core.robot.schema import CameraFrame

CoordVec = ndarray
MaskArray = ndarray
BoxTuple = tuple[float, float, float, float]
AngleDeg = float
RecordDict = dict[str, Any]
PointList = list[float]

_FIELD_PRECISION: tuple[tuple[str, int], ...] = (
    ("top_z", 4),
    ("height_m", 4),
    ("length_m", 4),
    ("width_m", 4),
    ("long_axis_deg", 2),
    ("grasp_yaw_deg", 2),
    ("support_z", 4),
)


def _round_value(raw: Any, decimals: int) -> float:
    return round(float(raw), decimals)


def _round_triplet(vec: CoordVec, z_override: float | None = None) -> PointList:
    if z_override is None:
        return [_round_value(coord, 4) for coord in vec]
    return [_round_value(vec[0], 4), _round_value(vec[1], 4), _round_value(z_override, 4)]


def _serialize_detection(item: DetectedObject3D) -> RecordDict:
    payload: RecordDict = {"center_xyz": _round_triplet(item.center_xyz)}
    for name, digits in _FIELD_PRECISION:
        payload[name] = _round_value(getattr(item, name), digits)
    payload["camera"] = item.camera
    if item.meta:
        payload["meta"] = dict(item.meta)
    return payload


def _count_foreground(mask_buf: MaskArray) -> int:
    return int(asarray(mask_buf, dtype=bool).sum())


class DepthProvider(Protocol):
    """Contract for monocular dense metric depth estimators."""

    def depth(self, frame: CameraFrame) -> CoordVec | None: ...


class MaskProvider(Protocol):
    """Contract for prompt-conditioned 2D instance segmentation backends."""

    def segment(self, frame: CameraFrame, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Mask]: ...


class VisionError(RuntimeError):
    """Raised on perception service failures or unreliable geometric output."""


@dc.dataclass
class DetectedObject3D:
    """Metric 3D bounding description of a localized entity in world coordinates."""

    center_xyz: CoordVec
    top_z: float
    height_m: float
    length_m: float
    width_m: float
    long_axis_deg: AngleDeg
    grasp_yaw_deg: AngleDeg
    support_z: float
    camera: str
    meta: RecordDict = dc.field(default_factory=dict)

    def as_dict(self) -> RecordDict:
        """Serialize measurements to rounded JSON-friendly primitives."""
        return _serialize_detection(self)

    @property
    def xyz(self) -> PointList:
        """Top-surface anchor coordinate rounded to sub-millimeter precision."""
        return _round_triplet(self.center_xyz, self.top_z)


@dc.dataclass(frozen=True)
class Mask:
    """Immutable 2D foreground mask produced by an instance segmenter."""

    binary: MaskArray
    score: float
    box_xyxy: BoxTuple
    label: str = ""

    @property
    def area(self) -> int:
        """Total count of active foreground pixels."""
        return _count_foreground(self.binary)
