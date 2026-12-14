"""Shared SDK data and device contracts; no native I/O or execution lifecycle.

Positions use metres in an episode-local, z-up world frame. For parallel
grippers, TCP x is the jaw-closing axis and TCP z is the approach axis.
Fixed tools use their declared attachment/contact frame, with no gripper state.
Quaternions use xyzw order.
Camera measurements use optical coordinates and explicit world calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, Literal, Protocol, TYPE_CHECKING

import numpy as np

from .utils import public_value

if TYPE_CHECKING:
    from .robot.base import Robot
    from .camera.base import Camera


# Geometry and gripper measurements

@dataclass(frozen=True)
class Pose:
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]  # xyzw

    def __post_init__(self):
        p, q = np.asarray(self.position), np.asarray(self.quaternion)
        if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all():
            raise ValueError("Pose requires finite xyz and xyzw")
        if not np.isclose(np.linalg.norm(q), 1., atol=1e-3):
            raise ValueError("Pose quaternion must be normalized")
        object.__setattr__(self, "position", tuple(float(v) for v in p))
        object.__setattr__(self, "quaternion", tuple(float(v) for v in q))


@dataclass(frozen=True)
class GripperState:
    opening: float | None = None
    width_m: float | None = None
    holding: bool | None = None
    commanded_opening: float | None = None

    def __post_init__(self):
        if self.opening is not None and not 0 <= self.opening <= 1:
            raise ValueError('Measured opening must be in [0, 1]')
        if self.width_m is not None and (not isfinite(self.width_m) or self.width_m < 0):
            raise ValueError('Measured jaw width must be nonnegative metres')
        if self.holding is not None and type(self.holding) is not bool:
            raise TypeError('Holding is a measured boolean or None')
        if self.commanded_opening is not None and not 0 <= self.commanded_opening <= 1:
            raise ValueError('Normalized gripper control echo must be in [0, 1]')

    def to_dict(self) -> dict:
        """Present holding only when measured. An explicit False is a measurement."""
        feedback = {'opening': self.opening, 'width_m': self.width_m}
        if self.holding is not None:
            feedback['holding'] = self.holding
        if self.commanded_opening is not None:
            feedback['commanded_opening'] = self.commanded_opening
        return public_value(feedback)

    def __repr__(self) -> str:
        feedback = ', '.join(f'{name}={value!r}' for name, value in self.to_dict().items())
        return f'{type(self).__name__}({feedback})'


@dataclass(frozen=True)
class ElevationState:
    """Measured support extension and hardware limits, in metres from its zero.

    This is not the support's world Z coordinate. Measurements may lie slightly
    beyond nominal soft joint limits; preserve them instead of clipping sensors.
    """
    height_m: float
    limits_m: tuple[float, float]

    def __post_init__(self):
        if (len(self.limits_m) != 2 or not all(isfinite(v) for v in (self.height_m, *self.limits_m))
                or self.limits_m[0] >= self.limits_m[1]):
            raise ValueError('Elevation requires a finite height and increasing hardware limits')
        object.__setattr__(self, 'limits_m', tuple(self.limits_m))


# Camera observations and operation targets

@dataclass(frozen=True)
class CameraFrame:
    """One camera sample; the server assigns its sequence when capturing."""
    rgb: np.ndarray
    depth: np.ndarray | None
    intrinsics: np.ndarray
    world_from_camera: np.ndarray
    sequence: int = 0

    def __post_init__(self):
        if self.sequence < 0:
            raise ValueError("Camera sequence must be nonnegative")
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError("RGB must be H x W x 3 uint8")
        if self.depth is not None and self.depth.shape != self.rgb.shape[:2]:
            raise ValueError("Depth must align with the RGB pixel grid")
        if self.intrinsics.shape != (3, 3) or self.world_from_camera.shape != (4, 4):
            raise ValueError("Invalid camera calibration dimensions")
        if not np.isfinite(self.intrinsics).all() or not np.isfinite(self.world_from_camera).all():
            raise ValueError("Calibration must be finite")
        if abs(np.linalg.det(self.intrinsics)) < 1e-12:
            raise ValueError("Camera intrinsics must be invertible")
        for name in ("rgb", "depth", "intrinsics", "world_from_camera"):
            value = getattr(self, name)
            if value is not None:
                immutable = np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
                object.__setattr__(self, name, immutable)

    def to_dict(self) -> dict:
        return {"sequence": self.sequence,
                "height": self.rgb.shape[0], "width": self.rgb.shape[1],
                "depth": self.depth is not None}


@dataclass(frozen=True)
class Region:
    sequence: int
    pose: Pose
    extent: tuple[float, float, float]

    def __post_init__(self):
        size = np.asarray(self.extent)
        if size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any():
            raise ValueError("Region extent must be three positive metre values")
        object.__setattr__(self, "extent", tuple(float(v) for v in size))


@dataclass(eq=False, kw_only=True)
class Object:
    id: str = ''
    status: Literal['observed', 'missing'] = 'observed'
    measurement: Region | None = None
    camera_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None  # xyxy, normalized to 0..1000

    @property
    def kind(self) -> str:
        return 'scene'

    @property
    def located(self) -> bool:
        return self.status == 'observed'

    @property
    def region(self) -> Region:
        if not self.located or self.measurement is None:
            raise OperationStopped('unknown', f'Object {self.id} has no available measurement')
        return self.measurement

    @property
    def pose(self) -> Pose:
        return self.region.pose

    @property
    def extent(self) -> tuple[float, float, float]:
        return self.region.extent

    def to_dict(self) -> dict:
        return {'id': self.id, 'kind': self.kind, 'status': self.status,
                'measurement': public_value(self.measurement),
                'camera_id': self.camera_id, 'bbox': public_value(self.bbox)}


# Operation and task outcomes

@dataclass(frozen=True)
class Result:
    """Measured operation outcome; value may hold measurements or saved observation paths."""
    status: Literal["success", "failure", "unknown"]
    message: str = ""
    value: Any = None
    command_accepted: bool = False

    def __post_init__(self):
        if self.status not in {"success", "failure", "unknown"}:
            raise ValueError("Invalid operation status")

    @property
    def success(self) -> bool:
        return self.status == "success"

    def to_dict(self) -> dict:
        result = {"status": self.status, "success": self.success,
                  "message": self.message, "value": public_value(self.value)}
        if self.command_accepted:
            result["command_accepted"] = True
        return result


@dataclass(frozen=True)
class NativeScore:
    """Private evaluator measurement in points, separate from binary success."""
    value: float
    source: str
    source_revision: str | None = None

    def __post_init__(self):
        if (isinstance(self.value, (bool, np.bool_)) or not isinstance(self.value, Real)
                or not isfinite(self.value) or not 0 <= self.value <= 100):
            raise ValueError('Native score must be finite points in [0, 100]')
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError('Native score requires its evaluator source')
        if self.source_revision is not None and not isinstance(self.source_revision, str):
            raise TypeError('Native score revision must be a string or None')
        object.__setattr__(self, 'value', float(self.value))

    def to_dict(self) -> dict:
        return {'schema': 'native_score_0_100_v1', 'value': self.value,
                'scale': [0., 100.], 'source': self.source,
                'source_revision': self.source_revision}

    @classmethod
    def from_dict(cls, data: dict) -> NativeScore:
        if data.get('schema') != 'native_score_0_100_v1' or data.get('scale') != [0., 100.]:
            raise ValueError('Unknown native score schema or scale')
        return cls(data['value'], data['source'], data.get('source_revision'))


@dataclass(frozen=True)
class TaskResult:
    """Native outcome with optional private grading, termination and truncation.

    native_score is an evaluator measurement for archived results only. It is
    never part of the Actor's device state, control reply or step budget.
    Evaluators without a native score leave it None.
    """
    success: bool
    truncated: bool = False
    terminated: bool = False
    native_score: NativeScore | None = None

    def __post_init__(self):
        if any(type(value) is not bool for value in (self.success, self.truncated, self.terminated)):
            raise TypeError("Native success, termination and truncation must be explicit booleans")
        if self.native_score is not None and not isinstance(self.native_score, NativeScore):
            raise TypeError('Native score must be an evaluator measurement or None')


# Public execution exceptions

class OperationStopped(Exception):
    """A refused operation or unavailable observation, with no nested result object."""
    def __init__(self, status: Literal["failure", "unknown"], message: str):
        super().__init__(message)
        self.status: Literal["failure", "unknown"] = status
        self.message = message


class BackendError(RuntimeError):
    """The adapter failed; further physical commands must stop."""


class EpisodeEnded(RuntimeError):
    """The case has ended; no further control actions are accepted."""


# Device evaluation and assembly declarations

class TaskEvaluator(Protocol):
    """Native episode accounting. Only evaluators that own grading return it."""
    @property
    def steps(self) -> int | None: ...
    def evaluate(self) -> TaskResult | None: ...


@dataclass(frozen=True)
class RobotSpec:
    device_type: type[Robot]
    actions: Any
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CameraSpec:
    device_type: type[Camera]
    actions: Any
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterSetup:
    robot: RobotSpec
    cameras: dict[str, CameraSpec] = field(default_factory=dict)
    evaluator: TaskEvaluator | None = None
    private_paths: tuple[Path, ...] = ()


# Action requirements

def action_interfaces(device_type: type) -> tuple[type, ...]:
    """Collect declared Action requirements from all parallel capabilities."""
    interfaces = []
    for base in device_type.__mro__:
        for interface in base.__dict__.get('required_actions', ()):
            if interface not in interfaces:
                interfaces.append(interface)
    return tuple(interfaces)
