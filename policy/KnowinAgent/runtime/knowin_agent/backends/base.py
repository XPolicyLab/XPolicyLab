"""Abstract backend, observation, command, and robot profile data types."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Callable, Mapping, Optional

import numpy as np

from knowin_agent.core.se3 import Pose


@dataclass(frozen=True)
class CameraFrame:
    name: str
    rgb: np.ndarray
    intrinsics: Optional[np.ndarray] = None
    extrinsics: Optional[np.ndarray] = None
    depth: Optional[np.ndarray] = None

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.rgb.shape[0]), int(self.rgb.shape[1])


@dataclass(frozen=True)
class ArmState:
    ee_pose: Pose
    joints: np.ndarray
    gripper_command: float
    gripper_opening: float


@dataclass
class Observation:
    tick: int
    arms: dict[str, ArmState]
    cameras: dict[str, CameraFrame]
    instruction: str = ""
    detailed_instruction: str = ""
    extra_info: dict[str, Any] = field(default_factory=dict)
    obs_id: str = ""

    def __post_init__(self) -> None:
        if not self.obs_id:
            h = hashlib.sha256()
            h.update(str(int(self.tick)).encode("ascii"))
            for arm in sorted(self.arms):
                h.update(self.arms[arm].joints.astype(np.float32).tobytes())
                h.update(np.float32(self.arms[arm].gripper_opening).tobytes())
            for cam in sorted(self.cameras):
                frame = self.cameras[cam].rgb
                h.update(frame[::16, ::16].tobytes())
            self.obs_id = h.hexdigest()[:12]


@dataclass(frozen=True)
class ArmCommand:
    ee_pose: Optional[Pose]
    gripper: float
    joints: Optional[np.ndarray] = None


@dataclass(frozen=True)
class Budget:
    ticks_used: int
    ticks_limit: Optional[int]

    @property
    def remaining(self) -> Optional[int]:
        if self.ticks_limit is None:
            return None
        return max(0, int(self.ticks_limit) - int(self.ticks_used))

    def as_dict(self) -> dict[str, Optional[int]]:
        return {
            "ticks_used": int(self.ticks_used),
            "ticks_limit": None if self.ticks_limit is None else int(self.ticks_limit),
            "ticks_remaining": self.remaining,
        }


@dataclass(frozen=True)
class StepOutcome:
    observation: Observation
    episode_over: bool = False
    reason: Optional[str] = None


@dataclass
class RobotProfile:
    name: str
    arms: tuple[str, ...] = ("left", "right")
    cameras: dict[str, str] = field(default_factory=lambda: {
        "head": "cam_head",
        "left_wrist": "cam_left_wrist",
        "right_wrist": "cam_right_wrist",
    })
    wrist_camera: dict[str, str] = field(default_factory=lambda: {
        "left": "left_wrist",
        "right": "right_wrist",
    })
    grasp_offset: tuple[float, float, float] = (0.145, 0.0, 0.0)
    tool_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    closing_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    fingertip_beyond_grasp_m: float = 0.013
    table_z: Optional[float] = None
    control_hz: float = 25.0
    workspace_min: tuple[float, float, float] = (-0.70, -0.60, 0.765)
    workspace_max: tuple[float, float, float] = (0.70, 0.50, 1.52)
    kinematics: Any = None
    orientation_fn: Optional[Callable[[float, float, float], np.ndarray]] = None
    notes: str = ""


class RobotBackend:
    """Protocol implemented by both OfficialRoboDojoBackend and MockBackend."""

    profile: RobotProfile
    supports_reset: bool = False
    task: str = "unknown"

    def observe(self) -> Observation:
        raise NotImplementedError

    def step(self, commands: Mapping[str, ArmCommand]) -> StepOutcome:
        raise NotImplementedError

    def budget(self) -> Budget:
        raise NotImplementedError

    def instruction(self) -> str:
        raise NotImplementedError

    def detailed_instruction(self) -> str:
        return self.instruction()

    def close(self) -> None:
        return None
