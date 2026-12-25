"""Core robot data containers and abstract environment bridge contract."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses as dc
import hashlib
from typing import Any

import numpy as np

from .transforms import Pose

Vec3 = tuple[float, float, float]
ImageHW = tuple[int, int]
JointArray = np.ndarray
ArrayOpt = np.ndarray | None
OptInt = int | None
OptStr = str | None
ScalarVal = float
TextVal = str
FlagVal = bool
PlannerRef = Any
OrientationCallback = Callable[[float, float, float], np.ndarray] | None

_ARMS_PAIR: tuple[str, ...] = ("left", "right")
_CAM_BINDING_PAIRS: tuple[tuple[str, str], ...] = (
    ("head", "cam_head"),
    ("left_wrist", "cam_left_wrist"),
    ("right_wrist", "cam_right_wrist"),
)
_WRIST_BINDING_PAIRS: tuple[tuple[str, str], ...] = (
    ("left", "left_wrist"),
    ("right", "right_wrist"),
)
_GRASP_OFFSET_DEFAULT: Vec3 = (0.145, 0.0, 0.0)
_TOOL_AXIS_DEFAULT: Vec3 = (1.0, 0.0, 0.0)
_CLOSING_AXIS_DEFAULT: Vec3 = (0.0, 1.0, 0.0)
_TIP_BEYOND_GRASP_M: float = 0.013
_DEFAULT_HZ: float = 25.0
_WS_MIN_DEFAULT: Vec3 = (-0.70, -0.60, 0.765)
_WS_MAX_DEFAULT: Vec3 = (0.70, 0.50, 1.52)


def _copy_cam_map() -> dict[str, str]:
    return dict(_CAM_BINDING_PAIRS)


def _copy_wrist_map() -> dict[str, str]:
    return dict(_WRIST_BINDING_PAIRS)


def _digest_observation(
    tick_idx: int,
    arms_map: Mapping[str, ArmState],
    cams_map: Mapping[str, CameraFrame],
) -> str:
    hasher = hashlib.sha256()
    hasher.update(str(int(tick_idx)).encode("ascii"))
    for side in sorted(arms_map):
        arm_snap = arms_map[side]
        joints_f32 = np.asarray(arm_snap.joints, dtype=np.float32)
        opening_f32 = np.float32(arm_snap.gripper_opening)
        hasher.update(joints_f32.tobytes())
        hasher.update(opening_f32.tobytes())
    for cam_key in sorted(cams_map):
        decimated = cams_map[cam_key].rgb[::16, ::16]
        hasher.update(decimated.tobytes())
    return hasher.hexdigest()[:12]


def _not_implemented(method_name: str) -> NotImplementedError:
    return NotImplementedError(f"EnvInterface.{method_name} requires subclass implementation")


@dc.dataclass
class EmbodimentSpec:
    """Hardware geometry, camera aliases, and kinematics hooks for a robot rig."""

    name: TextVal
    arms: tuple[str, ...] = _ARMS_PAIR
    cameras: dict[str, str] = dc.field(default_factory=_copy_cam_map)
    wrist_camera: dict[str, str] = dc.field(default_factory=_copy_wrist_map)
    grasp_offset: Vec3 = _GRASP_OFFSET_DEFAULT
    tool_axis: Vec3 = _TOOL_AXIS_DEFAULT
    closing_axis: Vec3 = _CLOSING_AXIS_DEFAULT
    fingertip_beyond_grasp_m: float = _TIP_BEYOND_GRASP_M
    table_z: float | None = None
    control_hz: float = _DEFAULT_HZ
    workspace_min: Vec3 = _WS_MIN_DEFAULT
    workspace_max: Vec3 = _WS_MAX_DEFAULT
    kinematics: PlannerRef = None
    orientation_fn: OrientationCallback = None
    notes: TextVal = ""


@dc.dataclass(frozen=True)
class Budget:
    """Elapsed tick counter with an optional horizon cap."""

    ticks_used: int
    ticks_limit: OptInt

    @property
    def remaining(self) -> OptInt:
        limit = self.ticks_limit
        if limit is not None:
            left = int(limit) - int(self.ticks_used)
            return left if left > 0 else 0
        return None

    def as_dict(self) -> dict[str, OptInt]:
        used = int(self.ticks_used)
        cap = None if self.ticks_limit is None else int(self.ticks_limit)
        return {"ticks_used": used, "ticks_limit": cap, "ticks_remaining": self.remaining}


@dc.dataclass(frozen=True)
class CameraFrame:
    """Single camera RGB array with optional depth and calibration matrices."""

    name: TextVal
    rgb: np.ndarray
    intrinsics: ArrayOpt = None
    extrinsics: ArrayOpt = None
    depth: ArrayOpt = None

    @property
    def shape(self) -> ImageHW:
        height, width = self.rgb.shape[:2]
        return (int(height), int(width))

    def __repr__(self) -> str:
        h, w = self.shape
        has_d = self.depth is not None
        return f"CameraFrame(name={self.name!r}, shape=({h}, {w}), has_depth={has_d})"


@dc.dataclass(frozen=True)
class ArmState:
    """Instantaneous flange pose, joint vector, and gripper measurements."""

    ee_pose: Pose
    joints: JointArray
    gripper_command: ScalarVal
    gripper_opening: ScalarVal


@dc.dataclass(frozen=True)
class ArmCommand:
    """Per-arm setpoint carrying Cartesian pose, joint angles, or both."""

    ee_pose: Pose | None
    gripper: ScalarVal
    joints: ArrayOpt = None


ArmStateTable = dict[str, ArmState]
CameraTable = dict[str, CameraFrame]
CommandTable = Mapping[str, ArmCommand]


@dc.dataclass
class Observation:
    """Synchronized sensory snapshot captured at one discrete control step."""

    tick: int
    arms: ArmStateTable
    cameras: CameraTable
    instruction: TextVal = str()
    detailed_instruction: TextVal = str()
    extra_info: dict[str, Any] = dc.field(default_factory=dict)
    obs_id: TextVal = str()

    def __post_init__(self) -> None:
        if self.obs_id:
            return
        self.obs_id = _digest_observation(self.tick, self.arms, self.cameras)


@dc.dataclass(frozen=True)
class StepOutcome:
    """Environment transition bundle returned after executing one control tick."""

    observation: Observation
    episode_over: FlagVal = False
    reason: OptStr = None


class EnvInterface:
    """Abstract control protocol shared by local and RPC environment bridges."""

    profile: EmbodimentSpec
    supports_reset: FlagVal = False
    task: TextVal = "unknown"

    def observe(
        self,
    ) -> Observation:
        """Capture the latest synchronized observation without advancing time."""
        raise _not_implemented("observe")

    def step(
        self,
        commands: CommandTable,
    ) -> StepOutcome:
        """Apply per-arm commands for one tick and return the transition outcome."""
        raise _not_implemented("step")

    def budget(
        self,
    ) -> Budget:
        """Return ticks consumed and the optional episode horizon."""
        raise _not_implemented("budget")

    def instruction(
        self,
    ) -> TextVal:
        """Return the concise task instruction string for the active episode."""
        raise _not_implemented("instruction")

    def detailed_instruction(
        self,
    ) -> TextVal:
        """Return extended task instructions, defaulting to the concise text."""
        text = self.instruction()
        return text

    def close(
        self,
    ) -> None:
        """Release any underlying simulator or transport resources."""
        return None
