"""Official RoboDojo backend over the evaluator's public ``TASK_ENV`` interface.

Compliance guarantees:
1. Reads ONLY ``TASK_ENV.get_obs()`` (strict field allowlist: RGB images, arm proprioception,
   optional explicit camera calibration, and ``extra_info['detailed_instruction']``).
   Unknown keys inside ``extra_info`` and short ``instruction`` duplicates are never forwarded.
2. Drives the robot ONLY through ``TASK_ENV.take_action(action)`` and checks termination
   strictly through ``TASK_ENV.is_episode_end()``.
3. Never accesses evaluator step limits, internal step counters, internal flags, scoring
   internals, native depth, or scene layout files.
4. Termination is reported neutrally as ``"episode_ended"`` without distinguishing evaluator flags.
5. ``reset()`` is permanently disabled; arm bases are calibrated online at ``t=0`` from proprioception.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import numpy as np

from knowin_agent.backends.base import (
    ArmCommand,
    ArmState,
    Budget,
    CameraFrame,
    Observation,
    RobotBackend,
    RobotProfile,
    StepOutcome,
)
from knowin_agent.backends.robodojo.kinematics import ArxPlanner
from knowin_agent.backends.robodojo.optics import (
    OpticalCalibration,
    rig_calibration,
    validate_intrinsics,
    validate_rigid,
)
from knowin_agent.backends.robodojo.profile import arx_x5_profile, refresh_profile_from_model
from knowin_agent.core.se3 import Pose
from knowin_agent.robot_model.arx_x5 import ArxModel

FrameSink = Callable[[Observation], None]


def _as_rgb_uint8(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.dtype != np.uint8:
        raise ValueError(f"{name}: expected HxWx3 uint8 RGB frame, got shape={arr.shape}, dtype={arr.dtype}")
    return np.ascontiguousarray(arr[:, :, :3])


class _BaseRoboDojoBackend(RobotBackend):
    """Shared ARX-X5 kinematics, allowlisted observation conversion, and joint-hold helpers."""

    supports_reset = False

    def __init__(
        self,
        *,
        task: str,
        calibration: str = "constant",
        frame_sink: Optional[FrameSink] = None,
    ) -> None:
        if calibration not in ("constant", "none"):
            raise ValueError(f"calibration must be 'constant' or 'none', got {calibration!r}")
        self.task = str(task or "unknown")
        self.calibration_mode = calibration
        self.frame_sink = frame_sink
        self.model = ArxModel()
        self.planner = ArxPlanner(self.model)
        self.profile: RobotProfile = arx_x5_profile(self.planner)

        self._grip_commands: dict[str, float] = {}
        self._held_joints: dict[str, np.ndarray] = {}
        self._episode_over: bool = False
        self._reason: Optional[str] = None
        self._ticks_used: int = 0
        self._mount_calibration: dict[str, dict] = {}
        self._last: Observation

    def _init_from_raw_observation(self, raw: Mapping[str, Any]) -> None:
        """Initialize t=0 state and online proprioceptive arm-base calibration from raw observation."""
        self._last = self.convert_observation(raw, tick=0)
        self._held_joints = {
            arm: np.asarray(st.joints, dtype=np.float64).copy()
            for arm, st in self._last.arms.items()
        }
        self._mount_calibration = self.model.calibrate_from_proprioception(
            {arm: (st.joints, st.ee_pose) for arm, st in self._last.arms.items()}
        )
        refresh_profile_from_model(self.profile, self.model)
        self._emit(self._last)

    def _emit(self, obs: Observation) -> None:
        if self.frame_sink is not None:
            self.frame_sink(obs)

    def convert_observation(self, raw: Mapping[str, Any], *, tick: Optional[int] = None) -> Observation:
        """Convert raw ``get_obs()`` payload into a strictly allowlisted ``Observation``."""
        state = raw["state"]
        arms: dict[str, ArmState] = {}
        for arm in self.profile.arms:
            opening = float(np.asarray(state[f"{arm}_ee_joint_state"], dtype=np.float64).reshape(-1)[0])
            joints = np.asarray(state[f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)
            pose = Pose.from_array(np.asarray(state[f"{arm}_ee_pose"], dtype=np.float64))
            arms[arm] = ArmState(
                ee_pose=pose,
                joints=joints,
                gripper_command=self._grip_commands.setdefault(arm, opening),
                gripper_opening=opening,
            )

        vision = raw.get("vision") or {}
        missing = [native_name for native_name in self.profile.cameras.values() if native_name not in vision]
        if missing:
            raise KeyError(f"observation missing required cameras: {missing}")
        rgb_by_native = {
            native_name: _as_rgb_uint8(vision[native_name]["color"], native_name)
            for native_name in self.profile.cameras.values()
        }

        # Start from constant rig calibration (if enabled), then overlay any validated per-camera
        # explicit calibration from the observation without wiping unaffected cameras.
        calibrations: dict[str, OpticalCalibration] = (
            rig_calibration({a: arms[a].ee_pose for a in arms}, rgb_by_native)
            if self.calibration_mode == "constant"
            else {}
        )
        raw_cal = raw.get("camera_calibration")
        if isinstance(raw_cal, Mapping):
            logical_to_native = dict(self.profile.cameras)
            for key, entry in raw_cal.items():
                native_name = logical_to_native.get(str(key), str(key))
                if native_name not in rgb_by_native or not isinstance(entry, Mapping):
                    continue
                if "intrinsics" in entry and ("extrinsics_world" in entry or "extrinsics" in entry):
                    ext_key = "extrinsics_world" if "extrinsics_world" in entry else "extrinsics"
                    h, w = rgb_by_native[native_name].shape[:2]
                    size = (int(w), int(h))
                    k = validate_intrinsics(np.asarray(entry["intrinsics"], dtype=np.float64), size, native_name)
                    t = validate_rigid(np.asarray(entry[ext_key], dtype=np.float64), native_name)
                    calibrations[native_name] = OpticalCalibration(intrinsics=k, extrinsics=t, size=size)

        cameras: dict[str, CameraFrame] = {}
        for logical, native_name in self.profile.cameras.items():
            cal = calibrations.get(native_name)
            cameras[logical] = CameraFrame(
                name=logical,
                rgb=rgb_by_native[native_name],
                intrinsics=None if cal is None else cal.intrinsics,
                extrinsics=None if cal is None else cal.extrinsics,
                depth=None,
            )

        # Strict single-channel instruction extraction: allowlist ONLY detailed_instruction.
        raw_extra = raw.get("extra_info") if isinstance(raw.get("extra_info"), Mapping) else {}
        detailed = str(raw_extra.get("detailed_instruction") or "").strip()
        extra_allowlisted = {"detailed_instruction": detailed} if detailed else {}
        # Fall back to raw['instruction'] ONLY if official detailed_instruction is absent.
        primary_text = detailed if detailed else str(raw.get("instruction") or "").strip()

        resolved_tick = int(self._ticks_used if tick is None else tick)
        return Observation(
            tick=resolved_tick,
            arms=arms,
            cameras=cameras,
            instruction=primary_text,
            detailed_instruction=detailed,
            extra_info=extra_allowlisted,
        )

    def build_native_action(self, commands: Mapping[str, ArmCommand]) -> dict[str, np.ndarray]:
        expected = set(self.profile.arms)
        if set(commands) != expected:
            raise ValueError(f"expected commands for {sorted(expected)}, got {sorted(commands)}")
        joint_mode = all(commands[a].joints is not None for a in self.profile.arms)
        action: dict[str, np.ndarray] = {}
        for arm in self.profile.arms:
            cmd = commands[arm]
            if joint_mode:
                action[f"{arm}_arm_joint_state"] = np.asarray(cmd.joints, dtype=np.float64)
            else:
                pose = cmd.ee_pose if cmd.ee_pose is not None else self.model.fk(arm, cmd.joints)
                action[f"{arm}_ee_pose"] = np.asarray(pose.array(), dtype=np.float64)
            action[f"{arm}_ee_joint_state"] = np.array([float(np.clip(cmd.gripper, 0.0, 1.0))], dtype=np.float64)
        return action

    def locked_hold_commands(self) -> dict[str, ArmCommand]:
        """Build PD joint-hold commands matching the most recently locked arm/gripper setpoints."""
        return {
            arm: ArmCommand(
                ee_pose=None,
                gripper=self._grip_commands.get(arm, st.gripper_command),
                joints=self._held_joints.get(arm, np.asarray(st.joints, dtype=np.float64)).copy(),
            )
            for arm, st in self._last.arms.items()
        }

    def locked_hold_action(self) -> dict[str, np.ndarray]:
        """Build a native joint-hold action dict matching the most recently locked setpoints."""
        return self.build_native_action(self.locked_hold_commands())

    def observe(self) -> Observation:
        return self._last

    def reset(self) -> Observation:
        raise RuntimeError("reset is disabled under official evaluation boundaries")

    def budget(self) -> Budget:
        return Budget(int(self._ticks_used), None)

    def instruction(self) -> str:
        return self._last.detailed_instruction or self._last.instruction

    def detailed_instruction(self) -> str:
        return self._last.detailed_instruction

    def evaluation(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "official": True,
            "episode_over": self._episode_over,
            "reason": self._reason,
            "budget": self.budget().as_dict(),
            "mount_calibration": dict(self._mount_calibration),
        }

    def close(self) -> None:
        return None


class OfficialRoboDojoBackend(_BaseRoboDojoBackend):
    """Strict allowlisted adapter wrapping the official RoboDojo ``TASK_ENV`` public methods."""

    def __init__(
        self,
        task_env: Any,
        *,
        task: Optional[str] = None,
        calibration: str = "constant",
        frame_sink: Optional[FrameSink] = None,
    ) -> None:
        self.native = task_env
        resolved_task = str(task or getattr(task_env, "task_name", None) or "unknown")
        super().__init__(task=resolved_task, calibration=calibration, frame_sink=frame_sink)
        self._init_from_raw_observation(self.native.get_obs())

    @classmethod
    def attach(
        cls,
        task_env: Any,
        task: Optional[str] = None,
        *,
        frame_sink: Optional[FrameSink] = None,
    ) -> "OfficialRoboDojoBackend":
        return cls(task_env, task=task, calibration="constant", frame_sink=frame_sink)

    def _fetch(self) -> Observation:
        return self.convert_observation(self.native.get_obs(), tick=self._ticks_used)

    def step(self, commands: Mapping[str, ArmCommand]) -> StepOutcome:
        if self._episode_over:
            raise RuntimeError("episode is over")
        action = self.build_native_action(commands)
        for arm in self.profile.arms:
            self._grip_commands[arm] = float(np.clip(commands[arm].gripper, 0.0, 1.0))
            if commands[arm].joints is not None:
                self._held_joints[arm] = np.asarray(commands[arm].joints, dtype=np.float64).copy()
        self.native.take_action(action)
        self._ticks_used += 1
        ended = bool(self.native.is_episode_end())
        self._last = self._fetch()
        if ended:
            self._episode_over = True
            self._reason = "episode_ended"
            self._emit(self._last)
            return StepOutcome(self._last, episode_over=True, reason="episode_ended")
        self._emit(self._last)
        return StepOutcome(self._last)

    def hold_until_end(self) -> int:
        """Hold locked PD joint setpoints until the evaluator terminates the episode."""
        held = 0
        locked = {
            arm: self._held_joints.get(arm, np.asarray(st.joints, dtype=np.float64)).copy()
            for arm, st in self._last.arms.items()
        }
        while not self._episode_over:
            cmds = {
                arm: ArmCommand(
                    ee_pose=None,
                    gripper=self._grip_commands.get(arm, st.gripper_command),
                    joints=locked[arm],
                )
                for arm, st in self._last.arms.items()
            }
            self.step(cmds)
            held += 1
        return held
