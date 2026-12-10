"""Lightweight synthetic dual-arm mock backend for offline testing and debug mode."""

from __future__ import annotations

from typing import Mapping, Optional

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
from knowin_agent.backends.robodojo.optics import rig_calibration
from knowin_agent.backends.robodojo.profile import arx_x5_profile
from knowin_agent.core.se3 import Pose
from knowin_agent.robot_model.arx_x5 import ArxModel


class MockBackend(RobotBackend):
    """Deterministic kinematic dual-arm simulator with synthetic calibrated RGB frames."""

    supports_reset = False

    def __init__(
        self,
        *,
        task: str = "synthetic_manipulation",
        detailed_instruction: str = "Move the target object to the goal location, release it, and return both arms to their initial poses.",
        step_limit: int = 400,
        thin_object_opening: Optional[float] = None,
    ) -> None:
        self.task = task
        self._detailed = detailed_instruction
        self._step_limit = int(step_limit)
        self._tick = 0
        self._episode_over = False
        self._thin_object_opening = thin_object_opening
        self.model = ArxModel()
        self.planner = ArxPlanner(self.model)
        self.profile: RobotProfile = arx_x5_profile(self.planner)

        # Clean reachable initial joint configurations pointing +y.
        self._joints: dict[str, np.ndarray] = {
            "left": np.array([0.0, 0.72, 1.35, -0.63, 0.0, 0.0], dtype=np.float64),
            "right": np.array([0.0, 0.72, 1.35, -0.63, 0.0, 0.0], dtype=np.float64),
        }
        self._grip: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._grip_actual: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._last = self._render_obs()

    def _render_rgb(self, cam_name: str) -> np.ndarray:
        h, w = 480, 640
        yy, xx = np.mgrid[0:h, 0:w]
        base = ((xx * 3 + yy * 5 + self._tick * 7) % 180 + 40).astype(np.uint8)
        rgb = np.stack(
            [
                base,
                ((base.astype(np.int32) + (60 if "left" in cam_name else 20)) % 255).astype(np.uint8),
                ((base.astype(np.int32) + (90 if "right" in cam_name else 40)) % 255).astype(np.uint8),
            ],
            axis=-1,
        )
        return rgb

    def _render_obs(self) -> Observation:
        arms: dict[str, ArmState] = {}
        ee_poses: dict[str, Pose] = {}
        for arm in ("left", "right"):
            pose = self.model.fk(arm, self._joints[arm])
            ee_poses[arm] = pose
            arms[arm] = ArmState(
                ee_pose=pose,
                joints=self._joints[arm].copy(),
                gripper_command=float(self._grip[arm]),
                gripper_opening=float(self._grip_actual[arm]),
            )
        raw_rgb = {native: self._render_rgb(native) for native in self.profile.cameras.values()}
        cals = rig_calibration(ee_poses, raw_rgb)
        cameras = {
            logical: CameraFrame(
                name=logical,
                rgb=raw_rgb[native],
                intrinsics=cals[native].intrinsics,
                extrinsics=cals[native].extrinsics,
                depth=None,
            )
            for logical, native in self.profile.cameras.items()
        }
        return Observation(
            tick=self._tick,
            arms=arms,
            cameras=cameras,
            instruction=self._detailed,
            detailed_instruction=self._detailed,
            extra_info={"detailed_instruction": self._detailed},
        )

    def observe(self) -> Observation:
        return self._last

    def step(self, commands: Mapping[str, ArmCommand]) -> StepOutcome:
        if self._episode_over:
            raise RuntimeError("episode is over")
        for arm in ("left", "right"):
            cmd = commands[arm]
            if cmd.joints is not None:
                self._joints[arm] = np.asarray(cmd.joints, dtype=np.float64).copy()
            elif cmd.ee_pose is not None:
                sol, _, _ = self.model.ik(arm, cmd.ee_pose, seed=self._joints[arm], check_surface=False)
                if sol is not None:
                    self._joints[arm] = sol
            g = float(np.clip(cmd.gripper, 0.0, 1.0))
            self._grip[arm] = g
            if g < 0.1 and self._thin_object_opening is not None:
                self._grip_actual[arm] = float(self._thin_object_opening)
            else:
                self._grip_actual[arm] = g
        self._tick += 1
        self._last = self._render_obs()
        if self._tick >= self._step_limit:
            self._episode_over = True
            return StepOutcome(self._last, episode_over=True, reason="episode_ended")
        return StepOutcome(self._last)

    def budget(self) -> Budget:
        return Budget(self._tick, self._step_limit)

    def instruction(self) -> str:
        return self._detailed

    def detailed_instruction(self) -> str:
        return self._detailed


def demo_world(**kwargs) -> MockBackend:
    return MockBackend(**kwargs)
