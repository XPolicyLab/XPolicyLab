"""Model-facing gripper intents.

The environment service speaks only the primitive protocol.  These request
models describe higher-level tool intentions and therefore live beside the
tool programs that expand them into one or more ``StepRequest`` values.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.contracts import (
    MAX_POSE_PATH_WAYPOINTS,
    Contract,
    FiniteFloat,
)

Profile = Literal["standard", "approach", "precision"]
MOVE_MAX_STEPS = MAX_POSE_PATH_WAYPOINTS


class MoveTarget(Contract):
    arm: str
    pose: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    gripper: FiniteFloat | None = Field(default=None, ge=0, le=1)


class MotionParameters(Contract):
    max_step_m: FiniteFloat
    position_tolerance_m: FiniteFloat
    orientation_tolerance_rad: FiniteFloat


MOTION_PROFILES: dict[str, MotionParameters] = {
    "standard": MotionParameters(max_step_m=0.04, position_tolerance_m=0.03, orientation_tolerance_rad=0.1),
    "approach": MotionParameters(max_step_m=0.04, position_tolerance_m=0.02, orientation_tolerance_rad=0.05),
    "precision": MotionParameters(max_step_m=0.01, position_tolerance_m=0.005, orientation_tolerance_rad=0.05),
}


class MoveRequest(Contract):
    preflight: bool = False
    targets: list[MoveTarget] = Field(min_length=1)
    profile: Profile = "standard"
    max_steps: int = Field(default=MOVE_MAX_STEPS, ge=1, le=MOVE_MAX_STEPS, strict=True)
    position_tolerance_m: FiniteFloat | None = Field(default=None, ge=0.001, le=0.1)
    orientation_tolerance_rad: FiniteFloat | None = Field(default=None, ge=0.02, le=0.5)

    def parameters(self) -> MotionParameters:
        defaults = MOTION_PROFILES[self.profile]
        return defaults.model_copy(update={key: getattr(self, key) for key in (
            "position_tolerance_m", "orientation_tolerance_rad"
        ) if getattr(self, key) is not None})


SETTLED_GRASP_MAX_STEPS = 10


class GripperRequest(Contract):
    arms: list[str] = Field(min_length=1)
    action: Literal["grasp", "release"]
    openings: dict[str, FiniteFloat] = Field(default_factory=dict)
    steps: int = Field(default=6, ge=1, le=12, strict=True)
    settle_close: bool = False


class HoldRequest(Contract):
    steps: int = Field(default=1, ge=1, le=40, strict=True)


class HomeRequest(Contract):
    initial_joints: dict[str, list[FiniteFloat]]
    lift_below_m: FiniteFloat
    lift_m: FiniteFloat = Field(gt=0)
