"""Real-time SafetyGuard verifying feedback liveness, overload, and safe command bounds."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from tvwla.config import SafetyConfig
from tvwla.embodiment.harness_base import HarnessBase
from tvwla.schemas.robot import ControlOutput, RobotFeedback


class SafetyGuard:
    """Hard deterministic safety boundary guarding every real-time control tick."""

    def __init__(self, harness: HarnessBase, safety_cfg: SafetyConfig) -> None:
        self.harness = harness
        self.cfg = safety_cfg

    def accepts_feedback(
        self, fb: RobotFeedback, now_s: float, normal_force_n: float = 0.0
    ) -> Tuple[bool, str]:
        if fb.estop:
            return False, "HARDWARE_ESTOP"
        if (now_s - fb.timestamp_s) > self.cfg.max_feedback_age_s:
            return False, "HARDWARE_TIMEOUT"
        if fb.q.shape != (self.harness.dof,) or not np.all(np.isfinite(fb.q)):
            return False, "INVALID_JOINT_STATE"
        if not np.all(np.isfinite(fb.dq)) or not np.all(np.isfinite(fb.tau)):
            return False, "NON_FINITE_FEEDBACK"
        if normal_force_n > self.cfg.hard_force_limit_n:
            return False, "FORCE_OVERLOAD"
        torque_ratio = float(np.max(np.abs(fb.tau) / np.maximum(self.harness.tau_limit, 1e-3)))
        if torque_ratio > self.cfg.hard_torque_ratio:
            return False, "TORQUE_OVERLOAD"
        return True, ""

    def accepts_command(self, cmd: ControlOutput, fb: RobotFeedback) -> Tuple[bool, str]:
        if not cmd.ok:
            return False, cmd.reason or "IK_INFEASIBLE"
        if not np.all(np.isfinite(cmd.q_des)) or not np.all(np.isfinite(cmd.dq_des)):
            return False, "NON_FINITE_COMMAND"
        if np.any(cmd.q_des < self.harness.q_lower - 1e-3) or np.any(
            cmd.q_des > self.harness.q_upper + 1e-3
        ):
            return False, "JOINT_LIMIT_VIOLATION"
        if np.any(np.abs(cmd.dq_des) > self.harness.dq_limit + 1e-2):
            return False, "VELOCITY_LIMIT_VIOLATION"
        # Hard check against severe self-collision penetration
        for cc in self.harness.self_collision_constraints(
            cmd.q_des, min_clearance_m=self.cfg.min_self_collision_m
        ):
            if cc.distance_m < -0.005:
                return False, f"SELF_COLLISION:{cc.pair_name}"
        return True, ""

    def safe_stop(self, fb: RobotFeedback) -> ControlOutput:
        """Immediate zero-velocity safe hold command."""
        return ControlOutput(
            q_des=fb.q.copy(),
            dq_des=np.zeros_like(fb.q),
            grip_des=float(fb.grip_pos),
            force_des=0.0,
            ok=True,
            solve_time_ms=0.0,
            reason="SAFE_STOP",
        )
