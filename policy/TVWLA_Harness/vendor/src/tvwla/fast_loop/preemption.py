"""Fast-loop tactile preemption monitor detecting empty grasps and severe slip drops."""

from __future__ import annotations

from typing import Optional, Tuple

from tvwla.schemas.ipc import FailureType
from tvwla.schemas.robot import ContactMode, RobotFeedback, TactileDescriptor


class GraspPreemptionMonitor:
    """Monitors lift/grasp tactile stream to trigger millisecond-level SOFT_FAIL preemption."""

    def __init__(self, servo_hz: int) -> None:
        self.servo_hz = max(int(servo_hz), 50)
        self.lift_onset_ticks = int(0.14 * self.servo_hz)
        self.empty_limit_ticks = max(6, int(0.016 * self.servo_hz))
        self.slip_limit_ticks = max(12, int(0.03 * self.servo_hz))
        self.reset()

    def reset(self) -> None:
        self._lift_ticks = 0
        self._empty_ticks = 0
        self._slip_ticks = 0

    def check(
        self, phase: str, check_contact: bool, is_grasp_skill: bool, desc: TactileDescriptor, fb: RobotFeedback
    ) -> Optional[Tuple[FailureType, str]]:
        """Return (FailureType, reason) if immediate preemption is required, else None."""
        if not (check_contact and is_grasp_skill and phase == "lift"):
            return None

        self._lift_ticks += 1
        if self._lift_ticks <= self.lift_onset_ticks:
            return None

        if desc.normal_force_total < 0.35:
            self._empty_ticks += 1
        else:
            self._empty_ticks = 0

        if (desc.hf_energy_total > 0.70 and desc.normal_force_total < 1.2) or (
            desc.mode == ContactMode.SLIP_TRANSITION and not fb.object_lifted
        ):
            self._slip_ticks += 1
        else:
            self._slip_ticks = max(0, self._slip_ticks - 1)

        if self._empty_ticks >= self.empty_limit_ticks:
            return (
                FailureType.MISS_GRASP,
                "Fast-loop preemption: empty grasp detected during lift (Fn < F_min)",
            )
        if self._slip_ticks >= self.slip_limit_ticks:
            return (
                FailureType.SLIP_DROP,
                "Fast-loop preemption: severe slip/drop detected (high E_hf + Fn drop)",
            )
        return None
