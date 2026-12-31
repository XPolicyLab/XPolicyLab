"""Optional preview and single-use execution of one checked move."""
from disproof_rua.types import Pose, Result
from ..actions import MotionPreviewControl
from ..base import select_effector


class MotionPreview:
    actions: MotionPreviewControl
    home: dict[str, Pose]
    required_actions = (MotionPreviewControl,)

    def plan_move(self, target: Pose, *, effector: str | None = None, timeout_s: float = 8.,
                  position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12,
                  stop_on_stall: bool = False, sample_count: int | None = 8) -> dict:
        """Preview a move before approaching when clearance is uncertain.

        Previewing consumes no native control steps. It reports sampled world-frame TCP poses, nominal opposing pad
        points, the modeled gripper command, and the scope of the planning check.
        Use current observations to assess clearance for the hand and any load.
        The default returns up to eight preview points. An integer sample_count
        must be at least two and includes the start and end. None returns all
        native trajectory points and the start. Execution uses the same full
        checked trajectory regardless of sample_count. The reported native_steps
        counts planned commands. Execution may hold the last target to let it settle.
        An executable preview returns a plan_id and replaces any previous plan.
        A failed preview or a target already within tolerance does not replace it.
        """
        return self.actions.plan_move(
            target, effector=select_effector(self.home, effector), timeout_s=timeout_s,
            position_tolerance_m=position_tolerance_m, rotation_tolerance_rad=rotation_tolerance_rad,
            stop_on_stall=stop_on_stall, sample_count=sample_count,
        )

    def execute_move(self, plan_id: str) -> Result:
        """Run the same checked joint samples once and report measured arrival.

        Execute only while the plan is current. A stale or consumed plan ID
        fails before any motion is sent.
        """
        return self.actions.execute_move(plan_id)
