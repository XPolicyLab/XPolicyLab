"""Measured paired lifting for devices with native coordinated motion."""
from math import ceil, isfinite
from typing import Any

from disproof_rua.types import OperationStopped, Pose, Result
from ..actions import CartesianMotion, CoordinatedMotion, GripperControl
from .. import library as lib


class CoordinatedLifting:
    actions: Any
    max_opening_m: dict[str, float]
    required_actions = (CartesianMotion, CoordinatedMotion, GripperControl)

    def lift_both(self, height: float = .08, step: float = .02, *, observed_hold: bool = False) -> Result:
        """Raise two confirmed grips in short paired motions without releasing.

        Confirm scene clearance first. Stop on lost/unknown holding or any
        partial motion; holding sensors do not identify the objects or prove
        that a shared load stays rigid throughout the native path.
        Supply observed_hold only after visually confirming both grips on an
        unsensed device. It never overrides a negative measured result.
        """
        if not all(isfinite(v) and v > 0 for v in (height, step)) or not isfinite(height / step):
            return Result('failure', 'Use positive finite lift height and step in metres')
        effectors = tuple(self.max_opening_m)
        if len(effectors) != 2:
            return Result('failure', 'Paired lifting requires exactly two effectors')
        try:
            start = {effector: self.actions.read_tcp(effector=effector) for effector in effectors}
            measured = start
            for index in range(1, max(1, ceil(height / step)) + 1):
                for effector in effectors:
                    grip = self.actions.read_gripper(effector=effector)
                    if grip.holding is not True and not (observed_hold and grip.holding is None):
                        return Result('unknown', 'Both grips must confirm holding; observe before lifting', grip)
                targets = {effector: lib.offset_pose(pose, dz=min(height, index * step))
                           for effector, pose in start.items()}
                result = self.actions.move_tcps(targets)
                if not result.success:
                    return result
                if not isinstance(result.value, dict) or any(
                        not isinstance(result.value.get(effector), Pose) for effector in effectors):
                    return Result('unknown', 'Paired endpoints are unmeasured; observe before continuing')
                measured = result.value
            visual_recheck = False
            for effector in effectors:
                grip = self.actions.read_gripper(effector=effector)
                if observed_hold and grip.holding is None:
                    visual_recheck = True
                    continue
                if grip.holding is not True:
                    return Result('unknown', 'Holding changed during the lift; observe before continuing', grip)
            if visual_recheck:
                return Result('unknown', 'Paired lift reached; inspect RGB to confirm both grips', measured)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        return Result('success', 'Paired lift reached; both grips report holding', measured)
