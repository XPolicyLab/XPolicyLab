"""Optional support-height adjustment with measured manipulation feedback."""
from math import isfinite
from typing import Any

from disproof_rua.types import OperationStopped, Result
from ..actions import BaseMotion, CartesianMotion, ElevationControl
from ..base import ArmState


class Elevation:
    actions: Any
    home: dict[str, Any]
    max_opening_m: dict[str, float]
    required_actions = (ElevationControl, CartesianMotion)

    def adjust_height(self, height_m: float, *, timeout_s: float = 8.,
                      tolerance_m: float = .005) -> Result:
        """Adjust body support extension, not world TCP height, in metres.

        Choose a height inside state.elevation.limits_m after inspecting whole
        arm/load clearance. A different support height can improve a constrained
        approach, but higher is not necessarily better. This does not move the
        target object or change world coordinates. Inspect feedback and observe
        again afterward; previous images describe the pre-adjustment scene.
        Feedback includes measured support travel and world TCP displacement;
        these can differ when the arm or load encounters a constraint.
        No automatic height sweep, grasp retry or release occurs.
        """
        if not all(isfinite(v) for v in (height_m, timeout_s, tolerance_m)) or min(timeout_s, tolerance_m) <= 0:
            return Result('failure', 'Use a finite support height and positive execution limits')
        try:
            before = self.actions.read_elevation()
            if not before.limits_m[0] <= height_m <= before.limits_m[1]:
                return Result('failure', 'Requested height is outside measured hardware limits', before)
            previous = {name: ArmState(self.actions.read_tcp(effector=name),
                                       self.actions.read_gripper(effector=name)
                                       if name in self.max_opening_m else None)
                        for name in self.home}
            if abs(before.height_m - height_m) <= tolerance_m:
                result = Result('success', 'Measured height already reached; no adjustment issued')
            else:
                result = self.actions.move_elevation(height_m, timeout_s=timeout_s, tolerance_m=tolerance_m)
            measured = self.actions.read_elevation()
            effectors = {name: ArmState(self.actions.read_tcp(effector=name),
                                       self.actions.read_gripper(effector=name)
                                       if name in self.max_opening_m else None)
                         for name in self.home}
            lost_contact = []
            for name, arm in effectors.items():
                old_grip, new_grip = previous[name].gripper, arm.gripper
                if old_grip is not None and new_grip is not None and old_grip.holding is True and new_grip.holding is False:
                    lost_contact.append(name)
            feedback: dict[str, Any] = {'requested_height_m': height_m, 'elevation': measured,
                'height_change_m': measured.height_m - before.height_m,
                'remaining_height_error_m': height_m - measured.height_m,
                'tcp_displacement_m': {name: tuple(after - start for start, after in
                    zip(previous[name].pose.position, arm.pose.position))
                    for name, arm in effectors.items()},
                'effectors': effectors, 'contact_lost': lost_contact}
            if isinstance(self.actions, BaseMotion):
                feedback['base_pose'] = self.actions.read_base()
            if lost_contact:
                return Result('failure', 'Gripper contact was lost during height adjustment; inspect the load', feedback)
            if result.success and abs(measured.height_m - height_m) > tolerance_m:
                return Result('failure', 'Measured support height did not reach the requested extension', feedback)
            return Result(result.status, result.message, feedback)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
