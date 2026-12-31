"""Observed target approach and bounded base-motion progress feedback."""
from math import cos, isfinite, sin
from collections.abc import Iterable
from typing import Any

from disproof_rua.types import Object, OperationStopped, Pose, Result
from ..actions import BaseMotion
from .. import library as lib


class Navigation:
    actions: Any
    required_actions = (BaseMotion,)

    def turn_to(self, yaw_rad: float, timeout_s: float = 10.) -> Result:
        """Turn to a world heading for observation, allowing measured XY drift.

        Only heading is the goal here. The returned pose records the actual
        position; this does not establish arrival at an operating station.
        Check body/arm clearance before turning, then explicitly observe again.
        """
        if not isfinite(yaw_rad) or not isfinite(timeout_s) or timeout_s <= 0:
            return Result('failure', 'Use a finite world yaw and positive turn budget')
        remaining, stalled = timeout_s, 0
        quaternion = (0., 0., sin(yaw_rad / 2), cos(yaw_rad / 2))
        try:
            measured = self.actions.read_base()
            while remaining > 1e-8:
                target = Pose(measured.position, quaternion)
                _, heading = lib.planar_error(measured, target)
                if heading <= .05:
                    return Result('success', 'Heading reached; use the returned measured position', measured)
                duration = min(4., remaining)
                result = self.actions.move_base(target, timeout_s=duration)
                remaining -= duration
                if result.status not in ('success', 'failure'):
                    return result
                if not result.success and not isinstance(result.value, Pose):
                    return result
                measured = result.value if isinstance(result.value, Pose) else self.actions.read_base()
                _, next_heading = lib.planar_error(measured, target)
                if next_heading <= .05:
                    return Result('success', 'Heading reached; use the returned measured position', measured)
                stalled = 0 if heading - next_heading >= .01 else stalled + 1
                if stalled >= 2:
                    return Result('failure', 'Turn made no measured heading progress; inspect clearance', measured)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        return Result('failure', 'Turn execution budget exhausted', measured)

    def navigate(self, target: Pose, timeout_s: float = 20., *,
                 obstacles: Iterable[Object] = (), clearance: float = .4) -> Result:
        """Move in short execution segments; stop on measured lack of progress.

        timeout_s is the total requested controller-execution budget, not a new
        budget for each segment. A partial arrival remains a failure until the
        native Action confirms XY/yaw arrival. Target Z does not change support
        elevation; the returned full pose remains a measured body reference.
        Explicit observed obstacles enable a padded XY route. clearance must
        include the body/load and tracking error; hidden obstacles remain unknown.
        Inspect clearance before motion and observe again afterward.
        """
        if not isinstance(target, Pose) or not isfinite(timeout_s) or timeout_s <= 0:
            return Result('failure', 'Use a base Pose and positive finite navigation budget')
        remaining, stalled, previous_phase = timeout_s, 0, None
        try:
            current = self.actions.read_base()
            try:
                waypoints = lib.navigation_waypoints(current, target,
                                                     (obj.region for obj in obstacles), clearance)
            except ValueError as exc:
                return Result('failure', str(exc))
            while remaining > 1e-8:
                target = waypoints[0]
                distance, heading = lib.planar_error(current, target)
                phase = 'turn' if heading > .05 else 'translate'
                if phase != previous_phase:
                    stalled = 0
                # A turn can shift the measured base centre. Once its heading is
                # aligned, correct position against the original final target.
                goal = Pose(current.position, target.quaternion) if phase == 'turn' else target
                duration = min(4., remaining)
                result = self.actions.move_base(goal, timeout_s=duration)
                remaining -= duration
                if result.success and goal == target:
                    if len(waypoints) == 1:
                        return result
                    waypoints.pop(0)
                    current = result.value if isinstance(result.value, Pose) else self.actions.read_base()
                    stalled, previous_phase = 0, None
                    continue
                if result.status not in ('success', 'failure'):
                    return result
                if not result.success and not isinstance(result.value, Pose):
                    return result
                measured = result.value if isinstance(result.value, Pose) else self.actions.read_base()
                next_distance, next_heading = lib.planar_error(measured, target)
                if phase == 'turn':
                    progressing = next_heading <= .05 or heading - next_heading >= .01
                else:
                    progressing = distance - next_distance >= .005 or heading - next_heading >= .01
                stalled = 0 if progressing else stalled + 1
                current = measured
                previous_phase = phase
                if stalled >= 2:
                    return Result('failure', 'Base made no measured progress in two segments; '
                                  'observe and choose another station or route before retrying', measured)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        return Result('failure', 'Navigation execution budget exhausted; inspect the measured '
                      'pose and scene before continuing', current)

    def approach(self, target: Object, standoff: float = .6, *,
                 direction: tuple[float, float] | None = None,
                 obstacles: Iterable[Object] = (), clearance: float = .4,
                 timeout_s: float = 20.) -> Result:
        """Face an observed target from a chosen base-centre standoff.

        Select an accessible visible fixture/target. standoff is measured from
        its visible XY footprint and must include robot-body clearance. direction
        is an optional world-XY vector from the desired base side into the target.
        Reobserve after motion; a reached station does not establish arm reach,
        object identity, a clear path or completed task success.
        """
        try:
            goal = lib.approach_pose(target.region, self.actions.read_base(), standoff, direction)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        except ValueError as exc:
            return Result('failure', str(exc))
        return self.navigate(goal, timeout_s, obstacles=obstacles, clearance=clearance)
