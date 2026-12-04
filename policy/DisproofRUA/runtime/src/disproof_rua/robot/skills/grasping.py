"""Shared grasp phases and measured, bounded approach recovery."""
from collections.abc import Sequence
from math import ceil, isfinite
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from disproof_rua.types import OperationStopped, Pose, Region, Result, Object, GripperState
from ..actions import CartesianMotion, GripperControl, MotionAnalysis
from ..base import select_effector
from .. import library as lib
from .motion import reach_pose, load_change
from .scene import configure_scene, observed_region


_GRIPPER_DURATION_S = .8


class Grasping:
    actions: Any
    max_opening_m: dict[str, float]
    required_actions = (CartesianMotion, GripperControl)

    def pick(self, target: Object, clearance: float = .08, depth: float = .015,
             edge: str | None = None, *, effector: str | None = None,
             approach: tuple[float, float, float] | None = None,
             closing_axis: tuple[float, float, float] | None = None,
             resume: bool = False, stop_on_stall: bool = False,
             opening: float = 1., position_tolerance_m: float | None = None,
             rotation_tolerance_rad: float | None = None) -> Result:
        """Grasp and lift with measured approach height and bounded recovery.

        edge (-x/+x/-y/+y) selects an observed rim. Holding sensors do not identify
        the target. Failures return for another scene check before continuing.
        approach is the world direction into a visible contact patch; closing_axis
        is the jaw-closing direction. Omission retains the downward grasp.
        resume=True skips opening and approach only for a measured open, empty
        hand already on the selected approach. Reobserve before resuming.
        stop_on_stall permits yielding on a TCP plateau during any motion;
        choose grasp plus explicit moves when stages need different permissions.
        opening is the normalized entry opening; closure still requests zero.
        Optional tolerances apply to the final contact descent, as with
        grasp_proposal(); transit and lift retain device defaults.
        On controllers with observed execution geometry, an unbound load makes
        environment clearance unknown. Observe the held body and bind
        set_motion_scene(carried=...) to check carrying clearance explicitly.
        """
        name = select_effector(self.max_opening_m, effector)
        result, above = self._grasp(target, name, clearance, depth, edge, approach,
                                    closing_axis, resume, stop_on_stall, opening,
                                    position_tolerance_m, rotation_tolerance_rad)
        if not result.success:
            return result
        if approach is not None:
            return self.lift(clearance, effector=name, stop_on_stall=stop_on_stall)
        assert above is not None
        result = reach_pose(self.actions, above, name, stop_on_stall=stop_on_stall)
        if not result.success:
            return Result(result.status,
                f'Grip was closed; lift stopped: {result.message}. '
                'Observe the held object before lifting again or explicitly releasing', result.value)
        return confirm_holding(self.actions, name)

    def grasp(self, target: Object, clearance: float = .08, depth: float = .015,
              edge: str | None = None, *, effector: str | None = None,
              approach: tuple[float, float, float] | None = None,
              closing_axis: tuple[float, float, float] | None = None,
              resume: bool = False, stop_on_stall: bool = False,
              opening: float = 1., position_tolerance_m: float | None = None,
              rotation_tolerance_rad: float | None = None) -> Result:
        """Approach and close without lifting, so multiple grips can be prepared.

        The same geometry and bounded recovery as pick apply. Confirm load
        identity and clearance before subsequent single or paired lifting.
        For a handle or side grip, supply a world approach direction and optional
        jaw-closing axis. Directional approaches stop on any failed motion.
        After reobserving, resume=True can continue a partial open-hand approach
        without reopening or returning to its beginning. It never regrips a load.
        stop_on_stall permits yielding before arrival to inspect and decide the
        next action. It does not infer contact, reachability or grasp readiness.
        opening explicitly selects entry jaw width in (0, 1], default fully open.
        Optional tolerances apply to the contact descent; omitted values retain
        the device defaults. Approach motions keep their normal defaults.
        """
        name = select_effector(self.max_opening_m, effector)
        result, _ = self._grasp(target, name, clearance, depth, edge, approach,
                                closing_axis, resume, stop_on_stall, opening,
                                position_tolerance_m, rotation_tolerance_rad)
        return result

    def grasp_at(self, position_m: tuple[float, float, float], *,
                 approach: tuple[float, float, float],
                 closing_axes: Sequence[tuple[float, float, float]], span_m: float,
                 effector: str | None = None, clearance: float = .06, opening: float = 1.,
                 contact: Object | Region | None = None, probe_lift_m: float = 0.,
                 step_budget: int | None = None) -> Result:
        """Grasp a measured world pinch point without requiring an object cloud.

        Give one to six signed jaw directions that are all admissible for this
        contact, and a measured upper bound on the span across those jaws. The
        approach points into the grasp. No opposite jaw direction is added.
        Optional contact is a separately observed local patch, not a volume
        invented from the point. Motion analysis must clear the approach.
        Confirm the hand is empty before calling if holding is unmeasured.

        A positive probe_lift_m requests a bounded vertical check, not a
        transfer. With unmeasured holding, use a visible landmark before and
        after the lift and call verify_grasp. The result exposes both TCP poses;
        a closure echo or completed lift does not confirm a grip. Supply a
        budget to rule out candidates whose estimated native steps do not fit.
        Later replanning and settling can still change the actual cost.
        """
        name = select_effector(self.max_opening_m, effector)
        motion_analysis = self.actions
        if not isinstance(motion_analysis, MotionAnalysis):
            return Result('unknown', 'Sparse grasp needs checked motion analysis', {'stage': 'planning'})
        if (not all(isfinite(v) for v in (span_m, clearance, opening, probe_lift_m))
                or span_m <= 0 or clearance <= 0 or not 0 < opening <= 1
                or not 0 <= probe_lift_m <= clearance or not 1 <= len(closing_axes) <= 6):
            return Result('failure', 'Use positive span and clearance, one to six axes, and a probe no higher than clearance',
                          {'stage': 'geometry'})
        if step_budget is not None and (type(step_budget) is not int or step_budget < 0):
            return Result('failure', 'Step budget must be a nonnegative integer', {'stage': 'budget'})
        if step_budget == 0:
            return Result('failure', 'No steps remain for a grasp', {'stage': 'budget'})
        try:
            patch = observed_region(contact)
            grip = self.actions.read_gripper(effector=name)
            if grip.holding is True:
                return Result('unknown', 'A held object must be resolved before another grasp', {'stage': 'geometry'})
            width = self.actions.read_gripper_width(effector=name, opening=opening)
            if not isfinite(width) or span_m >= width:
                return Result('failure', 'Measured span leaves no entry clearance at the selected opening',
                              {'stage': 'geometry'})
            current = self.actions.read_tcp(effector=name)
            candidates = []
            for axis in closing_axes:
                rotation = lib.grasp_rotation(approach, axis, current, allow_flip=False)
                orientation = tuple(rotation.as_quat())
                target = Pose(position_m, orientation)
                above = Pose(tuple(np.asarray(position_m) - clearance * rotation.as_matrix()[:, 2]), orientation)
                candidates.append((above, target))
        except OperationStopped as exc:
            return Result(exc.status, exc.message, {'stage': 'geometry'})
        except (TypeError, ValueError) as exc:
            return Result('failure', str(exc), {'stage': 'geometry'})

        try:
            choice, reports = _choose_grasp_route(motion_analysis, candidates, name, opening, patch,
                                                  probe_lift_m, step_budget)
        except OperationStopped as exc:
            return Result(exc.status, exc.message, {'stage': 'planning'})
        if choice is None:
            over_budget = any(report['status'] == 'over_budget' for report in reports)
            uncertain = any(report['status'] == 'unknown' for report in reports)
            stage = 'budget' if over_budget else 'planning'
            message = 'No checked route fits the remaining steps' if over_budget else 'No grasp candidate has a clear route'
            return Result('unknown' if uncertain else 'failure', message, {'stage': stage, 'candidates': reports})
        above, target = candidates[choice]
        result, _ = execute_grasp(self.actions, above, target, name, contact=patch, opening=opening,
                                  stop_on_stall=True, probe_lift_m=probe_lift_m)
        feedback = result.value if isinstance(result.value, dict) else {'measurement': result.value}
        return Result(result.status, result.message, {'stage': 'execution', **feedback,
                                                       'selected_candidate': choice, 'candidates': reports})

    def verify_grasp(self, before_lift: Pose, object_before_m: tuple[float, float, float] | None,
                     object_after_m: tuple[float, float, float] | None, *, tolerance_m: float = .005,
                     effector: str | None = None) -> Result:
        """Check whether one identified landmark followed the probe TCP motion.

        Supply the same landmark in fresh RGB observations immediately before
        and after the probe. Use None if it is not visible or not measurable.
        Choose tolerance for the measurement accuracy. Success is evidence of
        following during the probe, not a guarantee of grip during transport.
        """
        if not isfinite(tolerance_m) or tolerance_m <= 0:
            return Result('failure', 'Verification needs a positive finite tolerance in metres')
        if not isinstance(before_lift, Pose):
            return Result('failure', 'Verification needs the measured TCP pose before lifting')
        if object_before_m is None or object_after_m is None:
            return Result('unknown', 'The same object landmark must be measured before and after the probe')
        try:
            before, after = np.asarray(object_before_m, dtype=float), np.asarray(object_after_m, dtype=float)
        except (TypeError, ValueError):
            return Result('failure', 'Verification requires finite world RGB landmarks')
        if any(point.shape != (3,) or not np.isfinite(point).all() for point in (before, after)):
            return Result('failure', 'Verification requires finite world RGB landmarks')
        name = select_effector(self.max_opening_m, effector)
        try:
            current = self.actions.read_tcp(effector=name)
            holding = self.actions.read_gripper(effector=name).holding
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        change = Rotation.from_quat(current.quaternion) * Rotation.from_quat(before_lift.quaternion).inv()
        expected = np.asarray(current.position) + change.apply(before - before_lift.position)
        travel = float(np.linalg.norm(expected - before))
        error = float(np.linalg.norm(after - expected))
        evidence = {'expected_travel_m': travel, 'landmark_error_m': error}
        if holding is False:
            return Result('failure', 'Measured gripper feedback reports no holding', evidence)
        if travel <= 2 * tolerance_m:
            return Result('unknown', 'Probe displacement is too small to separate following from a stationary object', evidence)
        if error > tolerance_m:
            return Result('failure', 'The object landmark did not follow the TCP within tolerance', evidence)
        return Result('success', 'The RGB landmark followed the TCP during the probe', evidence)

    def lift(self, height: float = .08, step: float = .02, *, effector: str | None = None,
             stop_on_stall: bool = False, observed_hold: bool = False) -> Result:
        """Lift a confirmed grip in short measured steps; never release or regrasp.

        With no holding sensor, observed_hold is a fresh visual confirmation
        supplied by the caller. The lift still cannot confirm retained holding.
        It never overrides a sensor reporting an empty hand.
        """
        if not all(isfinite(v) and v > 0 for v in (height, step)) or not isfinite(height / step):
            return Result('failure', 'Use positive finite lift height and step in metres')
        name = select_effector(self.max_opening_m, effector)
        try:
            start = self.actions.read_tcp(effector=name)
            load = self.actions.read_gripper(effector=name)
            measured = start
            for index in range(1, max(1, ceil(height / step)) + 1):
                holding = confirm_holding(self.actions, name, load)
                if not holding.success and not (observed_hold and holding.status == 'unknown'):
                    return holding
                result = reach_pose(self.actions, lib.offset_pose(start, dz=min(height, index * step)),
                                    name, stop_on_stall=stop_on_stall)
                if not result.success:
                    return Result(result.status,
                        f'Lift stopped: {result.message}; target_z={start.position[2] + height:.4f} m. '
                        'The grip was already closed; observe it and lift only the remaining height', result.value)
                if not isinstance(result.value, Pose):
                    return Result('unknown', 'Lift endpoint is unmeasured; observe before continuing')
                measured = result.value
            holding = confirm_holding(self.actions, name, load)
            if observed_hold and holding.status == 'unknown':
                return Result('unknown', 'Lift reached; inspect RGB to confirm the grip was retained', measured)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        return Result('success', 'Lift reached; holding still detected', measured) if holding.success else holding

    def _grasp(self, target: Object, effector: str, clearance: float,
               depth: float, edge: str | None,
               approach: tuple[float, float, float] | None,
               closing_axis: tuple[float, float, float] | None,
               resume: bool, stop_on_stall: bool, opening: float,
               position_tolerance_m: float | None,
               rotation_tolerance_rad: float | None) -> tuple[Result, Pose | None]:
        try:
            if not isfinite(opening) or not 0 < opening <= 1:
                raise ValueError('Grasp entry opening must be in (0, 1]')
            current = self.actions.read_tcp(effector=effector)
            width = self.actions.read_gripper_width(effector=effector, opening=opening)
            above, grasp = lib.grasp_poses(target.region, current, width,
                                          clearance, depth, edge, approach=approach, closing_axis=closing_axis)
        except OperationStopped as exc:
            return Result(exc.status, exc.message), None
        except ValueError as exc:
            return Result('failure', str(exc)), None
        return execute_grasp(self.actions, above, grasp, effector,
                             clearance=clearance if approach is None else None, resume=resume,
                             stop_on_stall=stop_on_stall, opening=opening,
                             position_tolerance_m=position_tolerance_m,
                             rotation_tolerance_rad=rotation_tolerance_rad,
                             contact=target.region)


def _choose_grasp_route(actions: MotionAnalysis, candidates: list[tuple[Pose, Pose]], effector: str,
                        opening: float, contact: Region | None, probe_lift_m: float,
                        step_budget: int | None) -> tuple[int | None, list[dict]]:
    reports = []
    admissible = []
    for index, (above, target) in enumerate(candidates):
        # Preview the probe with the open hand. The adapter checks the actual
        # closed-hand segment again, from the measured post-closure pose.
        route = [above, target]
        if probe_lift_m:
            route.append(lib.offset_pose(target, dz=probe_lift_m))
        preview = actions.analyze_motion(route, np.empty((0, 3)), effector=effector,
                                         contact=contact, opening=opening)
        status = preview['status']
        reason = preview.get('reason', '')
        stages = preview.get('stages', [])
        estimate = None
        if status == 'found':
            if len(stages) != len(route) or any(stage['status'] != 'clear' for stage in stages):
                status, reason = 'unknown', 'The proposed route lacks complete clearance evidence'
            else:
                period = preview.get('sample_period_s')
                if isinstance(period, (int, float)) and isfinite(period) and period > 0:
                    estimate = sum(stage['samples'] for stage in stages) + 2 * ceil(_GRIPPER_DURATION_S / period)
                if step_budget is not None and estimate is None:
                    status, reason = 'unknown', 'Native step estimate unavailable'
                elif step_budget is not None and estimate is not None and estimate > step_budget:
                    status, reason = 'over_budget', 'The nominal route and gripper commands exceed the remaining steps'
                else:
                    admissible.append((estimate if estimate is not None else float('inf'), index))
        reports.append({'index': index, 'status': status, 'reason': reason, 'estimated_steps': estimate})
    return (min(admissible)[1] if admissible else None), reports


def execute_grasp(actions, above: Pose, target: Pose, effector: str, *,
                  clearance: float | None = None, resume: bool = False,
                  stop_on_stall: bool = False,
                  opening: float = 1.,
                  position_tolerance_m: float | None = None,
                  rotation_tolerance_rad: float | None = None,
                  contact: Region | None = None, probe_lift_m: float = 0.) -> tuple[Result, Pose]:
    """Execute explicit poses with native arrival checks and an opt-in probe.

    Both analytic and learned proposals enter here. clearance enables the
    existing downward-approach recovery; arbitrary model poses are not tilted.
    Resuming requires a freshly checked scene and a measured open, empty hand
    on this approach. No hidden history, timed retry loop or automatic release.
    Contact precision is explicit; None retains the native Action's default.
    The caller's stop_on_stall permission applies to every requested motion.
    """
    for tolerance in (position_tolerance_m, rotation_tolerance_rad):
        if tolerance is not None and (not isfinite(tolerance) or tolerance <= 0):
            raise ValueError('Contact tolerances must be positive and finite')
    if not isfinite(opening) or not 0 < opening <= 1:
        raise ValueError('Grasp entry opening must be in (0, 1]')
    phase, completed = 'opening', 'none'
    try:
        grip = actions.read_gripper(effector=effector)
        if grip.holding is True and (grip.opening is None or grip.opening < .95):
            return Result('unknown',
                'Closed grip already has contact; observe the held object before grasping again. '
                'Use lift or transport for the existing grip; release explicitly if a new grasp is needed', grip), above
        configure_scene(actions, effector, carried=None, contact=contact)
        current = actions.read_tcp(effector=effector)
        if resume:
            if (grip.holding is not False or grip.opening is None or abs(grip.opening - opening) > .05
                    or not lib.on_grasp_approach(current, above, target)):
                return Result('unknown',
                    'Resume needs an empty hand at the selected opening on this approach. Reobserve; '
                    'use lift/transport for an existing grip or select a new approach', current), above
            completed = 'opening and partial approach'
        else:
            result = actions.set_gripper(opening, effector=effector)
            if not (result.success or result.command_accepted):
                return grasp_failure(result, phase, above, completed), above
            grip = actions.read_gripper(effector=effector)
            if ((grip.opening is None and not result.command_accepted)
                    or (grip.opening is not None and abs(grip.opening - opening) > .05)):
                return grasp_failure(Result('unknown',
                    f'Entry opening {opening:.3f} was not confirmed; measured={grip.opening}', grip),
                    phase, above, completed), above
            phase, completed = 'approach', 'opening'
            current = actions.read_tcp(effector=effector)
            if clearance is None:
                result = reach_pose(actions, above, effector, stop_on_stall=stop_on_stall)
            else:
                result, above, target = approach_grasp(actions, effector, current, above, target,
                                                       clearance, stop_on_stall=stop_on_stall, opening=opening)
            if not result.success:
                return grasp_failure(result, phase, above, completed), above
            completed = 'opening and approach'
        phase = 'descent'
        precision = {} if position_tolerance_m is None else {'position_tolerance_m': position_tolerance_m}
        if rotation_tolerance_rad is not None:
            precision['rotation_tolerance_rad'] = rotation_tolerance_rad
        result = actions.move_tcp(target, effector=effector, stop_on_stall=stop_on_stall, **precision)
        if not result.success:
            return grasp_failure(result, phase, target, completed), above
        phase, completed = 'closure', 'opening, approach and descent'
        result = actions.set_gripper(0., effector=effector)
        if not (result.success or result.command_accepted):
            return grasp_failure(result, phase, target, completed), above
        phase, completed = 'holding confirmation', 'opening, approach, descent and the closure command'
        result = confirm_holding(actions, effector)
        if probe_lift_m and result.status != 'failure':
            before_lift = actions.read_tcp(effector=effector)
            lifted = reach_pose(actions, lib.offset_pose(before_lift, dz=probe_lift_m), effector,
                                stop_on_stall=stop_on_stall)
            feedback = {'stage': 'probe_lift', 'before_lift': before_lift, 'after_lift': lifted.value}
            if not lifted.success:
                return Result(lifted.status, 'Probe lift stopped: ' + lifted.message, feedback), above
            configure_scene(actions, effector, carried=None, contact=None)
            measured = confirm_holding(actions, effector)
            message = ('Probe lift reached; compare the same landmark in fresh RGB'
                       if measured.status == 'unknown' else measured.message)
            return Result(measured.status, message, feedback), above
        if not result.success:
            return grasp_failure(result, phase, target, completed), above
        # The selected contact patch predates closure and may be a small part.
        # Do not silently turn it into a fresh, whole-body attachment estimate.
        configure_scene(actions, effector, carried=None, contact=None)
        return result, above
    except OperationStopped as exc:
        return grasp_failure(Result(exc.status, exc.message), phase, target, completed), above


def grasp_failure(result: Result, phase: str, target: Pose, completed: str) -> Result:
    detail = ''
    if isinstance(result.value, Pose):
        error = np.linalg.norm(np.asarray(target.position) - result.value.position)
        requested = tuple(round(value, 4) for value in target.position)
        detail = f'; requested xyz={requested}, position error={error:.4f} m'
    return Result(result.status,
        f'Grasp {phase} stopped: {result.message}{detail}. Completed: {completed}. '
        'Reobserve before resuming the unfinished phase or changing the approach; '
        'a new station or path permits reevaluation', result.value)


def confirm_holding(actions, effector: str, reference: GripperState | None = None) -> Result:
    measured = actions.read_gripper(effector=effector)
    if measured.holding is None:
        return Result('unknown', 'Holding is unmeasured; observe before continuing', measured)
    if not measured.holding:
        return Result('failure', 'Sensors did not confirm holding', measured)
    if reference is not None:
        change = load_change(reference, measured)
        if change is not None:
            return change
    return Result('success', 'Holding detected; target identity still requires observation', measured)


def approach_grasp(actions, effector: str, current: Pose,
                   above: Pose, grasp: Pose, clearance: float, *,
                   stop_on_stall: bool = False, opening: float = 1.) -> tuple[Result, Pose, Pose]:
    result = reach_pose(actions, above, effector, stop_on_stall=stop_on_stall)
    if result.success:
        return result, above, grasp
    if not rejected_without_motion(result, current):
        if _near_hover(result, above, clearance):
            gripper = actions.read_gripper(effector=effector)
            if gripper.holding is False and gripper.opening is not None and abs(gripper.opening - opening) <= .05:
                return Result('success', 'Measured hover retains approach height for descent', result.value), above, grasp
        return result, above, grasp
    # A near-object starting pose is not evidence of clearance for an escape.
    if current.position[2] < above.position[2]:
        return result, above, grasp
    gripper = actions.read_gripper(effector=effector)
    if gripper.holding is not False or gripper.opening is None or abs(gripper.opening - opening) > .05:
        return result, above, grasp
    escaped = reach_pose(actions, lib.offset_pose(result.value, dz=.05), effector,
                         stop_on_stall=stop_on_stall)
    if not escaped.success:
        return escaped, above, grasp
    if not isinstance(escaped.value, Pose):
        return Result('unknown', 'Escape pose is unmeasured; observe before continuing'), above, grasp
    gripper = actions.read_gripper(effector=effector)
    if gripper.holding is not False or gripper.opening is None or abs(gripper.opening - opening) > .05:
        return Result('unknown', 'Open empty gripper is unconfirmed after escape; observe'), above, grasp
    above, grasp = lib.tilted_grasp_poses(above, grasp, escaped.value)
    return reach_pose(actions, above, effector, stop_on_stall=stop_on_stall), above, grasp


def _near_hover(result: Result, target: Pose, clearance: float) -> bool:
    if result.status != 'failure' or not isinstance(result.value, Pose):
        return False
    distance = np.linalg.norm(np.asarray(result.value.position) - target.position)
    rotation = Rotation.from_quat(result.value.quaternion) * Rotation.from_quat(target.quaternion).inv()
    # Bound error by free height above the object, independently of insertion depth.
    return bool(distance <= min(.02, clearance / 4) and rotation.magnitude() <= .12)


def rejected_without_motion(result: Result, before: Pose) -> bool:
    if result.status != 'failure' or not isinstance(result.value, Pose):
        return False
    distance = np.linalg.norm(np.asarray(result.value.position) - before.position)
    rotation = Rotation.from_quat(result.value.quaternion) * Rotation.from_quat(before.quaternion).inv()
    # Treat only sub-millimetre / sub-degree drift as a rejected motion.
    return bool(distance <= .001 and rotation.magnitude() <= .01)
