"""Shared Cartesian and gripper entrypoints over declared device Actions."""
from typing import Any, Literal
from math import ceil, isfinite

import numpy as np
from scipy.spatial.transform import Rotation

from disproof_rua.types import GripperState, Pose, Result
from ..actions import BaseMotion, CartesianMotion, GripperControl
from ..base import select_effector
from ..library import rebase_pose
from .. import library as lib


class Motion:
    actions: CartesianMotion
    home: dict[str, Pose]
    base_pose: Pose | None
    required_actions = (CartesianMotion,)

    def move_to(self, target: Pose, *, effector: str | None = None,
                stop_on_stall: bool = False,
                position_tolerance_m: float | None = None,
                rotation_tolerance_rad: float | None = None) -> Result:
        """Reach a world-frame TCP pose using measured device completion.

        stop_on_stall permits yielding before arrival on a sustained TCP plateau.
        Inspect pose, grip and object progress before continuing or changing goals.
        Explicit tolerances are passed to the measured device arrival check.
        None preserves that device's defaults; a target inside its tolerance can
        already be reached without moving. TCP arrival is not object placement.
        """
        return reach_pose(self.actions, target, select_effector(self.home, effector),
                          preserve_arrival=True, stop_on_stall=stop_on_stall,
                          position_tolerance_m=position_tolerance_m,
                          rotation_tolerance_rad=rotation_tolerance_rad)

    def return_home(self, *, effector: str | None = None,
                    stop_on_stall: bool = False,
                    position_tolerance_m: float | None = None,
                    rotation_tolerance_rad: float | None = None) -> Result:
        """Restore the initial TCP posture carried with the measured body reference.

        Home stays in its initial world frame. For mobile/lifting supports,
        transform it through the current reference; inspect tool/load clearance.
        Optional tolerances control measured arrival, as in move_to().
        """
        name = select_effector(self.home, effector)
        target = self.home[name]
        if isinstance(self.actions, BaseMotion):
            if self.base_pose is None:
                return Result('unknown', 'Initial base reference is unavailable for mobile return_home')
            target = rebase_pose(target, self.base_pose, self.actions.read_base())
        return reach_pose(self.actions, target, name, preserve_arrival=True,
                          stop_on_stall=stop_on_stall,
                          position_tolerance_m=position_tolerance_m,
                          rotation_tolerance_rad=rotation_tolerance_rad)


class GripperMotion:
    """Contact operations for effectors with actual actuated grippers."""
    actions: Any
    max_opening_m: dict[str, float]
    required_actions = (CartesianMotion, GripperControl)

    def set_gripper(self, opening: float, *, effector: str | None = None) -> Result:
        """Set normalized jaw opening; holding does not identify an object."""
        return self.actions.set_gripper(opening, effector=select_effector(self.max_opening_m, effector))

    def pull(self, direction: tuple[float, float, float], distance: float = .15,
             step: float = .025, *, axis: tuple[float, float, float] | None = None,
             rotate_tool: bool = True, effector: str | None = None) -> Result:
        """Move a confirmed grip incrementally along a sliding or hinged path.

        direction is the initial world tangent. For a hinge, supply its world
        axis; the observed TCP path estimates curvature without a guessed pivot.
        Keep rotate_tool=False when the grip permits a fixed wrist. This is not
        force control: visually confirm the grip, mechanism and clearance first.
        Partial steps need measured forward motion and holding; stalls return
        without releasing. Observe the mechanism after every short pull.
        Feedback reports TCP travel and grip measurements, not mechanism success.
        """
        if not all(isfinite(x) and x > 0 for x in (distance, step)) or not isfinite(distance / step):
            return Result('failure', 'Use positive finite pull distance and step in metres')
        count = ceil(distance / (step / 2)) + 2
        if count > 128:
            return Result('failure', 'Use a shorter pull or a larger contact step')
        tangent = np.asarray(direction, dtype=float)
        normal = None if axis is None else np.asarray(axis, dtype=float)
        if tangent.shape != (3,) or not np.isfinite(tangent).all():
            return Result('failure', 'Direction must be a finite world vector')
        if normal is not None:
            if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-8:
                return Result('failure', 'Hinge axis must be a finite nonzero world vector')
            normal = normal / np.linalg.norm(normal)
            tangent = tangent - normal * np.dot(tangent, normal)
        if np.linalg.norm(tangent) < 1e-8:
            return Result('failure', 'Pull direction must be nonzero and perpendicular to a hinge axis')
        tangent = tangent / np.linalg.norm(tangent)
        name = select_effector(self.max_opening_m, effector)
        measured = self.actions.read_tcp(effector=name)
        points, traveled = [measured.position], 0.
        for _ in range(count):
            grip = self.actions.read_gripper(effector=name)
            if grip.holding is not True:
                return contact_feedback('unknown' if grip.holding is None else 'failure',
                    'Confirm the selected grip before pulling', measured, grip,
                    progress=traveled, requested=distance, unit='m')
            if distance - traveled <= min(.01, step / 4):
                return contact_feedback('unknown', 'Measured pull distance reached', measured, grip,
                    progress=traveled, requested=distance, unit='m')
            next_tangent = tangent if normal is None else lib.contact_tangent(points, tangent, normal)
            orientation = Rotation.from_quat(measured.quaternion)
            if normal is not None and rotate_tool:
                turn = np.arctan2(np.dot(normal, np.cross(tangent, next_tangent)), np.dot(tangent, next_tangent))
                orientation = Rotation.from_rotvec(normal * turn) * orientation
            length = min(step, distance - traveled)
            target = Pose(tuple(np.asarray(measured.position) + next_tangent * length), tuple(orientation.as_quat()))
            result = self.actions.move_tcp(target, effector=name, timeout_s=.5,
                                          position_tolerance_m=min(.01, step / 4))
            if result.status not in ('success', 'failure') or not isinstance(result.value, Pose):
                return result
            delta = np.asarray(result.value.position) - measured.position
            angle = (orientation * Rotation.from_quat(result.value.quaternion).inv()).magnitude()
            if (np.dot(delta, next_tangent) < min(.002, length / 4)
                    or np.linalg.norm(delta) > 2 * step or angle > .12):
                reasons = []
                if np.dot(delta, next_tangent) < min(.002, length / 4):
                    reasons.append('insufficient forward TCP progress')
                if np.linalg.norm(delta) > 2 * step:
                    reasons.append('TCP step exceeded bound')
                if angle > .12:
                    reasons.append('wrist orientation error')
                return contact_feedback('failure', ', '.join(reasons), result.value,
                    self.actions.read_gripper(effector=name),
                    progress=traveled + float(np.dot(delta, next_tangent)), requested=distance, unit='m',
                    detail=f'last forward={np.dot(delta, next_tangent):.4f} m, wrist error={angle:.3f} rad')
            traveled += float(np.linalg.norm(delta))
            measured, tangent = result.value, next_tangent
            points.append(measured.position)
        return contact_feedback('failure', 'Pull step budget reached', measured,
            self.actions.read_gripper(effector=name), progress=traveled, requested=distance, unit='m')


    def turn_about(self, pivot: tuple[float, float, float],
                   axis: tuple[float, float, float], angle: float, step: float = .12, *,
                   rotate_tool: bool = True, effector: str | None = None) -> Result:
        """Turn a confirmed grip about an observed fixed hinge or knob axis.

        pivot is a measured world point on that axis; angle is signed radians.
        Observe the joint and grip first. Short feedback steps coordinate the
        TCP orbit and wrist rotation; stalls, grip loss and axis drift stop the
        operation without releasing. This is not force control or proof of joint
        actuation: inspect the mechanism afterward. No guessed hidden pivot.
        Reported angles describe TCP motion about the supplied axis, not a
        measured door/knob joint angle. No collision cause is inferred from a stall.
        """
        center, normal = np.asarray(pivot, dtype=float), np.asarray(axis, dtype=float)
        if (center.shape != (3,) or normal.shape != (3,)
                or not np.isfinite(center).all() or not np.isfinite(normal).all()
                or np.linalg.norm(normal) < 1e-8):
            return Result('failure', 'Use a measured finite pivot and nonzero world hinge axis')
        if not isfinite(angle) or angle == 0 or not isfinite(step) or not 0 < step <= .25:
            return Result('failure', 'Use a finite nonzero turn angle and a step in (0, .25] radians')
        normal = normal / np.linalg.norm(normal) * np.sign(angle)
        name = select_effector(self.max_opening_m, effector)
        measured = self.actions.read_tcp(effector=name)
        reference = self.actions.read_gripper(effector=name)
        if reference.holding is not True or (reference.opening is not None and reference.opening >= .95):
            return Result('unknown' if reference.holding is None else 'failure',
                          'Confirm a closed grip on the selected handle before turning', reference)
        initial = np.asarray(measured.position) - center
        height = float(np.dot(initial, normal))
        radius = float(np.linalg.norm(initial - height * normal))
        if radius < .02 and not rotate_tool:
            return Result('failure', 'A grip on the rotation axis requires wrist rotation', measured)
        increment_limit = min(step, .025 / max(radius, .001))
        count = abs(angle) / increment_limit
        if not isfinite(count) or count > 63:
            return Result('failure', 'Use a shorter angular motion within the bounded contact budget')
        traveled = 0.
        for _ in range(2 * ceil(count) + 2):
            grip = self.actions.read_gripper(effector=name)
            change = load_change(reference, grip)
            if change is not None:
                return contact_feedback(change.status, change.message, measured, grip,
                    progress=traveled, requested=abs(angle), unit='rad')
            if abs(angle) - traveled <= min(.03, increment_limit / 4):
                return contact_feedback('unknown', 'Measured turn reached', measured, grip,
                    progress=traveled, requested=abs(angle), unit='rad')
            increment = min(increment_limit, abs(angle) - traveled)
            rotation = Rotation.from_rotvec(normal * increment)
            before = np.asarray(measured.position) - center
            orientation = Rotation.from_quat(measured.quaternion)
            wanted = rotation * orientation if rotate_tool else orientation
            target = Pose(tuple(center + rotation.apply(before)), tuple(wanted.as_quat()))
            result = self.actions.move_tcp(target, effector=name, timeout_s=.5,
                position_tolerance_m=min(.005, max(.001, radius * increment / 4)),
                rotation_tolerance_rad=min(.02, increment / 4))
            if result.status not in ('success', 'failure') or not isinstance(result.value, Pose):
                return result
            after = np.asarray(result.value.position) - center
            before_plane = before - normal * np.dot(before, normal)
            after_plane = after - normal * np.dot(after, normal)
            if radius >= .02:
                progress = float(np.arctan2(np.dot(normal, np.cross(before_plane, after_plane)),
                                            np.dot(before_plane, after_plane)))
            else:
                motion = Rotation.from_quat(result.value.quaternion) * orientation.inv()
                progress = float(np.dot(motion.as_rotvec(), normal))
            drift = abs(np.dot(after, normal) - height)
            radial_error = abs(np.linalg.norm(after_plane) - radius)
            wrist_error = (wanted * Rotation.from_quat(result.value.quaternion).inv()).magnitude()
            if (progress < min(.01, increment / 4) or progress > 2 * increment + .02
                    or drift > .01 or radial_error > max(.01, .1 * radius) or wrist_error > .12):
                reasons = []
                if progress < min(.01, increment / 4):
                    reasons.append('insufficient angular TCP progress')
                if progress > 2 * increment + .02:
                    reasons.append('angular TCP step exceeded bound')
                if drift > .01:
                    reasons.append('TCP drift along hinge axis')
                if radial_error > max(.01, .1 * radius):
                    reasons.append('TCP radius changed')
                if wrist_error > .12:
                    reasons.append('wrist orientation error')
                return contact_feedback('failure', ', '.join(reasons), result.value,
                    self.actions.read_gripper(effector=name),
                    progress=traveled + progress, requested=abs(angle), unit='rad',
                    detail=f'axis drift={drift:.4f} m, radial error={radial_error:.4f} m, '
                           f'wrist error={wrist_error:.3f} rad')
            traveled += progress
            measured = result.value
        return contact_feedback('failure', 'Turn step budget reached', measured,
            self.actions.read_gripper(effector=name), progress=traveled, requested=abs(angle), unit='rad')

def precision_options(position_tolerance_m: float | None,
                      rotation_tolerance_rad: float | None) -> dict[str, float]:
    """Validate explicit arrival precision without replacing device defaults."""
    options = {}
    for name, value in (("position_tolerance_m", position_tolerance_m),
                        ("rotation_tolerance_rad", rotation_tolerance_rad)):
        if value is not None:
            if not isfinite(value) or value <= 0:
                raise ValueError('Motion tolerances must be positive and finite')
            options[name] = value
    return options


def reach_pose(actions: CartesianMotion, target: Pose, effector: str, *, preserve_arrival: bool = False,
               stop_on_stall: bool = False,
               position_tolerance_m: float | None = None,
               rotation_tolerance_rad: float | None = None) -> Result:
    """Execute one native motion and preserve its measured completion result.

    Device Actions own execution limits and arrival checks. Shared Skills do
    not divide a TCP goal into timed retries or infer completion from progress.
    Plain Cartesian moves preserve confirmed native arrival. Manipulation phases
    still check load retention after the native motion returns.
    The caller chooses whether a TCP plateau should yield before arrival;
    neither the motion phase nor the detector establishes task progress.
    Only explicit tolerances override the Action's native defaults.
    """
    precision = precision_options(position_tolerance_m, rotation_tolerance_rad)
    gripper = actions if isinstance(actions, GripperControl) else None
    load = gripper.read_gripper(effector=effector) if gripper is not None else None
    result = actions.move_tcp(target, effector=effector, stop_on_stall=stop_on_stall, **precision)
    if preserve_arrival and result.success:
        return result
    if gripper is not None and load is not None and load.holding is True:
        change = load_change(load, gripper.read_gripper(effector=effector))
        if change is not None:
            return Result(change.status, change.message, result.value)
    return result


def contact_feedback(status: Literal['success', 'failure', 'unknown'], reason: str,
                     measured: Pose, grip: GripperState, *,
                     progress: float, requested: float, unit: str, detail: str = '') -> Result:
    """Describe observed TCP/grip feedback without asserting mechanism motion."""
    message = (f'{reason}; measured TCP travel={progress:.4f}/{requested:.4f} {unit}; '
               f'holding={grip.holding}, opening={grip.opening}, width_m={grip.width_m}')
    if detail:
        message += '; ' + detail
    return Result(status, message + '. Observe the mechanism outcome before choosing the next motion', measured)


def load_change(reference: GripperState, measured: GripperState) -> Result | None:
    """Warn when a confirmed grip loses contact or materially changes jaw width.

    Width change is not proof of a dropped object: stop for visual confirmation
    instead of continuing transport with an unverified load. Missing optional
    width measurements do not introduce a new hardware requirement.
    """
    if reference.opening is not None and reference.opening >= .95:
        return None
    if measured.holding is None:
        return Result('unknown', 'Retained grip is unmeasured; observe before continuing', measured)
    if measured.holding is not True:
        return Result('failure', 'Holding contact was lost; observe before continuing transport', measured)
    if reference.width_m is not None and measured.width_m is not None:
        limit = max(.01, .3 * reference.width_m)
        if abs(measured.width_m - reference.width_m) > limit:
            return Result('failure', 'Jaw width changed during transport; observe and confirm the load before continuing', measured)
    return None
