"""Shared measured placement, including observed held-object offsets."""
from typing import Any

from disproof_rua.types import OperationStopped, Pose, Region, Result, Object
from ..actions import CartesianMotion, ExecutionScene, GripperControl
from ..base import select_effector
from .. import library as lib
from .motion import reach_pose, load_change, precision_options
from .scene import configure_scene


class Placing:
    actions: Any
    max_opening_m: dict[str, float]
    required_actions = (CartesianMotion, GripperControl)

    def place(self, target: Object, clearance: float = .06,
              offset: tuple[float, float] = (0., 0.), *, carried: Object | None = None,
              effector: str | None = None, stop_on_stall: bool = False,
              observed_hold: bool = False,
              position_tolerance_m: float | None = None,
              rotation_tolerance_rad: float | None = None) -> Result:
        """Release above a destination, then retract; observe to confirm placement.

        offset is live TCP minus observed held-object centre in world XY metres.
        Instead, carried can supply a freshly observed held body: fit its visible
        footprint on the target support and compensate the TCP/body offset and
        bottom height. Do not combine carried with a manual offset. A vessel rim
        is not its interior floor; measure the intended support explicitly.
        Preserve the grasp orientation and confirm clearance before execution.
        observed_hold supplies fresh visual confirmation if holding is unmeasured.
        Optional tolerances apply to the release pose. Transit and retreat keep
        device defaults; use explicit move_to() for phase-specific control.
        """
        precision_options(position_tolerance_m, rotation_tolerance_rad)
        name = select_effector(self.max_opening_m, effector)
        try:
            current = self.actions.read_tcp(effector=name)
            if carried is None:
                poses = lib.placement_poses(target.region, current, clearance, offset)
            else:
                if offset != (0., 0.):
                    raise ValueError('Use the observed carried body without a manual TCP offset')
                poses = lib.object_placement_poses(target.region, carried.region, current, clearance)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        except ValueError as exc:
            return Result('failure', str(exc))
        return self._release(poses, name, require_holding=carried is not None,
                             observed_hold=observed_hold,
                             stop_on_stall=stop_on_stall,
                             position_tolerance_m=position_tolerance_m,
                             rotation_tolerance_rad=rotation_tolerance_rad,
                             carried=carried.region if carried is not None else None, contact=target.region)

    def place_beside(self, reference: Object, surface: Object, carried: Object, *,
                     direction: tuple[float, float], gap: float = .03,
                     clearance: float = .03, effector: str | None = None,
                     stop_on_stall: bool = False,
                     observed_hold: bool = False,
                     position_tolerance_m: float | None = None,
                     rotation_tolerance_rad: float | None = None) -> Result:
        """Fit a held body beyond a reference on an explicitly observed support.

        direction is world XY. Remeasure the carried body after grasping, keeping
        the current grasp orientation. Inspect the route and the final relation;
        visible boxes do not establish hidden clearance or task completion.
        Optional tolerances apply only to the release pose, as in place().
        """
        precision_options(position_tolerance_m, rotation_tolerance_rad)
        name = select_effector(self.max_opening_m, effector)
        try:
            poses = lib.object_placement_poses(surface.region, carried.region,
                self.actions.read_tcp(effector=name), clearance,
                reference=reference.region, direction=direction, gap=gap)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        except ValueError as exc:
            return Result('failure', str(exc))
        return self._release(poses, name, require_holding=True, stop_on_stall=stop_on_stall,
                             observed_hold=observed_hold,
                             position_tolerance_m=position_tolerance_m,
                             rotation_tolerance_rad=rotation_tolerance_rad,
                             carried=carried.region, contact=surface.region)

    def _release(self, poses: tuple[Pose, Pose, Pose, Pose], effector: str, *,
                 require_holding: bool, stop_on_stall: bool,
                 observed_hold: bool = False,
                 position_tolerance_m: float | None = None,
                 rotation_tolerance_rad: float | None = None,
                 carried: Region | None = None, contact: Region | None = None) -> Result:
        load = self.actions.read_gripper(effector=effector)
        try:
            execution_scene = self.actions
            if isinstance(execution_scene, ExecutionScene):
                if carried is None:
                    carried = execution_scene.read_motion_scene(effector=effector).get('carried')
                # A destination support is not a description of an unknown load.
                configure_scene(execution_scene, effector, carried=carried,
                                contact=contact if carried is not None or load.holding is False else None)
        except OperationStopped as exc:
            return Result(exc.status, exc.message)
        for phase, pose in zip(('raise', 'transfer', 'lower'), poses[:3]):
            if require_holding:
                measured = self.actions.read_gripper(effector=effector)
                if measured.holding is not True and not (observed_hold and measured.holding is None):
                    status = 'unknown' if measured.holding is None else 'failure'
                    return Result(status,
                        f'Placement stopped during {phase}, before release; confirm the held object', measured)
            if load.holding is True:
                change = load_change(load, self.actions.read_gripper(effector=effector))
                if change is not None:
                    return Result(change.status,
                        f'Placement stopped during {phase}, before release: {change.message}', change.value)
            result = reach_pose(self.actions, pose, effector, stop_on_stall=stop_on_stall,
                                position_tolerance_m=position_tolerance_m if phase == 'lower' else None,
                                rotation_tolerance_rad=rotation_tolerance_rad if phase == 'lower' else None)
            if not result.success:
                return Result(result.status,
                    f'Placement stopped during {phase}, before release: {result.message}', result.value)
        result = self.actions.set_gripper(1., effector=effector)
        if not result.success:
            if result.command_accepted:
                return Result('unknown', 'Open command acknowledged; verify release before retreating.',
                              result.value, command_accepted=True)
            return Result(result.status,
                f'Release is unconfirmed; observe the object and gripper: {result.message}', result.value)
        configure_scene(self.actions, effector, carried=None, contact=contact)
        result = reach_pose(self.actions, poses[3], effector, stop_on_stall=stop_on_stall)
        if not result.success:
            return Result(result.status,
                f'Gripper opened; retreat stopped: {result.message}. '
                'Observe placement before repeating any grasp or release', result.value)
        return Result('unknown', 'Release completed; observe to confirm placement')
