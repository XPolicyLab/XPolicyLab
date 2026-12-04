"""Public device identity, measured state and parameters; no native robot types."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Mapping

from disproof_rua.types import ElevationState, OperationStopped, Pose, GripperState
from disproof_rua.utils import public_value
from .actions import BaseMotion, CartesianMotion, ElevationControl, JointFeedback


@dataclass(frozen=True)
class ArmState:
    pose: Pose
    gripper: GripperState | None = None
    joint_positions: tuple[float, ...] | None = field(default=None, repr=False)

    def __post_init__(self):
        if not isinstance(self.pose, Pose) or (self.gripper is not None and not isinstance(self.gripper, GripperState)):
            raise TypeError('ArmState requires a measured Pose and an optional GripperState')
        if self.joint_positions is not None and (not self.joint_positions
                or not all(isfinite(value) for value in self.joint_positions)):
            raise ValueError('Measured joints must be a nonempty finite vector')

    def to_dict(self) -> dict:
        state = {'pose': public_value(self.pose), 'gripper': public_value(self.gripper)}
        if self.joint_positions is not None:
            state['joint_positions'] = public_value(self.joint_positions)
        return state


@dataclass(frozen=True)
class RobotState:
    pose: Pose
    effectors: Mapping[str, ArmState]
    elevation: ElevationState | None = None

    def __post_init__(self):
        if not isinstance(self.pose, Pose) or not self.effectors or any(
                not isinstance(name, str) or not name or not isinstance(state, ArmState)
                for name, state in self.effectors.items()):
            raise TypeError('RobotState requires Pose and named measured effectors')
        object.__setattr__(self, 'effectors', MappingProxyType(dict(self.effectors)))
        if self.elevation is not None and not isinstance(self.elevation, ElevationState):
            raise TypeError('Elevation must be a measured ElevationState or None')


def select_effector(effectors: Mapping[str, Any], requested: str | None) -> str:
    """Omit the name only when exactly one effector is available."""
    if requested is None and len(effectors) == 1:
        return next(iter(effectors))
    if requested not in effectors:
        raise ValueError('Select an effector: ' + ', '.join(effectors))
    assert requested is not None
    return requested


def _measure_state(actions: Any, effectors: Mapping[str, float | None], base_pose: Pose | None) -> RobotState:
    measured = {}
    read_joints = actions.read_joints if issubclass(type(actions), JointFeedback) else None
    for name, width in effectors.items():
        pose = actions.read_tcp(effector=name)
        gripper = actions.read_gripper(effector=name) if width is not None else None
        if width is not None and not isinstance(gripper, GripperState):
            raise TypeError('Actuated gripper requires measured GripperState')
        joints = read_joints(effector=name) if read_joints is not None else None
        measured[name] = ArmState(pose, gripper, joints)
    pose = actions.read_base() if isinstance(actions, BaseMotion) else base_pose
    elevation = actions.read_elevation() if isinstance(actions, ElevationControl) else None
    return RobotState(pose if pose is not None else next(iter(measured.values())).pose, measured, elevation)


@dataclass(eq=False, kw_only=True)
class Robot:
    """Shared device state and parameters used by the assembled robot skills."""
    id: str = ''
    status: Literal['observed', 'missing'] = 'observed'
    actions: Any = field(repr=False)
    state: RobotState
    home: dict[str, Pose]
    max_opening_m: dict[str, float]
    # Fixed-base pose, or the initial mobile/support reference for home poses.
    base_pose: Pose | None = None
    required_actions: ClassVar[tuple[type, ...]] = (CartesianMotion,)

    def __post_init__(self):
        if not isinstance(self.state, RobotState):
            raise TypeError('Robot requires measured RobotState')
        if set(self.home) != set(self.state.effectors) or not set(self.max_opening_m) <= set(self.home):
            raise ValueError('Effector measurements and home poses must match; jaw ranges name actual grippers')
        if any((arm.gripper is not None) != (name in self.max_opening_m)
               for name, arm in self.state.effectors.items()):
            raise ValueError('Gripper measurements and declared jaw ranges must agree')
        if any(not isinstance(pose, Pose) for pose in self.home.values()):
            raise TypeError('Home values must be measured Poses')
        if any(not isfinite(width) or width <= 0 for width in self.max_opening_m.values()):
            raise ValueError('Effector jaw ranges must be positive finite metres')
        self.home, self.max_opening_m = dict(self.home), dict(self.max_opening_m)

    @classmethod
    def initialize(cls, actions, *, effectors: Mapping[str, float | None], id='robot',
                   base_pose: Pose | None = None):
        """Measure declared effectors; native construction belongs to the adapter."""
        widths = dict(effectors)
        if not widths or any(not isinstance(name, str) or not name or isinstance(width, bool)
                             or (width is not None and (not isfinite(width) or width <= 0))
                             for name, width in widths.items()):
            raise ValueError('Declare named effectors with positive jaw ranges, or None for fixed tools')
        state = _measure_state(actions, widths, base_pose)
        return cls(id=id, actions=actions, state=state, home={name: arm.pose for name, arm in state.effectors.items()},
                   max_opening_m={name: width for name, width in widths.items() if width is not None},
                   base_pose=state.pose if isinstance(actions, BaseMotion) else base_pose)

    @property
    def kind(self) -> str:
        return 'robot'

    @property
    def located(self) -> bool:
        return self.status == 'observed'

    @property
    def pose(self) -> Pose:
        if not self.located:
            raise OperationStopped('unknown', 'Robot measurements are unavailable')
        return self.state.pose

    def _read_state(self) -> RobotState:
        return _measure_state(self.actions, {name: self.max_opening_m.get(name) for name in self.home}, self.base_pose)

    def to_dict(self) -> dict:
        return {'id': self.id, 'kind': self.kind, 'type': type(self).__name__,
                'status': self.status, 'state': public_value(self.state),
                'home': public_value(self.home), 'max_opening_m': dict(self.max_opening_m),
                'base_pose': public_value(self.base_pose)}
