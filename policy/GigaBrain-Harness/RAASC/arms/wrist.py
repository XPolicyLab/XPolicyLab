"""Three angles in degrees, pitch, yaw and roll, that describe which way the gripper points and how it is turned.

pitch: how far the pointing direction is below level (90 = straight down).  yaw: its heading on the table, 0 away from the
robot, +90 to the robot's left; straight down, yaw turns the fingers about the vertical instead and roll is reported as 0.
roll: turn of the fingers about the pointing direction.  In matrix form: roll about x first, then pitch about y, then 90 + yaw about z.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import spec
from ..core.frames import axis_rotation, principal_degrees

#: horizontal share of the pointing direction below which the hand counts as vertical and yaw is undefined: within what a
#: settled arm stands off by (core/spec.py STANDS_RAD) of straight down or up, where its pose cannot tell yaw from roll.
#: Everywhere else the angles print as they are.
_UPRIGHT = math.sin(spec.STANDS_RAD)


def wrist_rotation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    turns = ((2, 90.0 + yaw), (1, pitch), (0, roll))
    heading, dip, twist = (axis_rotation(axis, math.radians(deg)) for axis, deg in turns)
    return heading @ dip @ twist


def rounded(*angles: float) -> tuple[float, ...]:
    return tuple(round(a, 2) for a in angles)


def _degrees_of(turn, *args) -> float:
    """``turn(*args)`` (an inverse trigonometric function) in degrees."""
    return math.degrees(turn(*args))


def _elevation(ahead) -> float:
    """Degrees the pointing direction ``ahead`` lies below level."""
    sine = min(1.0, -float(ahead[2]))
    return _degrees_of(math.asin, max(-1.0, sine))


def _roll(rot: np.ndarray, pitch: float, yaw: float) -> float:
    """Degrees the fingers of ``rot`` are turned about the pointing direction, once the heading and the pitch are undone."""
    untwisted = axis_rotation(2, math.radians(90.0 + yaw)) @ axis_rotation(1, math.radians(pitch))
    twist = untwisted.T @ rot
    return _degrees_of(math.atan2, twist[2, 1], twist[1, 1])


def wrist_angles(rot: np.ndarray) -> tuple[float, float, float]:
    """The angles a wrist rotation matrix prints as: pitch, yaw and roll, in degrees."""
    ahead = rot[:, 0]
    pitch = _elevation(ahead)
    if math.hypot(ahead[0], ahead[1]) < _UPRIGHT:
        # pointing straight up or down: the heading is read off the closing line (column 1), roll stays 0
        return rounded(pitch, principal_degrees(_degrees_of(math.atan2, -rot[1, 1], -rot[0, 1])), 0.0)
    yaw = math.degrees(math.atan2(ahead[1], ahead[0])) - 90.0
    return rounded(pitch, principal_degrees(yaw), principal_degrees(_roll(rot, pitch, yaw)))


def closing_heading(rot: np.ndarray) -> float:
    """Compass angle of the fingers' closing line projected onto the table, in degrees modulo 180."""
    across, along = rot[1, 1], rot[0, 1]
    return _degrees_of(math.atan2, across, along) % 180.0


def fingers_swapped(rot: np.ndarray) -> np.ndarray:
    """Rotation that keeps the pointing axis and turns the fingers 180 degrees about it."""
    return rot @ _HALF_TURN_X


_HALF_TURN_X = axis_rotation(0, math.pi)
