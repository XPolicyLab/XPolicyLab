"""Errors that a robot call raises in a cell."""

from __future__ import annotations


class RobotFault(Exception):
    """Raised when the robot cannot do what a call asked; its message gives the reason."""


class MoveRefused(RobotFault):
    """Raised before anything moves when a motion is impossible as asked - the pose is out of reach,
    under the table top, or has no free path; the message explains why and lists reachable poses close by."""


class MoveBlocked(RobotFault):
    """A move that ran but ended BLOCKED with a joint at its torque limit once settled: the message is the Move; the rest
    of the cell does not run, so you can look first.  move(..., contact=True), for a press, push or
    insertion, never raises it."""
