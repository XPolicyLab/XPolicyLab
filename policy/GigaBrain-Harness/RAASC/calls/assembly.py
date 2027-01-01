"""The ``robot`` object of a cell, put together from the groups of calls.

Every native call runs through the call gate (RAASC.calls.call_gate) and its result comes back as a copy; the other calls
are made of them.  Lengths are in metres and angles in degrees; in the world frame +x points to the robot's right, +y away
from it and +z up, with the table surface at height 0.765, and a pixel is given column first, then row, from the upper left.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable

from .moving import Moving
from .picking import Picking
from .planar import Planar
from .seeing import Seeing
from .natives import NATIVE_CALLS
from .touching import Touching
from .watching import Watching
from ..core import spec

GROUPS = (Touching, Planar, Watching, Picking, Seeing, Moving)
_PLAIN = "_plain_"  #: the native call behind a call that also keeps something
_NOT_MEMBERS = ("__dict__", "__weakref__", "__doc__", "__module__", "__qualname__")


class RobotBase:
    """What the groups keep for one session, and ``_send[label](*args, **kwargs)``: the native call of that label run through the
    cell runner and the call gate (the entry points of calls.natives.bound)."""

    def __init__(self, send: dict[str, Callable[..., Any]]):
        self._send = send
        self._rays_compared = set()  #: cameras whose pixel rays were compared
        self._came_from = {}  #: per arm, where its last move started


def _named() -> dict:
    """Name -> function or property of every group, the functions named as calls of ``robot`` (help and error texts show it); a name
    may be defined by one group only."""
    members = {}
    for group in GROUPS:
        for name, member in vars(group).items():
            function = member.fget if isinstance(member, property) else member
            if name in _NOT_MEMBERS or not callable(function):
                continue
            if name in members:
                raise TypeError(f"{name} is defined twice, the second time by {group.__name__}")
            members[name] = member
            while function is not None:  # a call bound by natives.sends: its declaration raises the argument errors
                function.__name__ = name.replace(_PLAIN, "")
                function.__qualname__ = "Robot." + function.__name__
                function = getattr(function, "__wrapped__", None)
    return members


CALLS = frozenset(name for name in _named() if not name.startswith("_"))
COMPOSITES = CALLS - frozenset(NATIVE_CALLS)


class Robot(*GROUPS, RobotBase):
    """The robot of a cell: the native calls and the measuring and composite ones (see help(robot.<name>))."""

    def __repr__(self) -> str:
        return ("robot: move, set_gripper, go_home, hold_still | outline, locate, pixel_to_point, point_to_pixel | job, status, frame, view, "
                "camera_info, known_objects | helpers: see help(robot.<name>)")


PACE_CLOSED = "pace= is not enabled in this version: moves run at the usual pace"


def pace_asked(args: tuple, kwargs: dict) -> bool:
    """Whether a call asks for a pace: ``pace=``, or a pose dictionary (check_chain's poses and variants) that carries one."""
    if kwargs.get("pace") is not None:
        return True
    given = [*args, *kwargs.values()]
    for value in given:
        for item in (value if isinstance(value, (list, tuple)) else [value]):
            if isinstance(item, dict) and item.get("pace") is not None:
                return True
    return False


def _pace_gate(function):
    """spec.PACE_OPEN off: the call refuses a pace before it sends anything, and help() does not show ``pace``.  A call
    without a ``pace`` parameter (nor ``**kw``) is left to Python for ``pace=``, which it does not take at all."""
    takes = any(p.name == "pace" or p.kind is p.VAR_KEYWORD for p in inspect.signature(function).parameters.values())

    @functools.wraps(function)
    def gated(self, *args, **kwargs):
        asked = kwargs if takes else {k: v for k, v in kwargs.items() if k != "pace"}
        if not spec.PACE_OPEN and pace_asked(args, asked):
            raise ValueError(f"{function.__name__}: {PACE_CLOSED}")
        return function(self, *args, **kwargs)
    signature = inspect.signature(function)
    if not spec.PACE_OPEN:
        signature = signature.replace(parameters=[p for p in signature.parameters.values() if p.name != "pace"])
    gated.__signature__ = signature
    return gated


for _name in CALLS:  # every call open to the model, at one place
    _member = getattr(Robot, _name)
    if inspect.isfunction(_member):
        setattr(Robot, _name, _pace_gate(_member))
