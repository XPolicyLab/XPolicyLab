"""How a native call reads what a cell passed it: a point in the world, or an angle in degrees."""

from __future__ import annotations

import math
import numbers
from operator import attrgetter

import numpy as np

from .sight_reports import Located, ObjectNotFound, PointFix
from .state_reports import ArmReport
from ..core.faults import BadRequest


def is_number(value) -> bool:
    """A real number, a numpy number, or a 0-d numeric array (as a whole-array mean of an image gives); not True or False."""
    if isinstance(value, np.ndarray):
        return value.ndim == 0 and value.dtype.kind in "iuf"
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def one_point(value) -> bool:
    """Whether a value is one world point (three numbers, a Located, an ArmReport, a PointFix) rather than a list of them."""
    if isinstance(value, (Located, ArmReport, PointFix)):
        return True
    if isinstance(value, np.ndarray):
        return value.ndim != 2
    if isinstance(value, (list, tuple)):
        return not value or not all(isinstance(item, (Located, ArmReport, PointFix, list, tuple)) or
                                    (isinstance(item, np.ndarray) and item.ndim > 0) for item in value)
    return True


#: objects that stand for a point, and how to read it from them (a PointFix is read by _coordinates itself)
_POINT_OF = ((Located, attrgetter("center")), (ArmReport, attrgetter("at")))
_WHOLE_STEPS = "hold_still(steps) takes a whole number of steps, from 1 to what is left of the episode"


def _coordinates(value):
    for kind, read in _POINT_OF:
        if isinstance(value, kind):
            return read(value)
    if isinstance(value, PointFix):
        if value.xyz is None:
            raise ObjectNotFound(f"this PointFix: nothing in the world could be placed there ({value.warning})")
        return value.xyz
    return value


def _flat(value) -> np.ndarray:
    try:
        return np.asarray(value, float).reshape(-1)
    except (TypeError, ValueError):
        return np.empty(0)


def world_point(value) -> np.ndarray:
    """Coordinates (x, y, z) for a value: arrays and tuples as given, a Located by its centre, an ArmReport by its grasp point, a PointFix by its xyz."""
    point = _flat(_coordinates(value))
    if point.size == 3 and np.isfinite(point).all():
        return point
    raise BadRequest("give a point in the world as x, y and z in metres (three numbers)")


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def degrees_given(value, name: str) -> float | None:
    """``value`` as a finite float, None left as None; anything else is a BadRequest naming the parameter."""
    if value is None:
        return None
    number = _finite(value)
    if number is not None:
        return number
    raise BadRequest(f"{name} must be given in degrees, as a single number")


def step_count(steps) -> int:
    """Whole-number step count for hold_still, or BadRequest."""
    try:
        count = int(steps)
    except (TypeError, ValueError):
        raise BadRequest(_WHOLE_STEPS) from None
    else:
        return count
