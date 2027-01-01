"""The perception's object memory as the native calls use it.

known_objects reads it; the motion calls turn its measured objects into boxes the arms steer around; and after a call that
can move a hand, the memory learns which hand caught an object or put one down."""

from __future__ import annotations

from typing import Any, NamedTuple

from ..arms.obstacles import MeasuredBox
from .hand_math import place_error_m, shape_m
from .sight_reports import Located, LocatedList


def box_error(located: Located) -> float | None:
    """A point is in a measured box only this deep (m).  With a guessed height that is the edges' own error: the guess's whole
    error would take the box away, and the arm would not avoid the object at all."""
    if located.edge_mm is not None:
        return float(located.edge_mm) / 1000.0
    return place_error_m(located)


def box_of(located: Located) -> MeasuredBox | None:
    """MeasuredBox for a Located; None if its measurement is incomplete or a hand is carrying it."""
    incomplete = not located.found or located.center_xyz is None or located.size is None or located.top is None
    if incomplete or located.on.startswith("held"):
        return None
    length, width, height = map(float, located.size)
    grow = 2.0 * shape_m(located)  # it may reach so far past its footprint on each side
    length, width = length + grow, width + grow
    disc = located.round or located.grip_yaw is None
    x, y = (float(v) for v in located.center_xyz[:2])
    return MeasuredBox(located.id, located.label, (x, y), (length / 2, (length if disc else width) / 2),
                       0.0 if located.grip_yaw is None else float(located.grip_yaw) - 90.0, disc,
                       float(located.top) - height if located.on_z is None else float(located.on_z),
                       max(float(located.top), float(located.top_clear or 0.0)) + (located.top_err_mm or 0.0) / 1000.0,  # a pixel's height
                       len(located.views), located.step, box_error(located))


def boxes(software) -> list[MeasuredBox]:
    """Every object of the memory that has a whole measurement and no hand carrying it, as a box."""
    memory = [] if software.scene is None else software.scene.located()
    return [box for box in map(box_of, memory) if box is not None]


def known_objects(software) -> LocatedList:
    return LocatedList([] if software.scene is None else software.scene.known())


class HandBefore(NamedTuple):
    """One arm as a call that can move a hand begins."""
    start: Any  #: the grasp frame
    squeezing: bool
    holding: bool  #: holding() said True
    caught: Any  #: the arm's latest close that caught something (compared by identity)


def hand_states(software) -> dict:
    """For each arm, a HandBefore to compare with once the call is over."""
    operator, states = software.operator, {}
    for arm in software.rig.arms:
        frame, squeezing = operator.grasp_frame(arm), operator.squeezing(arm)
        holding = operator.holding(arm) is True
        states[arm] = HandBefore(frame, squeezing, holding, operator.arms[arm].caught)
    return states


def notify_hands(software, before: dict) -> None:
    """Report releases to the perception: opened fingers (placed where the motion began), a grip that shut on nothing more
    (placed where that was first read) or a new close; and report a close that caught an object."""
    for arm, was in before.items():
        _notify_one(software.operator, software.scene, arm, was)


def _where_dropped(operator, record, arm):
    return operator.grasp_frame(arm) if record.let_go is None else record.let_go


def _notify_one(operator, memory, arm, was: HandBefore) -> None:
    record = operator.arms[arm]
    opened = was.squeezing and not operator.squeezing(arm)
    new_close = record.caught is not was.caught
    let_go = opened or new_close or (was.holding and operator.holding(arm) is not True)
    if let_go:
        dropped_at = _where_dropped(operator, record, arm)
        memory.released(was.start if opened else dropped_at, arm)
    if new_close and record.grasped:
        memory.grasped(operator.grasp_frame(arm), arm, record.held_thing and record.held_thing[0])
