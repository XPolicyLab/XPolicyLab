"""Motion calls (move, set_gripper, go_home, hold_still) as functions of the episode's RobotSoftware.

The arm operator runs them.  Each one passes it the boxes of the objects measured so far, for the paths to stay clear of."""

from __future__ import annotations

from ..arms.judge import MotionFault, hand_rotation, width_opening
from . import readings
from .arguments import degrees_given, step_count, world_point
from .call_gate import CallError
from .motion_reports import GripReport, MoveReport
from .scene_memory import boxes
from .state_reports import HoldReport
from ..core import spec
from ..core.faults import BadRequest

_ANGLES = ("pitch", "yaw", "roll")
_NO_PACE = "pace= is not enabled in this version: moves run at the usual pace"
_CARRIED_OUT = "the move was carried out; the remaining code of the cell did not run, so you can check the scene first"


def _contact(contact):
    return contact if isinstance(contact, str) else bool(contact)


def _stop_cell_after(report) -> None:
    """The cell stops after a motion that was refused or blocked: its next ones would start from the wrong place."""
    refused = not (report.moved or report.dry_run)
    kind = "MoveRefused" if refused else report.halt
    if kind:
        raise CallError(kind, str(report) if refused else f"{report}\n{_CARRIED_OUT}")


def move(software, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, path="auto", dry_run=False, contact=False,
         pace=None, offers=True, other_home=False, brief=False, R=None, pointing=None, closing=None) -> MoveReport:
    rot = hand_rotation(R, pointing, closing)
    if pace is not None and not spec.PACE_OPEN:
        raise MotionFault(_NO_PACE)
    goal = None if xyz is None else world_point(xyz)
    angles = {name: degrees_given(value, name) for name, value in zip(_ANGLES, (pitch, yaw, roll))}
    flags = {name: bool(value) for name, value in (("dry_run", dry_run), ("offers", offers), ("brief", brief))}
    report = software.operator.move(arm, goal, by=by, grip=grip, path=path, things=boxes(software), contact=_contact(contact),
                                    pace=pace, other_home=bool(other_home and dry_run), rot=rot, **angles, **flags)
    _stop_cell_after(report)
    return report


def set_gripper(software, arm, opening=None, *, width_m=None) -> GripReport:
    if (opening is None) == (width_m is None):
        raise BadRequest("set_gripper: give either opening ('open', 'close' or 0..1) or width_m, not both")
    if width_m is not None:
        opening = width_opening(software.rig.gripper, width_m)
    return software.operator.set_gripper(arm, opening, things=boxes(software))


def go_home(software, arm="both", *, dry_run=False):
    return software.operator.go_home(arm, dry_run=bool(dry_run), things=boxes(software))


def hold_still(software, steps) -> HoldReport:
    held = software.operator.hold_still(step_count(steps))
    after = readings.status(software)
    return HoldReport(held, software.rig.step_s, after)
