"""The gripper and what it remembers of a grasp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..arms.wrist import wrist_rotation
from . import natives
from .faults import RobotFault
from ..arms.judge import CLOSED, MotionFault, opening_value
from .hand_math import PAD_ACROSS, TIPS_BEYOND, Footprint, floats, numbered
from ..core import spec


def _kept(notes_of, arm, note):
    notes_of()[arm] = note
    return note


@dataclass
class GraspNote:
    """Where a hand closed on a part."""
    arm: str
    z: float
    at: tuple
    angles: tuple
    width_mm: float | None
    bottom_z: float | None  #: what the part stood on
    top: float | None = None
    thing: object = None  #: the measured object under the hand
    rel_hand: tuple | None = None  #: part centre from the grasp point, in the hand frame
    released: bool = False

    @property
    def above_bottom(self):
        """Grasp point height above the part's bottom (m), or None."""
        bottom = self.bottom_z
        return bottom if bottom is None else float(self.z - bottom)

    def release_z(self, surface_z, gap=0.0):
        """Grasp point height that puts the part's bottom ``gap`` m above a surface at ``surface_z``."""
        height = self.above_bottom
        if height is None:
            raise RobotFault("grasp memo: the part's bottom is unknown - robot.note_grasp(arm, thing) or note_grasp(arm, bottom_z=...)")
        return float(surface_z) + height + float(gap)

    def __repr__(self):
        what = "a part" if self.thing is None else f"Located#{self.thing.id} '{self.thing.label}'"
        height = self.above_bottom
        where = "bottom unknown" if height is None else f"{1000 * height:.1f} mm above its bottom (z {self.bottom_z:.3f})"
        width = "" if self.width_mm is None else f"  closed on {self.width_mm:.1f} mm"
        return f"GraspMemo {self.arm}: {what} grasped at z {self.z:.3f}, {where}{width}" + ("  (released since)" if self.released else "")


def _is_close(opening) -> bool:
    """whether an opening squeezes: up to judge.CLOSED (core/spec.py CLOSED, the pads meet before the goal)."""
    try:
        return opening_value(opening) <= CLOSED
    except MotionFault:
        return False


class Touching:
    """set_gripper | note_grasp, last_grasp"""

    # -- gripper -----------------------------------------------------------------------------------
    @numbered
    def set_gripper(self, arm, opening=None, *, width_m=None):
        """Drive a gripper to an opening: 'open', 'close', or a number from 0 (shut) to 1 (wide, a gap of about {open_cm} cm);
        or width_m=, the gap between the pads in metres (0 .. {open_cm} cm), in place of an opening (giving both is refused).  Shut on nothing, it does not
        squeeze; set narrower than what is between the pads, the fingers press on it, and they keep pressing until the next
        command.  The GripReport has .opening, .width_m and .holding (True or False; None when a close ended with the pads
        still near their widest).  An open that stops short of what was asked (an object still between the pads, say) raises nothing:
        the GripReport then carries a note with how far apart the pads are and, if they held something, how far apart they were on it."""
        grip = self._plain_set_gripper(arm, opening, width_m=width_m)
        try:
            notes = self._grasp_notes()
            if not _is_close(opening):
                # released only when asked wider than it was held (the free pad gap asked against the width at the close)
                asked = float(width_m) if width_m is not None else spec.pad_gap(opening_value(opening), False)
                held = None if arm not in notes else notes[arm].width_mm
                if arm in notes and (held is None or 1000.0 * asked > held):
                    notes[arm].released = True
            elif getattr(grip, "holding", None):
                notes[arm] = self._note_now(arm, width_m=getattr(grip, "width_m", None))
        except Exception:  # noqa: BLE001  (the note must never break a grip)
            pass
        return grip

    @numbered
    def _plain_set_gripper(self, arm, opening=None, *, width_m=None):
        """Drive a gripper to 'open', 'close' or an opening from 0 (shut) to 1 (wide, a gap of about {open_cm} cm).
        The GripReport has .opening, .width_m and .holding (True or False; None when a close ended with the pads still near their
        widest).  Fingers set on something keep pressing until the next command.  An open that stops short of what was asked raises
        nothing: the GripReport then carries a note with how far apart the pads are and, if they held something, how far apart they were on it."""
        return self._send[natives.SET_GRIPPER.label](arm, opening, **({} if width_m is None else {"width_m": width_m}))

    def _grasp_notes(self) -> dict:
        return self.__dict__.setdefault("_grasp_note", {})

    def _note_now(self, arm, thing=None, bottom_z=None, width_m=None) -> GraspNote:
        now = self.status()[arm]
        at = np.asarray(now.at, float)
        thing = self._located_under(at) if thing is None else thing
        centre = None if thing is None else getattr(thing, "center_xyz", None)
        bottom = bottom_z
        if bottom is None and thing is not None:
            if getattr(thing, "on_z", None) is not None:
                bottom = float(thing.on_z)
            elif thing.size is not None and thing.center_xyz is not None:
                bottom = float(thing.center_xyz[2]) - 0.5 * float(thing.size[2])
        in_hand = None if centre is None else floats(wrist_rotation(*now.angles).T @ (np.asarray(centre, float) - at))
        if width_m is None and arm in self._grasp_notes():
            before = self._grasp_notes()[arm].width_mm
            width_m = None if before is None else before / 1000.0
        top = None if thing is None or thing.top is None else float(thing.top)
        return GraspNote(arm, float(at[2]), floats(at), floats(now.angles), None if width_m is None else 1000.0 * float(width_m),
                         None if bottom is None else float(bottom), top, thing, in_hand)

    def _located_under(self, at, reach=PAD_ACROSS):
        """The measured object, not in a hand, under (or within ``reach``, the pads' reach across the pointing axis, of) the grasp point, the grasp point
        between its bottom and the fingertips' reach above its top."""
        best = None
        for t in list(self._send[natives.KNOWN_OBJECTS.label]()):  # (not the public method, which a cell may shadow)
            whole = getattr(t, "found", False) and t.center_xyz is not None and t.size is not None and t.top is not None
            if not whole or str(getattr(t, "on", "")).startswith("held"):
                continue
            if not float(t.center_xyz[2]) - 0.5 * float(t.size[2]) <= at[2] <= float(t.top) + TIPS_BEYOND:
                continue
            away = float(Footprint(t).distance(at[:2])[0])
            if away <= reach and (best is None or away < best[0]):
                best = away, t
        return best and best[1]

    def note_grasp(self, arm, thing=None, *, bottom_z=None):
        """Record now how high the hand holds its part above the part's bottom (no steps).  A close that
        holds does this by itself (a set_gripper close, or pick's; a move(grip='close') does not), taking the measured object
        under the hand and its .on_z as the bottom;
        call it to name the object (a Located), or give ``bottom_z`` when you know where the part's bottom was (e.g. it
        stood on a surface of known height).  Returns GraspNote (printed as GraspMemo)."""
        return _kept(self._grasp_notes, arm, self._note_now(arm, thing, bottom_z))

    def last_grasp(self, arm):
        """The last grasp of this arm (GraspNote, printed as GraspMemo, or None): .z, .above_bottom, .release_z(surface_z, gap) -
        the grasp point height that sets the part's bottom on a surface.  No steps.  Only a set_gripper close that holds and
        pick record a grasp: after a move(grip='close') there may be none (robot.note_grasp records one), and a
        move(grip='open') does not mark it released."""
        return self.__dict__.get("_grasp_note", {}).get(arm)
