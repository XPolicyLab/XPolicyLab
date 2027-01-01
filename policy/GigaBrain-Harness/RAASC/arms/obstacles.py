"""Measured objects as upright boxes, and whether a planned motion goes into one."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core import spec

#: a path is looked at every so far of the grasp point's way: half the pads' length (spec.PAD_HALF_M), so no pad-sized part
#: is skipped
SAMPLE_M = spec.PAD_HALF_M


@dataclass(frozen=True)
class MeasuredBox:
    """An upright box (a cylinder when round)."""

    id: int
    label: str
    center: tuple[float, float]
    half: tuple[float, float]  #: half length (long side) and half width; a round one's radius twice
    heading: float  #: of the long side (degrees)
    round: bool
    bottom: float
    top: float
    views: int
    step: int | None = None  #: episode step of the measurement
    err: float | None = None  #: the measurement's own error (m) as perception reported it; None: not known

    @property
    def margin(self) -> float:
        """M/S  a point is in the box only this deep: its own reported measurement error (0 when none was reported)."""
        err = self.err
        return 0.0 if err is None else float(err)

    @property
    def inset(self) -> float:
        """D  How deep a point must be in it to count: its margin, but no deeper than leaves it SAMPLE_M across in every size (a
        path is looked at that often: a narrower box, a pen's, could be passed through unseen); one narrower than that stays whole."""
        least = min(*self.half, 0.5 * (self.top - self.bottom))
        return min(self.margin, max(0.0, least - 0.5 * SAMPLE_M))

    @property
    def name(self) -> str:
        return f"Located#{self.id} '{self.label}'"

    #: the label as names are compared: no outer blanks, lower case
    @property
    def key(self) -> str:
        return self.label.strip().lower()

    def _from_centre(self, points: np.ndarray):
        """Distances from the centre that the half sizes bound: one for a round one, else along and across."""
        flat = points[..., :2] - np.asarray(self.center, float)
        if self.round:
            return (np.linalg.norm(flat, axis=-1),)
        turn = math.radians(self.heading)
        cos, sin = math.cos(turn), math.sin(turn)
        return np.abs(flat @ np.array([cos, sin])), np.abs(flat @ np.array([-sin, cos]))

    def covers(self, points: np.ndarray, grow: float = 0.0) -> np.ndarray:
        """For points of shape (..., 3): True where a point lies over or under the footprint, widened by ``grow``."""
        inside = [d <= half + grow for d, half in zip(self._from_centre(np.asarray(points, float)), self.half)]
        return inside[0] if len(inside) == 1 else inside[0] & inside[1]

    def contains(self, point, grow: float | None = None) -> bool:
        """Whether ``point`` is in it, grown by ``grow`` (default: its own measurement error)."""
        pad = self.margin if grow is None else grow
        if not self.covers(np.asarray(point, float), pad):
            return False
        low, high = self.bottom - pad, self.top + pad
        return low <= point[2] <= high

    def distance(self, points) -> np.ndarray:
        """Per point of ``points`` (..., 3), its gap to the box, which is zero inside."""
        points = np.asarray(points, float)
        out = [np.maximum(d - half, 0.0) for d, half in zip(self._from_centre(points), self.half)]
        beside = out[0] if len(out) == 1 else np.hypot(*out)
        z = points[..., 2]
        return np.hypot(beside, np.maximum(np.maximum(self.bottom - z, z - self.top), 0.0))


def _poses_between(model, configs) -> list[np.ndarray]:
    poses = [model.grasp_frame(np.asarray(configs[0], float))]
    for start, stop in zip(configs[:-1], configs[1:]):
        start, stop = np.asarray(start, float), np.asarray(stop, float)
        last = model.grasp_frame(stop)
        way = float(np.linalg.norm(last[:3, 3] - poses[-1][:3, 3]))
        pieces = max(1, math.ceil(way / SAMPLE_M))
        poses.extend(model.grasp_frame(start + (stop - start) * (k / pieces)) for k in range(1, pieces))
        poses.append(last)
    return poses


def hand_points(model, configs, gap: float, hang: float | None) -> tuple[np.ndarray, list[str]]:
    """The hand along ``configs``: points (samples, points, 3) and what each is.

    'fingers' marks the grasp point, the fingertips and, for an open hand, the two fingers ``gap`` apart; 'held' points sit
    ``hang`` beneath the grasp point, at the underside of whatever the hand carries.
    """
    beyond = model.rig.tip_reach - model.rig.grasp_reach
    rows = []
    for pose in _poses_between(model, configs):
        grasp = pose[:3, 3]
        tips = grasp + beyond * pose[:3, 0]
        row = [grasp, tips]
        if gap > 0.0:
            aside = gap / 2 * pose[:3, 1]
            row += [p for base in (grasp, tips) for p in (base + aside, base - aside)]
        if hang is not None:
            row.append(grasp - np.array([0.0, 0.0, hang]))
        rows.append(row)
    held = [] if hang is None else ["held"]
    return np.array(rows), ["fingers"] * (len(rows[0]) - len(held)) + held


def latest_boxes(boxes: Sequence[MeasuredBox]) -> list[MeasuredBox]:
    """Newest first, without the boxes a newer measurement replaces (same label, or its centre inside the newer one)."""
    def age(i):
        step = boxes[i].step
        return (-1 if step is None else step, i)

    seen, kept = [], []
    for i in sorted(range(len(boxes)), key=age, reverse=True):
        box = boxes[i]
        middle = (*box.center[:2], 0.5 * (box.bottom + box.top))
        if not any(newer.key == box.key or newer.contains(middle, 0.0) for newer in seen):
            kept.append(box)
        seen.append(box)
    return kept


def first_entry(points: np.ndarray, kinds: list[str], boxes: Sequence[MeasuredBox], end,
                held_slack: float = 0.0) -> tuple[MeasuredBox, str, float] | None:
    """(box, 'fingers' or 'held', depth under its top) for the earliest entry of the hand into a box, below that box's top.

    ``held_slack``: what the arm carries counts only this much deeper (the measurement error of its own box).

    Going in means no point was in before: a path may leave a box it starts in.  The target box (at ``end``, which the move picks
    from or places into or onto) can only be struck by the carried object, sideways while the hand is over its top, unless a
    part of the hand rises into it from below.
    """
    held = np.array([k == "held" for k in kinds])
    z = points[..., 2]
    # passing under a box is fine; what is carried hangs from the grasp point, so for it that point counts
    hand = (points, z, [("fingers", ~held), ("held", held)], np.where(held, held_slack, 0.0), np.where(held, z[:, :1], z))
    found = None
    for box in boxes:
        for at, kind, columns, inside in _entries(box, hand, end):
            if found is None or at < found[0]:
                below = points[at:][:, columns][inside[at:][:, columns]][:, 2]
                found = (at, box, kind, float(box.top - below.min()))
    return None if found is None else found[1:]


def _entries(box: MeasuredBox, hand: tuple, end):
    """(row, kind, its columns, the points inside) for each kind of point that enters ``box`` (first_entry's rule), in the
    order fingers, held."""
    points, z, sorts, slack, lowest_ok = hand
    covered = box.covers(points, -box.inset)
    deep = (z < box.top - box.inset - slack) & (lowest_ok > box.bottom - box.inset)
    inside = covered & deep
    from_under = bool((covered[0] & (z[0] < box.bottom - box.margin)).any())
    if not from_under and bool(box.covers(np.asarray(end, float), box.margin + spec.PAD_AHEAD_M)):  # the farthest the pads reach
        # the target box: only the carried thing, coming in from the side while the hand is over the top
        side, gate, sorts = ~covered[:-1] & deep[:-1], z[1:, 0] >= box.top - box.inset, sorts[1:]
    else:
        side = gate = None
    for kind, columns in sorts:
        if not columns.any():
            continue
        now_in = inside[:, columns].any(axis=1)
        enters = now_in[1:] & ~now_in[:-1]
        if side is not None:
            enters &= side[:, columns].any(axis=1) & gate
        if enters.any():
            yield 1 + int(np.argmax(enters)), kind, columns, inside


_GOES = ("the fingers go", "the held object goes")


def entry_text(entry) -> str:
    box, kind, depth = entry
    goes = _GOES[kind == "held"]
    return f"{goes} into {box.name}, {100 * depth:.0f} cm past its top"
