"""Objects found by several phrases and cameras, and the episode's log of them."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .hand_math import error_m, listed_text, point_text
from ..core import spec


@dataclass
class ListedObject:
    """One physical object: votes by phrase, its best measurement, its log state."""
    id: Any
    label: str
    votes: dict
    thing: Any
    cams: list
    state: str = ""
    fails: int = 0
    robot_share: float = 0.0  #: the largest share of its outlines on the robot

    @property
    def center(self):
        return self.thing.center

    xyz = center

    @property
    def size(self):
        return self.thing.size

    @property
    def top(self):
        return self.thing.top

    def __repr__(self):
        thing = self.thing
        votes = ", ".join(f"{phrase} {score:.2f}" for phrase, score in sorted(self.votes.items(), key=lambda v: -v[1]))
        size = "×".join(f"{v:.3f}" for v in thing.size) if thing.size else "?"
        failed = f", failed {self.fails}" if self.fails else ""
        state = f"  [{self.state}{failed}]" if self.state else ""
        robot = f"  the robot covers {100 * self.robot_share:.0f}% of it" if self.robot_share else ""
        return (f"#{self.id} '{self.label}'  centred at {point_text(thing.center_xyz)}, top at z {thing.top:.3f}, measures {size}  (Located#{thing.id}, "
                f"seen by {', '.join(self.cams)}; votes {votes}){robot}{state}")


class ObjectList(list):
    """Prints one object per line."""

    def __init__(self, items=(), notes=()):
        super().__init__(items)
        self.notes = list(notes)

    def __repr__(self):
        count = len(self)
        head = f"Census: {count} object{'' if count == 1 else 's'}" if count else "Census: nothing found"
        return listed_text(head, self, self.notes)

    __str__ = __repr__


@dataclass
class LogEntry:
    id: int
    label: str
    xyz: tuple
    size: Any
    state: str = "new"  #: new, seen, moved, missing, or what robot.log_state set (placed, failed, done, ...)
    fails: int = 0
    step: Any = None  #: when it was last seen / marked
    thing: Any = None
    history: list = field(default_factory=list)  #: (step, what)

    def __repr__(self):
        failed = f", failed {self.fails}" if self.fails else ""
        return f"#{self.id} '{self.label}' at {point_text(self.xyz)}  {self.state}{failed}  (as of step {self.step})"

    def _note(self, step, what) -> None:
        self.history[len(self.history):] = [(step, what)]

    def _see(self, located, step) -> None:
        self.xyz, self.size, self.thing, self.step = tuple(located.center_xyz), located.size, located, step


class ObjectLog(dict):
    """Per-episode object memory: id -> LogEntry."""

    def by_state(self, *states):
        return [e for e in self.values() if e.state in states]

    def __repr__(self):
        if not self:
            return "Memo: empty (robot.list_objects(...) or robot.update_log(things) fills it)"
        return "\n".join(["Memo:", *(f"  {self[number]!r}" for number in sorted(self))])

    __str__ = __repr__

    def _add(self, label, located, step) -> LogEntry:
        number = max(self, default=0) + 1
        self[number] = LogEntry(number, label, tuple(located.center_xyz), located.size, "new", 0, step, located, [(step, "new")])
        return self[number]


# -- same object? --------------------------------------------------------------------------------------
def narrow_side(size) -> float | None:
    return float(min(size[0], size[1])) if size else None


def same_place(center1, size1, center2, size2, err1=None, err2=None) -> bool:
    """Two measurements of one object.  Two distinct rigid objects cannot overlap: the discs inscribed in their footprints
    keep their centres at least half their narrow sides added apart side by side, and stacked ones at least half their heights
    added apart in height.  So centres closer than that across and in height (the height test at least the two measurements'
    own errors added) are one object."""
    sides = [side for side in (narrow_side(size1), narrow_side(size2)) if side]
    if not sides:
        return False
    heights = sum(float(size[2]) for size in (size1, size2) if size)
    apart = math.hypot(center1[0] - center2[0], center1[1] - center2[1])
    errors = (err1 or 0.0) + (err2 or 0.0)
    return apart < 0.5 * sum(sides) and abs(center1[2] - center2[2]) < max(0.5 * heights, errors)


# -- merging -------------------------------------------------------------------------------------------
def overlapping_groups(masks, share=spec.GROUP_SHARE) -> list[list[int]]:
    """Indices of masks grouped by overlap (over ``share`` of the smaller one), in order of first appearance of each group's root."""
    parent = list(range(len(masks)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a in range(len(masks)):
        for b in range(a + 1, len(masks)):
            common = float((masks[a] & masks[b]).sum())
            if common and common / min(masks[a].sum(), masks[b].sum()) > share:
                parent[root(b)] = root(a)
    groups = {}
    for k in range(len(masks)):
        groups.setdefault(root(k), []).append(k)
    return list(groups.values())


@dataclass
class _Merged:
    thing: Any
    votes: dict
    cams: set
    robot_share: float = 0.0

    def take(self, located, votes, cam, robot_share: float = 0.0) -> None:
        for phrase, score in votes.items():
            self.votes[phrase] = self.votes.get(phrase, 0.0) + score
        self.cams.add(cam)
        self.robot_share = max(self.robot_share, robot_share)
        if self._quality(located) > self._quality(self.thing):
            self.thing = located

    @staticmethod
    def _quality(located):
        return len(located.views), -(located.err_mm or 1e9)


class ObjectMerger:
    def __init__(self):
        self.found: list[_Merged] = []

    def add(self, located, votes, cam, robot_share: float = 0.0) -> None:
        for known in self.found:
            if same_place(known.thing.center_xyz, known.thing.size, located.center_xyz, located.size, error_m(known.thing), error_m(located)):
                known.take(located, votes, cam, robot_share)
                return
        self.found.append(_Merged(located, dict(votes), {cam}, robot_share))

    def listed(self) -> list[ListedObject]:
        return [ListedObject(number, max(m.votes.items(), key=lambda v: v[1])[0], m.votes, m.thing, sorted(m.cams), robot_share=m.robot_share)
                for number, m in enumerate(self.found, 1)]


# -- matching with the log -----------------------------------------------------------------------------
def match_log(log: ObjectLog, seen, farthest):
    """({index of seen: (id, 'seen' or 'moved')}, ids not seen); ``seen``: [(measurement, label), ...]."""
    free, matched = set(log), {}
    for k, (located, _) in enumerate(seen):
        best = None
        for number in free:
            entry = log[number]
            if same_place(entry.xyz, entry.size, located.center_xyz, located.size, error_m(entry.thing), error_m(located)):
                away = math.dist(entry.xyz, located.center_xyz)
                if best is None or away < best[0]:
                    best = away, number
        if best is not None:
            matched[k] = best[1], "seen"
            free.discard(best[1])
    pairs = []
    for k, (located, label) in enumerate(seen):
        if k not in matched:
            for number in free:
                away = math.dist(log[number].xyz[:2], located.center_xyz[:2])
                if log[number].label == label and (farthest is None or away <= farthest):
                    pairs.append((away, k, number))
    for _, k, number in sorted(pairs):
        if k not in matched and number in free:
            matched[k] = number, "moved"
            free.discard(number)
    return matched, free
