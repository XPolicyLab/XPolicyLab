"""Rows and grids of equally spaced slots.

No angle windows: links between nearest neighbours are split by whether they lie nearer the main direction or across it
and every given point's distance from its fitted slot is reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .hand_math import TABLE_HEIGHT, notes_text, point_text
from ..core import spec


@dataclass
class SlotCell:
    i: int
    j: int
    xyz: tuple
    observed: bool

    def __repr__(self):
        return f"slot ({self.i},{self.j}) {point_text(self.xyz)}" + ("" if self.observed else " (filled in)")


@dataclass
class SlotLattice:
    """Slot (i, j) is at origin + i * step + j * row_step."""
    origin: tuple
    step: tuple  #: (dx, dy) from one slot to the next along a row
    row_step: tuple | None  #: (dx, dy) from one row to the next (None: a single row)
    n_i: int
    n_j: int
    z: float
    slots: list
    rms_mm: float
    max_mm: float
    notes: list = field(default_factory=list)
    off_mm: list = field(default_factory=list)  #: each given point's distance from its fitted slot, in the order given
    off_mm: list = field(default_factory=list)  #: each given point's distance from its fitted slot, in the order given

    @property
    def pitch(self):
        return float(np.hypot(*self.step)), None if self.row_step is None else float(np.hypot(*self.row_step))

    def at(self, i, j=0):
        """World point of slot (i, j); indices outside the observed range extend the grid."""
        row = 0 if self.row_step is None else j * np.asarray(self.row_step)
        x, y = np.asarray(self.origin[:2]) + i * np.asarray(self.step) + row
        return float(x), float(y), float(self.z)

    def nearest(self, xy):
        """(i, j, distance m) of the slot nearest a point."""
        away = [math.hypot(s.xyz[0] - xy[0], s.xyz[1] - xy[1]) for s in self.slots]
        best = min(range(len(away)), key=away.__getitem__)
        return self.slots[best].i, self.slots[best].j, away[best]

    @property
    def points(self):
        return [s.xyz for s in self.slots]

    def __repr__(self):
        along, between = self.pitch
        rows = f"1 row of {self.n_i}" if self.row_step is None else f"{self.n_j} rows × {self.n_i}"
        text = (f"SlotGrid: {rows} slots, pitch {1000 * along:.1f} mm along heading "
                f"{math.degrees(math.atan2(self.step[1], self.step[0])):.1f}°")
        if self.row_step is not None:
            text += f", rows {1000 * between:.1f} mm apart along {math.degrees(math.atan2(self.row_step[1], self.row_step[0])):.1f}°"
        missing = [f"({s.i},{s.j})" for s in self.slots if not s.observed]
        text += (f"  slot (0,0) at {point_text(self.origin)}  fit rms {self.rms_mm:.1f} mm (max {self.max_mm:.1f})  "
                 f"{len(self.slots) - len(missing)} of {len(self.slots)} observed")
        if missing:
            text += "\n  filled in (not observed): " + ", ".join(missing)
        if self.off_mm:
            text += "\n  given points off their slot (mm): " + ", ".join(f"{k} {mm:.1f}" for k, mm in enumerate(self.off_mm))
        return text + notes_text(self.notes)

    __str__ = __repr__


def _main_link(headings) -> int:
    """the link whose direction the links agree with most: the largest sum of cos^2 of the angles to all links."""
    turn = np.radians(headings[:, None] - headings[None, :])
    return int(np.argmax(np.sum(np.cos(turn) ** 2, axis=1)))


def _mean_link(links, chosen) -> np.ndarray:
    """The mean of the chosen links, each turned to point the way of the first."""
    first = links[chosen][0]
    return np.array([v if v @ first >= 0 else -v for v in links[chosen]]).mean(0)


def _points_the_other_way(way, first: int, second: int) -> bool:
    return bool(way[first] < -1e-9 or (abs(way[first]) <= 1e-9 and way[second] < 0))


class _Fit:
    """Least squares of points = origin + i * step (+ j * row_step) with whole i, j."""

    def __init__(self, points, step, row):
        self.points, self.origin, self.step, self.row = points, points[0], step, row
        self.i = self.j = self.fitted = None

    def indices(self):
        return np.rint(np.linalg.solve(np.stack([self.step, self.row], 1), (self.points - self.origin).T)).T

    def drop_row_if_flat(self) -> None:
        """One row only when the indices do not span two directions."""
        if self.row is not None:
            found = self.indices()
            if np.linalg.matrix_rank(np.stack([np.ones(len(found)), found[:, 0], found[:, 1]], 1)) < 3:
                self.row = None

    def refine(self) -> None:
        if self.row is None:
            self.i = np.rint((self.points - self.origin) @ self.step / (self.step @ self.step))
            self.j = np.zeros_like(self.i)
            columns = [np.ones_like(self.i), self.i]
        else:
            found = self.indices()
            self.i, self.j = found[:, 0], found[:, 1]
            columns = [np.ones_like(self.i), self.i, self.j]
        table = np.stack(columns, 1)
        solved = np.linalg.lstsq(table, self.points, rcond=None)[0]
        self.origin, self.step = solved[0], solved[1]
        if self.row is not None:
            self.row = solved[2]
        self.fitted = table @ solved

    def orient(self) -> None:
        """Along the rows toward +x (or +y), rows toward +y (or +x); indices from 0."""
        if _points_the_other_way(self.step, 0, 1):
            self.step, self.i = -self.step, -self.i
        if self.row is not None and _points_the_other_way(self.row, 1, 0):
            self.row, self.j = -self.row, -self.j
        self.origin = self.origin + self.i.min() * self.step + (0 if self.row is None else self.j.min() * self.row)
        self.i, self.j = (self.i - self.i.min()).astype(int), (self.j - self.j.min()).astype(int)


def fit_lattice(points3, rows=None) -> SlotLattice:
    if len(points3) < 2:
        raise ValueError("fit_slots needs at least two slot positions")
    points, heights = points3[:, :2], points3[:, 2]
    z = float(np.nanmedian(heights)) if np.isfinite(heights).any() else float(TABLE_HEIGHT)
    apart = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(apart, np.inf)
    spacing = float(np.median(apart.min(1)))
    if spacing < 1e-4:
        raise ValueError("fit_slots: two positions coincide")
    count = len(points)
    # nearest neighbours of a square grid are closer than its diagonal
    links = np.asarray([points[b] - points[a] for a in range(count) for b in range(a + 1, count) if apart[a, b] < spec.SLOT_LINK * spacing])
    headings = np.degrees(np.arctan2(links[:, 1], links[:, 0])) % 180.0
    turn = np.radians(headings - headings[_main_link(headings)])
    along = np.abs(np.cos(turn)) >= np.abs(np.sin(turn))  # nearer the main direction than across it
    step = _mean_link(links, along)
    row = _mean_link(links, ~along) if rows != 1 and (~along).any() else None
    fit = _Fit(points, step, row)
    fit.drop_row_if_flat()
    fit.refine()
    fit.refine()
    fit.orient()
    off = np.hypot(*(fit.fitted - points).T)
    notes = []
    n_i, n_j = int(fit.i.max()) + 1, int(fit.j.max()) + 1
    lattice = SlotLattice(tuple(float(v) for v in (*fit.origin[:2], z)), (float(fit.step[0]), float(fit.step[1])),
                          None if fit.row is None else (float(fit.row[0]), float(fit.row[1])), n_i, n_j, z, [],
                          1000 * float(np.sqrt(np.mean(off ** 2))), 1000 * float(off.max()), notes, [1000 * float(v) for v in off])
    seen = set(zip(fit.i.tolist(), fit.j.tolist()))
    lattice.slots = [SlotCell(i, j, lattice.at(i, j), (i, j) in seen) for j in range(n_j) for i in range(n_i)]
    if count < 3:
        notes.append("only two points: the spacing is their distance; check that no slot lies between them")
    return lattice


@dataclass
class SlotCheck:
    index: tuple
    xyz: tuple
    state: str  #: measured / unknown
    top: float | None
    rise_mm: float | None  #: top above the floor
    source: str

    def __repr__(self):
        return f"slot {self.index} {point_text(self.xyz)}: {self._state_text()}"

    def _state_text(self) -> str:
        if self.top is None:
            return f"UNKNOWN ({self.source})"
        return f"top {self.top:.3f}, {self.rise_mm:+.1f} mm over the floor, from {self.source}"


class SlotChecks(list):
    """Prints one slot per line."""
    floor: float | None = None
    notes: list = []

    def of(self, state):
        return [s for s in self if s.state == state]

    def __repr__(self):
        counts = {}
        for slot in self:
            counts[slot.state] = counts.get(slot.state, 0) + 1
        floor = "" if self.floor is None else f"floor z {self.floor:.3f}  "
        head = f"SlotStates: {floor}" + ", ".join(f"{number} {state}" for state, number in counts.items())
        return "\n".join([head, *(f"  {s!r}" for s in self), *(f"  note: {n}" for n in self.notes)])

    __str__ = __repr__
