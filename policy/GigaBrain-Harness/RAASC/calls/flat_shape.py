"""Heading and extent of a flat footprint (a boolean grid on a plane).

No shape verdicts: the long side by the tightest box (argmin area), the one-way direction along the best mirror axis,
toward the side the third moment points to (argmax), and the overlaps of the footprint with itself turned and mirrored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .hand_math import half_turns, turn_2d
from ..core import spec


def way_of(degrees: float) -> np.ndarray:
    return turn_2d(degrees)[:, 0].copy()  # the first column of the turn: (cos, sin)


@dataclass
class FlatShape:
    center: np.ndarray
    heading: float  #: the long side of the tightest box, mod 180
    pointing: float  #: along the best mirror axis (it may lie across the long side), toward the side that reaches farther
    skew: float  #: third moment along ``pointing`` over the spread^1.5
    length: float  #: along ``heading``
    width: float
    area: float
    grip_heading: float  #: closing direction across the narrower extent
    scores: dict  #: share of the footprint on itself turned 180 and 90 degrees, 'least' -> at the worst turn, 'mirror' -> mirrored about ``pointing``
    outline: np.ndarray  #: boundary points, subsampled
    cells: np.ndarray  #: points of the footprint, subsampled
    notes: list = field(default_factory=list)


class FlatFootprint:
    """Cells of a grid (rows y, columns x) whose cell (0, 0) is centred at (x0, y0)."""

    def __init__(self, grid: np.ndarray, x0: float, y0: float, cell: float):
        self.grid, self.x0, self.y0, self.cell = grid, x0, y0, cell
        rows, columns = np.nonzero(grid)
        self.xs, self.ys = x0 + columns * cell, y0 + rows * cell
        self.center = np.array([self.xs.mean(), self.ys.mean()])
        self.dx, self.dy = self.xs - self.center[0], self.ys - self.center[1]
        mixed = np.mean(self.dx * self.dy)
        self.covariance = np.array([[np.mean(self.dx * self.dx), mixed], [mixed, np.mean(self.dy * self.dy)]])

    # -- overlap with itself -----------------------------------------------------------------------
    def _share_inside(self, points) -> float:
        columns = np.rint((points[:, 0] - self.x0) / self.cell).astype(int)
        rows = np.rint((points[:, 1] - self.y0) / self.cell).astype(int)
        on = (columns >= 0) & (rows >= 0) & (columns < self.grid.shape[1]) & (rows < self.grid.shape[0])
        inside = np.zeros(len(columns), bool)
        inside[on] = self.grid[rows[on], columns[on]]
        return float(inside.mean())

    def sample(self) -> np.ndarray:
        """The cells from the centre, of a large footprint evenly spread ones."""
        return np.stack([self.dx, self.dy], 1)[:: max(1, len(self.dx) // 20000)]

    def turned_overlap(self, degrees: float) -> float:
        turned = self.sample() @ turn_2d(degrees).T
        return self._share_inside(turned + self.center)

    def mirrored_overlap(self, sample, degrees: float) -> float:
        way = way_of(degrees)
        return self._share_inside(2.0 * (sample @ way)[:, None] * way[None, :] - sample + self.center)

    # -- boundary ----------------------------------------------------------------------------------
    def boundary(self) -> np.ndarray:
        wide = np.pad(self.grid, 1)
        inner = wide[1:-1, 1:-1] & wide[:-2, 1:-1] & wide[2:, 1:-1] & wide[1:-1, :-2] & wide[1:-1, 2:]
        rows, columns = np.nonzero(self.grid & ~inner)
        return np.stack([self.x0 + columns * self.cell, self.y0 + rows * self.cell], 1)

    def tightest_box(self, outline) -> float:
        """R  heading of the long side of the smallest rectangle around the outline (searched every 0.5°, then 0.02°: E)."""
        points = outline[:: max(1, len(outline) // 3000)] - self.center

        def sides(angles):
            cos, sin = np.cos(np.radians(angles)), np.sin(np.radians(angles))
            along = points[:, :1] * cos + points[:, 1:] * sin
            across = -points[:, :1] * sin + points[:, 1:] * cos
            return along.max(0) - along.min(0) + self.cell, across.max(0) - across.min(0) + self.cell

        coarse = np.arange(0.0, 90.0, 0.5)
        fine = coarse[int(np.argmin(np.multiply(*sides(coarse))))] + np.arange(-0.5, 0.5, 0.02)
        along, across = sides(fine)
        best = int(np.argmin(along * across))
        return float(fine[best]) if along[best] >= across[best] else float(fine[best]) + 90.0

    # -- the one-way direction -----------------------------------------------------------------------
    def _skew(self):
        """The third moment along a heading (degrees), as a function."""
        dx, dy = self.dx, self.dy
        xxx, xxy, xyy, yyy = np.mean(dx ** 3), np.mean(dx * dx * dy), np.mean(dx * dy * dy), np.mean(dy ** 3)

        def along(degrees):
            angle = np.radians(degrees)
            cos, sin = np.cos(angle), np.sin(angle)
            return xxx * cos ** 3 + 3 * xxy * cos ** 2 * sin + 3 * xyy * cos * sin ** 2 + yyy * sin ** 3
        return along

    def one_way_heading(self) -> tuple[float, float, float]:
        """(heading along the best mirror axis, how lopsided, the mirror overlap there): R - the best axis of all, toward the side the
        third moment points to."""
        skew = self._skew()
        around = np.arange(0.0, 360.0, 0.5)
        close = float(around[int(np.argmax(skew(around)))]) + np.arange(-1.0, 1.0, 0.01)
        heading = float(close[int(np.argmax(skew(close)))])
        strength = float(skew(heading)) / max(float(np.trace(self.covariance) / 2.0) ** 1.5, 1e-18)
        sample = self.sample()
        axes = heading + np.arange(-90.0, 90.0, 0.5)
        first = float(axes[int(np.argmax([self.mirrored_overlap(sample, a) for a in axes]))])
        nearer = first + np.arange(-0.75, 0.751, 0.05)
        shares = np.array([self.mirrored_overlap(sample, a) for a in nearer])
        best = float(shares.max())
        axis = float(np.mean(nearer[shares == best]))
        return half_turns(axis if skew(axis) >= skew(axis + 180.0) else axis + 180.0), strength, best

    # -- all of it -----------------------------------------------------------------------------------
    def shape(self) -> FlatShape:
        scores = {turn: round(self.turned_overlap(turn), 3) for turn in (180, 90)}  # the turns turn_to's symmetries repeat after
        scores["least"] = round(min(map(self.turned_overlap, range(1, 181))), 3)  # the worst turn (a round shape has none)
        outline = self.boundary()
        heading = self.tightest_box(outline) % 180.0
        pointing, strength, mirror = self.one_way_heading()
        scores["mirror"] = round(mirror, 3)
        way = way_of(heading)
        along = self.dx * way[0] + self.dy * way[1]
        across = -self.dx * way[1] + self.dy * way[0]
        length, width = (float(v.max() - v.min() + self.cell) for v in (along, across))
        cells = np.stack([self.xs, self.ys], 1)
        return FlatShape(self.center, heading, pointing, strength, length, width, float(len(self.xs) * self.cell * self.cell),
                         heading + 90.0 if width <= length else heading, scores,
                         outline[:: max(1, len(outline) // 600)], cells[:: max(1, len(cells) // 8000)])
