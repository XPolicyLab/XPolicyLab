"""An object seen by one camera only: it is taken to rest on the floor, and its height is known or guessed.

A guess takes the one isotropic prior, as tall as it is wide (capped by what its upright sides say, where their own pixel error
allows reading them), and reports the other prior's height (as deep along the view as it is wide) with it.  Every guessed result
is marked guessed.  The outline's convex hull is carried to level planes and cut exactly (cones.py): no grid.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import spec
from ..core.scene_facts import TABLE
from .cones import clipped, half_planes, hull_of
from .openspace import Sighting, table_span
from .solids import SolidFit, fit_footprint

PICK_SHARE = spec.EDGE_PX  #: an outline's edge and a side's ends are read to half a pixel (EDGE_PX's rule)


def _wedge(polygon: np.ndarray, here: np.ndarray, turn: float, side: int, width: float) -> np.ndarray:
    """The part of a polygon within ``width`` (a turn around ``here``) of its extreme turn on one side."""
    inner = turn - side * width
    normal = side * np.array([math.sin(inner), -math.cos(inner)])
    return clipped(polygon, normal[None, :], np.array([normal @ here]))


def side_heights(sighting: Sighting, floor: float) -> list[float]:
    """For each side of the outline, the implied height in metres, kept only when it exceeds its own error.

    An upright edge runs straight out from the point under the camera on the floor: from its foot at r to r A / (A - h), A the
    camera's height.  So the side is the part of the outline, carried to the floor, within a pixel of its extreme turn around that
    point.  It is fooled twice over: an edge pointing along the viewing direction reads too tall, and a curved side whose
    visible end stops short of its top reads too low.  Each end is read to half a pixel; a side counts when its height exceeds its sigma.
    """
    cam = sighting.camera
    above = float(cam.position[2] - floor)
    hull, cut = hull_of(sighting, PICK_SHARE)
    if len(hull) < 3 or above < spec.CAMERA_NEAR_M:
        return []
    flat = cam.on_plane(hull, floor)
    if not np.isfinite(flat).all():
        return []
    flat, here = flat[:, :2], cam.position[:2]
    away = flat - here
    middle = math.atan2(*(away.mean(axis=0)[::-1]))
    turns = (np.arctan2(away[:, 1], away[:, 0]) - middle + math.pi) % (2 * math.pi) - math.pi
    if np.ptp(turns) >= math.pi:  # the camera stands over it: no side runs out from under it
        return []
    heights = []
    for side, k in ((1, int(np.argmax(turns))), (-1, int(np.argmin(turns)))):
        reach = float(np.hypot(*away[k]))
        pixel = spec.pixel_size(math.hypot(reach, above), cam.focal) / reach  # a pixel there, as a turn around ``here``
        band = side * (turns[k] - turns) <= pixel
        if cut[band].any():
            continue
        piece = _wedge(flat, here, middle + turns[k], side, pixel)
        if len(piece) < 2:
            continue
        ends = np.hypot(*(piece - here).T)
        near, far = float(ends.min()), float(ends.max())
        # half a pixel's shift on the floor, radially (the plane step)
        near_shift, far_shift = (PICK_SHARE * spec.plane_step(math.hypot(r, above), cam.focal, (0.0, 0.0, above / math.hypot(r, above)))
                                 for r in (near, far))
        height = above * (1.0 - near / far)
        if height > above * math.hypot(near_shift / far, near * far_shift / far ** 2):
            heights.append(height)
    return heights


class _OneView:
    """The outline carried to level planes over the floor."""

    def __init__(self, sighting: Sighting, floor: float):
        hull = hull_of(sighting, PICK_SHARE)[0]
        self.sighting, self.floor, self.hull = sighting, floor, hull
        self.base = self._section(floor)

    def _section(self, z: float) -> np.ndarray:
        flat = self.sighting.camera.on_plane(self.hull, z)
        return flat[np.isfinite(flat).all(axis=1)][:, :2]

    def footprint(self, height: float) -> np.ndarray | None:
        """What lies under both the bottom and the top of an object so high."""
        top = self._section(self.floor + height)
        both = clipped(self.base, *half_planes(top)) if len(top) >= 3 else top
        return both if len(both) >= 3 else None

    def isotropic(self, low: float, high: float) -> tuple[np.ndarray, float]:
        """The prior: as tall as its footprint is wide, no taller than its sides say."""
        height = float(np.clip(min([fit_footprint(self.base).width] + side_heights(self.sighting, self.floor)), low, high))
        points = self.footprint(height)
        return (self.base if points is None else points), height

    def along_view(self, low: float, high: float) -> float | None:
        """The other prior: the height at which it is as deep along the view as it is wide (the tallest that fits the outline when
        it stays deeper; halved, both shrink with the height)."""
        along = self.base.mean(axis=0) - self.sighting.camera.position[:2]
        along = along / max(np.linalg.norm(along), 1e-9)
        across = np.array([-along[1], along[0]])

        def deep(height: float) -> bool:
            points = self.footprint(height)
            return points is not None and np.ptp(points @ along) > np.ptp(points @ across)

        if self.footprint(low) is None:
            return None
        if not deep(low):
            return low
        for _ in range(20):  # 0.5 m to less than a thousandth of a millimetre
            middle = 0.5 * (low + high)
            low, high = (middle, high) if deep(middle) else (low, middle)
        return low


def measure_from_one(sighting: Sighting, floor: float = TABLE.height, height: float | None = None) -> SolidFit:
    """Footprint and height of an object that only one camera sees, placed at the ``floor`` level; ``height`` is used
    when an earlier reading gave it, otherwise it is guessed."""
    out = SolidFit(views=[sighting.cam], single=True, guessed=height is None)

    def fails(why: str) -> SolidFit:
        out.notes += [why]
        return out

    if not sighting.mask.any():
        return fails("empty outline")
    view = _OneView(sighting, floor)
    if len(view.base) < 3:
        return fails("fewer than 3 points of the outline land on the table plane")
    (x0, x1), (y0, y1) = table_span([sighting])
    table = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)
    view.base = clipped(view.base, *half_planes(table))
    if len(view.base) < 3:
        return fails("nothing of the projected footprint stays on the table")
    flat = view.base.mean(axis=0)
    low = spec.pixel_size(float(np.linalg.norm(np.array([*flat, floor]) - sighting.camera.position)), sighting.camera.focal)
    if height is not None:
        h, points = float(height), view.footprint(float(height))
        if points is None:
            return fails("the outline cannot come from an object of that height")
    else:
        points, h = view.isotropic(low, spec.HIGHEST_M)
        other = view.along_view(low, spec.HIGHEST_M)
        out.heights = (h, other if other is not None else h)
        out.notes.append(GUESSED)
    foot = fit_footprint(points)
    cx, cy = foot.center
    out.top, out.bottom, out.yaw, out.round, out.fits = floor + h, floor, foot.heading, foot.round, dict(foot.fits)
    out.center = (float(cx), float(cy), float(floor + h / 2.0))
    out.size = (foot.length, foot.width, h)
    out.surface = np.column_stack([points, np.full(len(points), floor + h)])
    out.explained[sighting.cam] = 1.0
    out.edge_mm = _one_view_error(sighting, floor, h, cx, cy, 0.0)
    out.err_mm = _one_view_error(sighting, floor, h, cx, cy, 0.0 if out.heights is None else abs(out.heights[0] - out.heights[1]))
    return out


def _one_view_error(sighting, floor, h, cx, cy, spread: float) -> float:
    """How far the footprint moves (mm) when the height is off: by the two priors' difference when guessed, and by a pixel's
    height equivalent; at least a pixel (no upper limit)."""
    here = sighting.camera.position
    middle = np.array([cx, cy, floor + h / 2.0])
    way = middle - here
    distance = float(np.linalg.norm(way))
    beside, down = math.hypot(float(way[0]), float(way[1])), max(-float(way[2]), 1e-9)
    off = max(spec.height_step(distance, sighting.camera.focal, way / max(distance, 1e-12)), spread)
    pixel = 1000.0 * spec.pixel_size(float(np.linalg.norm(np.array([cx, cy, floor + h]) - here)), sighting.camera.focal)
    return float(max(pixel, 1000.0 * off * beside / down))


GUESSED = "its height is a guess: just one camera sees it"  # a note perception drops when it reports the guess itself
