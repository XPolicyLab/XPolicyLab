"""Measuring an object (place, size, yaw) by intersecting what two or more cameras outline.

The object lies inside the cone of each outline's convex hull, and touches every ray through an outline's edge.  So its top is at
least as high as the lowest point of any such ray inside the other cones; the highest point the cones share bounds it from above.
The first bound is taken as the top (it needs no assumption about the shape), and both are reported.  The footprint is where the
finest camera's edge rays first meet the cones below that top.  All of it is computed from planes (cones.py): no grid and no
sampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from ..core import spec
from ..core.scene_facts import TABLE
from .cones import BOUND_PX, Cone, highest_point, lowest_point, nearest, through, together
from .openspace import BELOW_M, HIGHEST_M, Sighting, away_from_outline, edge_pixels, table_span

OUTWARD_PX = spec.EDGE_PX  #: the footprint's rays go through edge pixels moved outward by half a pixel (EDGE_PX's rule)
HALF_MM = 0.0005  #: a height is halved down to this (tops are told in mm)
OPEN_PX = 1  #: before the top is read an outline is opened with a 3 x 3 square: spikes a pixel wide are no top
MIN_POINTS = spec.MIN_POINTS  #: fewest points a fit is made from


@dataclass
class Footprint:
    center: np.ndarray
    length: float
    width: float
    heading: float  #: of the long side (degrees)
    round: bool
    fits: dict = field(default_factory=dict)  #: 'box' and 'circle': mean distance (m) of the outline to each model


@dataclass
class SolidFit:
    """Result of a several-camera measurement of one object."""

    views: list[str]
    top: float | None = None
    bottom: float | None = None
    center: tuple[float, float, float] | None = None
    size: tuple[float, float, float] | None = None  #: length >= width, height
    yaw: float | None = None  #: of the long side, degrees in [-90, 90)
    round: bool = False
    #: how far its middle may be off: a pixel's step at it together with shape_mm (hypot).  It does not know of a part that every
    #: camera has hidden
    err_mm: float | None = None
    #: how far an edge ray passes outside the upright body the outlines allow (a bottle's shoulder, a bowl's rim, a mug's handle):
    #: the object may reach that far past its footprint.  Not an uncertainty of its place: what avoids it grows by it, and shrinks
    #: only by the place's own error
    shape_mm: float = 0.0
    explained: dict[str, float] = field(default_factory=dict)  #: share of each outline's edge rays that meet the other cones
    tops: dict[str, float] = field(default_factory=dict)  #: the least top each camera's rays allow
    top_from: str = ""  #: the camera whose top was taken (the highest of them)
    top_err_mm: float | None = None  #: what a pixel is worth as a height at its top (_top_error)
    top_most: float | None = None  #: the highest top the outlines allow
    #: the highest its top may be, for what must pass over it: the top when every view is whole; else the highest point above its
    #: footprint (grown by err_mm) that the outlines allow
    top_clear: float | None = None
    bottom_range: tuple[float, float] | None = None  #: the lowest and highest bottom the outlines allow
    edge_mm: float | None = None  #: how well its edges are known when its guessed height is right (one camera; else err_mm)
    footprint_from: str = ""  #: the camera whose points gave the footprint ('': all)
    surface: np.ndarray | None = None  #: points the footprint was read from
    fits: dict[str, float] = field(default_factory=dict)  #: footprint 'box' / 'circle' residuals (m)
    single: bool = False
    guessed: bool = False  #: one camera and no known height
    heights: tuple[float, float] | None = None  #: one camera: the two priors' heights (m)
    notes: list[str] = field(default_factory=list)

    ok = property(lambda self: self.center is not None)  #: measured: it has a place
    #: the yaw, normalised to (-90, 90], at which a top-down grasp closes over the narrow side
    grip_yaw = property(lambda self: None if self.yaw is None else _quarter_turned(self.yaw))

    def gives_up(self, why: str) -> "SolidFit":
        """This (unfinished) fit with ``why`` noted last, the reason it is not ok."""
        self.notes.append(why)
        return self


def _quarter_turned(yaw: float) -> float:
    """``yaw`` + 90 degrees, folded back into (-90, 90] (as long as yaw was in [-90, 90))."""
    across = yaw + 90.0
    return across - 180.0 if not across <= 90.0 else across


# -- footprints: box or circle, whichever fits better ---------------------------------------------------
BOUNDARY_POINTS = 240  #: points along a footprint's perimeter the two models are compared at


def _boundary(points: np.ndarray) -> np.ndarray:
    """Points evenly along the convex hull's perimeter."""
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2).astype(float)
    if len(hull) < 3:
        return hull
    ring = np.vstack([hull, hull[:1]])
    lengths = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    where = np.linspace(0.0, lengths.sum(), BOUNDARY_POINTS, endpoint=False)
    edge = np.searchsorted(np.cumsum(lengths), where, side="right")
    edge = np.minimum(edge, len(lengths) - 1)
    before = np.concatenate([[0.0], np.cumsum(lengths)])[edge]
    share = (where - before) / np.maximum(lengths[edge], 1e-12)
    return ring[edge] + share[:, None] * (ring[edge + 1] - ring[edge])


def shape_fits(points: np.ndarray) -> tuple[tuple, tuple, dict]:
    """(smallest rectangle, smallest enclosing circle, {'box': residual, 'circle': residual}): each residual is the mean
    distance of the hull's perimeter to that model's outline (both models contain the hull)."""
    points = np.asarray(points, np.float32)
    rect = cv2.minAreaRect(points)
    (cx, cy), radius = cv2.minEnclosingCircle(points)
    edge = _boundary(points)
    turn = math.radians(rect[2])
    cos, sin = math.cos(turn), math.sin(turn)
    local = (edge - np.asarray(rect[0], float)) @ np.array([[cos, sin], [-sin, cos]]).T
    half = 0.5 * np.asarray(rect[1], float)
    box = np.minimum(half[0] - np.abs(local[:, 0]), half[1] - np.abs(local[:, 1]))
    circle = radius - np.linalg.norm(edge - np.array([cx, cy]), axis=1)
    fits = {"box": float(np.abs(box).mean()), "circle": float(np.abs(circle).mean())}
    return rect, ((cx, cy), radius), fits


def fit_footprint(points: np.ndarray) -> Footprint:
    """The footprint of xy points: a rectangle, or a circle when that fits the outline better (a tie is a rectangle)."""
    points = np.asarray(points, np.float32)
    rect, (middle, radius), fits = shape_fits(points)
    center, (w, h), angle = rect
    length, width, heading = (w, h, angle) if w >= h else (h, w, angle + 90.0)
    heading = float((heading + 90.0) % 180.0 - 90.0)
    if fits["circle"] < fits["box"]:
        return Footprint(np.array(middle), 2.0 * radius, 2.0 * radius, heading, True, fits)
    return Footprint(np.array(center), float(length), float(width), heading, False, fits)


def _position_error(sightings: list[Sighting], point: np.ndarray, used: list[int]) -> float:
    """Error (mm): the two finest cameras' pixel sizes over the sine of the angle between them (no limits)."""
    ranked = sorted((sightings[i].mm_per_pixel(point), i) for i in used)
    if len(ranked) < 2:
        return float("nan")
    widest = _widest_angle([_toward(point, sightings[i]) for _, i in ranked])
    pixel = _rms(ranked[0][0], ranked[1][0])
    return float(pixel / max(math.sin(math.radians(widest)), 1e-9))


def _toward(point: np.ndarray, sighting: Sighting) -> np.ndarray:
    """The unit direction from the sighting's camera to ``point``."""
    way = point - sighting.camera.position
    return way / np.linalg.norm(way)


def _widest_angle(looks: list[np.ndarray]) -> float:
    """Degrees between the first unit direction and the one most across it of the rest (a line's two ways counting as one)."""
    return max(0.0, *(math.degrees(math.acos(min(1.0, abs(float(looks[0] @ other))))) for other in looks[1:]))


def _rms(first: float, second: float) -> float:
    return math.sqrt(first ** 2 + second ** 2) / math.sqrt(2.0)


# -- several cameras -----------------------------------------------------------------------------------
def main_piece(mask: np.ndarray, blind: np.ndarray) -> np.ndarray:
    """The largest piece of an outline (pieces with only the robot between them are one): a smaller one may be something else."""
    count, pieces = cv2.connectedComponents((mask | blind).astype(np.uint8), connectivity=8)
    areas = np.bincount(pieces[mask], minlength=count) if mask.any() else np.zeros(1)
    return mask & (pieces == int(np.argmax(areas)))


def _opened(mask: np.ndarray) -> np.ndarray:
    """The outline opened with a (2 OPEN_PX + 1) square (an outline nowhere that wide stays as it is)."""
    out = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * OPEN_PX + 1,) * 2, np.uint8)) > 0
    return out if out.any() else mask


@dataclass
class _View:
    """One outline's cone, the other outlines' cones, and the rays through its edge."""

    sighting: Sighting
    cone: Cone
    others: Cone
    ways: np.ndarray  #: through the outline's edge
    top_ways: np.ndarray  #: through the opened outline's edge pixels themselves: these rays surely meet the object

    @property
    def start(self) -> np.ndarray:
        return self.sighting.camera.position

    def steps(self, at: np.ndarray) -> tuple[float, float]:
        """what a pixel is worth at ``at``: (as a height, as a shift on a level plane)."""
        way = at - self.start
        distance = float(np.linalg.norm(way))
        way = way / max(distance, 1e-12)
        focal = self.sighting.camera.focal
        return spec.height_step(distance, focal, way), spec.plane_step(distance, focal, way)


def _edge_rays(sighting: Sighting, mask: np.ndarray, outward: float) -> np.ndarray:
    pixels = edge_pixels(mask & ~sighting.blind)
    if not len(pixels):
        return np.zeros((0, 3))
    columns, rows = pixels.T.astype(int)
    return sighting.camera.rays(pixels + outward * away_from_outline(mask, columns, rows))


def _views(sightings: list[Sighting]) -> list[_View]:
    cones = [Cone.of(s) for s in sightings]
    return [_View(s, cone, together([c for c in cones if c is not cone]), _edge_rays(s, s.mask, OUTWARD_PX), _edge_rays(s, _opened(main_piece(s.mask, s.blind)), 0.0))
            for s, cone in zip(sightings, cones)]


def _explained(views: list[_View], low: float, high: float) -> dict[str, float]:
    """camera -> share of its edge rays that meet the other cones between two heights."""
    return {v.sighting.cam: float(through(v.start, v.ways, v.others, low, high)[2].mean()) if len(v.ways) else 0.0 for v in views}


def _tops(views: list[_View], support: float, high: float) -> dict[str, float]:
    """camera -> the least height the object's top can have: it meets every edge pixel's ray inside the other cones, so it reaches
    at least up to the lowest point of the ray that stays highest.  Its edge lies on average half a pixel beyond these pixels
    (OUTWARD_PX), so that much height is added there."""
    out = {}
    for view in views:
        near, far, met = through(view.start, view.top_ways, view.others, support, high)
        if np.count_nonzero(met) >= MIN_POINTS:
            lowest = np.where(view.top_ways[:, 2] > 0, near, far)
            points = view.start + view.top_ways[met] * lowest[met, None]
            highest = points[int(np.argmax(points[:, 2]))]
            out[view.sighting.cam] = float(highest[2] + OUTWARD_PX * view.steps(highest)[0])
    return out


def _highest_bottom(views: list[_View], support: float, high: float) -> float:
    """The greatest height the object's bottom can have: it reaches down to the highest point of every edge ray's part inside the
    other cones, so at least to the lowest of these."""
    out = high
    for view in views:
        near, far, met = through(view.start, view.top_ways, view.others, support, high)
        if np.count_nonzero(met) >= MIN_POINTS:
            highest = np.where(view.top_ways[:, 2] > 0, far, near)
            out = min(out, float((view.start[2] + view.top_ways[met, 2] * highest[met]).min()))
    return out


def _base(views: list[_View], bottom: float, top: float) -> float:
    """Where the upright body begins: at the bottom, unless that body misses most of the rays that meet one reaching down only as
    far as the outlines show for sure (nothing measured is under the object: it is held, or stands on something)."""
    cone = together([v.cone for v in views])
    lows = (bottom, min(top, max(bottom, _highest_bottom(views, bottom - BELOW_M, top))))
    met = [sum(int(np.count_nonzero(through(v.start, v.ways, together([v.others, cone.upright(z, top)]), bottom - BELOW_M, top)[2]))
               for v in views) for z in lows]
    return lows[int(met[0] < spec.MAJORITY * met[1])]


def _upright(views: list[_View], bottom: float, top: float) -> Cone:
    """The upright body between ``_base`` and top."""
    return together([v.cone for v in views]).upright(_base(views, bottom, top), top)


def _tallest(views: list[_View], cone: Cone, bottom: float, least: float, high: float) -> float:
    """The greatest top an upright body can have: the higher it is, the smaller the outlines let it be, until it misses an edge ray
    that it meets with the least top (all but one, as in ``_support``).  Told when the robot or a picture's edge hides part of an
    outline: the least top is then only what the part still seen proves.  The body begins where ``_upright``'s does: one reaching
    down to a table the object does not stand on would hold rays below it and rise to ``high``."""
    base = _base(views, bottom, least)

    def met(top: float) -> np.ndarray:
        body = cone.upright(base, top)
        return np.array([np.count_nonzero(through(v.start, v.ways, body, base - BELOW_M, top)[2]) for v in views])

    enough = met(least) - 1
    while high - least > HALF_MM:
        middle = 0.5 * (least + high)
        least, high = (middle, high) if (met(middle) >= enough).all() else (least, middle)
    return least


def _surface(views: list[_View], bottom: float, top: float) -> tuple[str, np.ndarray, float]:
    """Where the edge rays first meet the cones below the top, for the camera that sees the whole object with the least
    horizontal uncertainty (a pixel's step on a level plane at it); else ('', those of every camera).

    Of a ray that meets an upright body (the points whose whole column from bottom to top lies in every cone) the point where it
    meets that one is taken: the cones alone reach towards the cameras.  Other rays show a part an upright body cannot have; of
    those the point nearest that body is taken, and how far outside it the farthest of them is, is how far the footprint may be
    off (the third value)."""
    found, upright = [], _upright(views, bottom, top)
    for view in views:
        near, far, met = through(view.start, view.ways, view.others, bottom - BELOW_M, top)
        column, _, stands = through(view.start, view.ways, together([view.others, upright]), bottom - BELOW_M, top)
        rest = met & ~stands
        near = np.where(stands, column, near)
        near[rest] = nearest(view.start, view.ways[rest], upright, near[rest], far[rest])
        outside = view.start + view.ways[rest] * near[rest, None]
        off = max(0.0, float((outside @ upright.normals.T - upright.offsets).max(initial=0.0)))
        found.append((view, view.start + view.ways[met] * near[met, None], off))
    points = np.concatenate([p for _, p, _ in found])
    if not len(points):
        return "", points, 0.0
    middle = np.median(points, axis=0)
    fit = [(v.steps(middle)[1], v.sighting.cam, p, off) for v, p, off in found if len(p) >= MIN_POINTS and v.sighting.whole]
    return min(fit, key=lambda f: f[:2])[1:] if fit else ("", points, max(off for *_, off in found))


def _support(views: list[_View], floor: float, middle: np.ndarray, supports: Callable | None) -> float:
    """What the object stands on: the highest remembered top under it from which up the cones explain the worst outline as well
    as from the floor up (within one ray), else the floor."""
    nearly = 1.0 / max(1, min((len(v.ways) for v in views if len(v.ways)), default=1))
    high = floor + HIGHEST_M
    from_floor = min(_explained(views, floor - BELOW_M, high).values())
    for z in sorted(supports(middle[:2]) if supports is not None else [], reverse=True):
        if z > floor and min(_explained(views, z - BELOW_M, high).values()) >= from_floor - nearly:
            return float(z)
    return floor


def measure_solid(sightings: list[Sighting], floor: float = TABLE.height, *, supports: Callable | None = None) -> SolidFit:
    """Fit one object to its outlines from at least two cameras.  ``supports(xy)``: the tops (z) of remembered objects under xy."""
    # an outline that reaches all four edges of its picture bounds the object on no side: it is not a view of it
    filling = [s.cam for s in sightings if s.mask[0].any() and s.mask[-1].any() and s.mask[:, 0].any() and s.mask[:, -1].any()]
    sightings = [s for s in sightings if s.cam not in filling]
    out = SolidFit(views=[s.cam for s in sightings])
    out.notes += [f"the outline in {cam} reaches every edge of the picture: not used" for cam in filling]
    if len(sightings) < 2:
        return out.gives_up("needs two cameras")
    views, high = [v for v in _views(sightings) if len(v.ways)], floor + HIGHEST_M
    if len(views) < 2:
        return out.gives_up("only one camera shows any of its edge")
    out.explained = {cam: round(share, 3) for cam, share in _explained(views, floor - BELOW_M, high).items()}
    points = _surface(views, floor, high)[1]
    if len(points) < MIN_POINTS:
        return out.gives_up("above the table, the outlines' viewing cones have nothing in common")
    support = _support(views, floor, np.median(points, axis=0), supports)
    tops = _tops(views, support - BELOW_M, high)
    if not tops:
        return out.gives_up("no single point lies inside every outline")
    out.tops = {cam: round(z, 4) for cam, z in tops.items()}
    out.top_from = max(tops, key=lambda cam: (tops[cam], cam))
    # an object is at least a pixel's height equivalent tall, at the camera that tells heights best
    least = min(v.steps(np.median(points, axis=0))[0] for v in views)
    out.bottom, out.top = support, max(tops[out.top_from], support + least)
    wider = out.top
    if not all(v.sighting.whole for v in views):
        # with the outlines a pixel wider it would be so much higher: what a pixel is worth as a height here
        least = out.top
        out.top, wider = (_tallest(views, together([Cone.of(v.sighting, px) for v in views]), support, least, high)
                          for px in (BOUND_PX, 2.0 * BOUND_PX))
        if out.top >= high - 2.0 * HALF_MM:  # nothing seen bounds it from above: what is proven stays, and the rest is its error
            out.top, wider = least, high
            out.notes.append("the views left do not bound its top from above (part of it is hidden): measure from another direction")
    out.explained = {cam: round(share, 3) for cam, share in _explained(views, support - BELOW_M, high).items()}
    out.footprint_from, out.surface, off = _surface(views, support, out.top)
    if len(out.surface) < MIN_POINTS:
        return out.gives_up("no single point lies inside every outline")
    foot = fit_footprint(out.surface[:, :2])
    height = out.top - out.bottom
    out.center = (float(foot.center[0]), float(foot.center[1]), float(out.bottom + height / 2.0))
    out.size = (foot.length, foot.width, height)
    out.yaw, out.round, out.fits = foot.heading, foot.round, dict(foot.fits)
    used = [i for i, s in enumerate(sightings) if out.explained.get(s.cam, 0.0) > spec.MAJORITY]
    error = _position_error(sightings, np.array(out.center), used if len(used) >= 2 else list(range(len(sightings))))
    if not math.isfinite(error):
        out.center = None
        return out.gives_up("the cameras look along one line: no place can be told")
    out.shape_mm = 1000.0 * off
    out.err_mm = math.hypot(error, 1000.0 * off)
    out.top_err_mm = _top_error(views, np.array([*out.center[:2], out.top]), out.top_from)
    # and no less than how far it was raised above what the outlines prove
    out.top_err_mm = max(out.top_err_mm, 1000.0 * (wider - out.top), 1000.0 * (out.top - max(tops.values())))
    _bounds(out, views, floor, high)
    return out


def _top_error(views: list[_View], at: np.ndarray, top_from: str) -> float:
    """What a pixel is worth as a height at the top (mm).  The top lies on an edge ray of the camera that gave it, where the ray
    meets another camera's cone: a pixel of that one moves it by its height step, a pixel of the first moves the ray by its level
    step, which that cone's slope (height over level step) turns into height.  Of the first camera's own height step and that, the
    less: a wrist looking straight down at it (look_down_at) tells no height itself, its pixel is worth metres there."""
    steps = {v.sighting.cam: v.steps(at) for v in views}
    height, level = steps[top_from]
    across = [math.hypot(h, level * h / p) for cam, (h, p) in steps.items() if cam != top_from]
    return 1000.0 * min([height, *across])


def _clear_top(out: SolidFit, views: list[_View], high: float) -> float:
    """SolidFit.top_clear.  An upright body under a narrower part on top (a bottle's neck) stops at the shoulder when a view is
    cut, so the top may be higher: as high as the outlines allow (a cut outline bounds nothing past its cut) over its footprint,
    grown by err_mm (which holds shape_mm).  Not lower: where the robot hides whole columns of the picture something as thin as a
    pixel may rise behind them, and only another view tells it is not there."""
    if all(v.sighting.whole for v in views):
        return out.top
    cone = together([v.cone for v in views])
    turn, grow = math.radians(out.yaw), out.err_mm / 1000.0
    along, across = np.array([math.cos(turn), math.sin(turn)]), np.array([-math.sin(turn), math.cos(turn)])
    length, width = out.size[0] / 2.0 + grow, (out.size[0] if out.round else out.size[1]) / 2.0 + grow
    middle = np.asarray(out.center[:2], float)
    around = np.array([middle + a * length * along + b * width * across for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return max(out.top, highest_point(cone, around, out.top, high))


def _bounds(out: SolidFit, views: list[_View], floor: float, high: float) -> None:
    """The tops and bottoms the outlines allow.  They bound an object from outside, so the ranges are wide: told in centimetres."""
    cone = together([v.cone for v in views])
    (x0, x1), (y0, y1) = table_span([v.sighting for v in views])
    table = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)
    out.top_most = max(out.top, highest_point(cone, table, out.top, high))
    pixel = out.top_err_mm
    out.top_clear = _clear_top(out, views, high)
    if out.top_clear > out.top:
        hidden = ", ".join(v.sighting.cam for v in views if not v.sighting.whole)
        out.notes.append(f"part of it is hidden ({hidden}): its top may be as high as {out.top_clear:.3f} (what passes over it keeps clear "
                         f"of that); move what hides it, or the hand, and measure again")
    lowest = lowest_point(cone, table, floor, out.top)
    out.bottom_range = (lowest, max(lowest, _highest_bottom(views, floor - BELOW_M, high)))
    out.notes.append(f"top: at least {max(out.tops.values()):.3f} ±{out.top_err_mm:.0f}mm, up to about {out.top_most:.2f}; bottom {out.bottom:.3f} "
                     f"({lowest:.2f} to {out.bottom_range[1]:.2f}); another direction narrows both")
    if lowest > out.bottom + max(BELOW_M, pixel / 1000.0):
        out.notes.append("nothing measured lies at its lowest possible bottom: it stands on something not measured, or is held")
