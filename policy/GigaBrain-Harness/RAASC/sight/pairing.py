"""Pairing: looking for the object of one outline among the outlines of the other cameras.

Two kinds of request give candidates: the words that found the first outline, and clicks at points spaced half the object's width apart on the ray through that outline's middle, rising from the table.
Each is scored by how well the two outlines' cones explain each other (fit, the harmonic mean of the two shares); a candidate needs
a fit of at least one half.  The best fit wins; those within its binomial standard error tie.  Of tied ones an outline goes
before its own parts, then those of the object's colour (no farther from the nearest one than its own pixels differ), then the one in
front (within a pixel's depth step), then the nearest in colour (CIE76).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from ..core import spec
from ..core.scene_facts import TABLE
from .openspace import HIGHEST_M, Sighting, table_span
from .outline_checks import Matcher

LEAST_PIXELS = spec.MIN_POINTS  #: outlines (and pieces of one) with fewer pixels than a fit needs are specks
LARGEST_M = spec.ARM_SPAN_M  #: an outline wider than ARM_SPAN_M on the table plane is background (the table, a mat)
ON_ROBOT = spec.ON_ROBOT  #: outlines mostly on the robot are not the object
LEAST_FIT = spec.MAJORITY  #: a candidate's fit is at least one half
SAME_OVERLAP = spec.SAME_OUTLINE_IOU  #: two candidates are one outline above this IoU
CLICK_STEP = 0.5  #: clicks along the first outline's middle ray are so much of its width apart
CLICK_APART_PX = 6  #: clicks closer than this to an earlier one are the same click
INNER_PX = math.ceil(2 * spec.EDGE_PX)  #: an edge pixel mixes the object's colour with the background's: colour from the pixels inside


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union (of boolean masks)."""
    shared = np.count_nonzero(a & b)
    union = shared and np.count_nonzero(a) + np.count_nonzero(b) - shared  # 0 when they have nothing in common
    return shared / float(union) if union else 0.0


def without_specks(mask: np.ndarray) -> np.ndarray:
    """The outline without pieces smaller than LEAST_PIXELS (the largest piece stays when all are)."""
    mask = np.asarray(mask, bool)
    found = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)  # count, pieces' labels, their stats, centres
    return mask if found[0] <= 2 else np.take(_keep_table(found[2][1:, cv2.CC_STAT_AREA]), found[1])


def _keep_table(areas: np.ndarray) -> np.ndarray:
    """Per piece label (0 is the background): whether the piece stays, being no speck, or the largest when all are specks."""
    kept = np.zeros(len(areas) + 1, bool)
    kept[1:] = areas >= LEAST_PIXELS
    kept[1 + int(np.argmax(areas))] |= not kept.any()
    return kept


def least_extent(camera, mask: np.ndarray, floor: float = TABLE.height, table=None) -> float:
    """The outline's width on the table plane: the shorter side of the smallest rectangle around its edge pixels' rays where
    they meet the table top (an upright object stretches along the view there, hardly across it).  ``table`` is not used."""
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    edge = np.concatenate([c.reshape(-1, 2) for c in contours]).astype(float)
    edge = edge[np.linspace(0, len(edge) - 1, min(len(edge), 400)).astype(int)]
    flat = camera.on_plane(edge, floor)
    flat = flat[np.isfinite(flat).all(axis=1)]
    if len(flat) < 3:
        return 0.0
    _, sides, _ = cv2.minAreaRect(flat[:, :2].astype(np.float32))
    return float(min(sides))


def is_background(camera, mask: np.ndarray, floor: float = TABLE.height, table=None) -> bool:
    return least_extent(camera, mask, floor, table) > LARGEST_M


def deepest_pixel(mask: np.ndarray) -> tuple[float, float, float] | None:
    """(x, y, depth in pixels) of the point farthest from the outline's border; ties (within half a pixel) go to the one closest to the centre of its bounding rectangle."""
    mask = np.asarray(mask, np.uint8)
    if not mask.any():
        return None
    depth = _depth_inside(mask)
    deepest = depth.max()
    candidates = np.argwhere(depth >= deepest - 0.5)  # (row, column), in reading order
    middle = [_midway(v) for v in np.nonzero(mask)]
    row, column = candidates[_closest(candidates, middle)]
    return float(column), float(row), float(deepest)


def _depth_inside(mask: np.ndarray) -> np.ndarray:
    """Per pixel, the L2 distance (3 x 3 approximation) to the nearest background pixel; outside the picture counts as background."""
    framed = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)
    return framed[1:-1, 1:-1]


def _midway(values: np.ndarray) -> float:
    return (values.min() + values.max()) / 2.0


def _closest(cells: np.ndarray, middle) -> int:
    """Index of the (row, column) cell nearest ``middle`` (the first on a tie)."""
    return int(np.argmin((cells[:, 1] - middle[1]) ** 2 + (cells[:, 0] - middle[0]) ** 2))


def points_over_table(camera, pixel, deep: float, floor: float = TABLE.height) -> list[np.ndarray]:
    """Points of a pixel's ray from the table up to below HIGHEST_M, low to high.  They are half the outline's width apart
    (``deep`` pixels there), so one lies in the middle half of an object as deep as it is wide, wherever it is."""
    start, way = camera.ray(pixel)
    if way[2] >= -1e-6:
        return []
    distance, nearest = (floor - start[2]) / way[2], max((floor + HIGHEST_M - start[2]) / way[2], spec.CAMERA_NEAR_M)
    out = []
    while distance > nearest:
        out.append(start + distance * way)
        distance -= 2.0 * CLICK_STEP * max(deep, spec.EDGE_PX) * spec.pixel_size(distance, camera.focal)
    return out


def _inner(mask: np.ndarray) -> np.ndarray:
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2 * INNER_PX + 1,) * 2, np.uint8)) > 0
    return inner if inner.any() else mask


def typical_colour(lab: np.ndarray, mask: np.ndarray, robot: np.ndarray | None = None) -> np.ndarray | None:
    """Per-channel median, in OpenCV's 8-bit Lab, over the outline's pixels away from its border (over all of them when none are), robot pixels excluded, returning None if nothing is left."""
    chosen = _inner(_without(np.asarray(mask, bool), robot))
    return np.median(lab[chosen].astype(float), axis=0) if chosen.any() else None


def _without(mask, robot):
    return mask if robot is None else mask & ~robot


def colour_spread(lab: np.ndarray, mask: np.ndarray, colour: np.ndarray | None) -> float:
    """How far (Delta E*ab, the median) an outline's inner pixels are from its typical colour."""
    chosen = _inner(mask)
    if colour is None or not chosen.any():
        return 0.0
    off = (lab[chosen].astype(float) - colour) * np.array([100.0 / 255.0, 1.0, 1.0])
    return float(np.median(np.linalg.norm(off, axis=1)))


def colour_distance(a, b) -> float:
    """CIE76 Delta E*ab between two Lab colours in OpenCV's 8-bit encoding, whose L runs to 255 instead of 100.  Either colour missing gives NaN."""
    if a is not None and b is not None:
        light, red, blue = np.subtract(np.asarray(a, float), np.asarray(b, float))
        return float(math.sqrt(_squared_sum(light * 100.0 / 255.0, red, blue)))
    return math.nan


@dataclass(eq=False)
class Contender:
    """A candidate: some other camera's outline, possibly of the same object, with its scores."""

    cam: str
    mask: np.ndarray
    score: float  #: the segmenter's
    how: str  #: 'words' or 'click (x, y)'
    inside: float = 0.0  #: see outline_checks.Match
    seen: float = 0.0
    cover: float = 0.0
    depth: float = math.nan
    colour_gap: float = math.nan
    rays: int = 0  #: judged rays behind the fit (the fewer of the two outlines')
    depth_step: float = math.nan  #: how far a pixel of this camera moves the depth along the first camera's middle ray
    colour_spread: float = 0.0  #: how much its own pixels differ from its typical colour

    @property
    def fit(self) -> float:
        """The harmonic mean of inside and cover (0 when they add up to none)."""
        return _harmonic(self.inside, self.cover)

    @property
    def spread(self) -> float:
        """D  the fit's binomial standard error sqrt(f (1 - f) / n)."""
        share, count = self.fit, self.rays
        return math.inf if not count else math.sqrt(share * (1.0 - share) / count)

    #: fits well enough, over enough rays
    usable = property(lambda self: self.fit >= LEAST_FIT and self.rays >= spec.MIN_RAYS)

    def describe(self) -> str:
        return (f"{self.cam} {self.how}: depth {self.depth:.3f}, colour gap {self.colour_gap:.0f}, "
                f"fit {self.fit:.2f} (inside {self.inside:.2f}, cover {self.cover:.2f}, {self.rays} rays)")


def _harmonic(first: float, second: float) -> float:
    total = first + second
    if not total > 0:
        return 0.0
    return 2.0 * first * second / total


def ranked(found: list[Contender]) -> list[Contender]:
    """The usable candidates, the chosen one first: the best fit; within its standard error they tie.  Of tied ones the whole goes
    before its parts when it fits no worse (else the part before it), the object's colour (as near as the nearest, within how much that one's own pixels differ) before another, then
    the one in front (within its pixel's depth step) and the nearest in colour; the rest by fit."""
    usable = sorted((c for c in found if c.usable), key=lambda c: -c.fit)
    if not usable:
        return []
    best = usable[0]
    leaders = [c for c in usable if c.fit >= best.fit - best.spread]
    # of a whole and its part the better fit stays, the whole on a tie: a whole that fits worse may hold a neighbour of the object's colour
    leaders = [c for c in leaders if not any(_part_of(c, other) and other.fit >= c.fit or _part_of(other, c) and other.fit > c.fit
                                             for other in leaders)]
    known = [c for c in leaders if math.isfinite(c.colour_gap)]
    if known:
        nearest = min(known, key=lambda c: c.colour_gap)
        leaders = [c for c in known if c.colour_gap <= nearest.colour_gap + nearest.colour_spread]
    depths = [c.depth for c in leaders if math.isfinite(c.depth)]
    if depths:
        front = min(depths)
        leaders = [c for c in leaders if not c.depth > front + (c.depth_step if math.isfinite(c.depth_step) else 0.0)]
    chosen = min(leaders, key=lambda c: (c.colour_gap if math.isfinite(c.colour_gap) else math.inf, -c.fit))
    return [chosen] + [c for c in usable if c is not chosen]


def _part_of(part: Contender, whole: Contender) -> bool:
    """Most of ``part`` lies in the larger ``whole``."""
    area = np.count_nonzero(part.mask)
    return area < np.count_nonzero(whole.mask) and np.count_nonzero(part.mask & whole.mask) > spec.MAJORITY * area


def best_contender(found: list[Contender]) -> Contender | None:
    order = ranked(found)
    return order[0] if order else None


class Pairing:
    """Searches the remaining pictures for the object that one outline shows.

    ``segment(view, **prompt)`` is the segmenter call, prompted with text= or points=.  A view supplies ``cam``, ``camera``,
    ``lab`` (its image converted to Lab) and ``blind``, the mask of pixels that block the view of anything behind them.
    """

    def __init__(self, segment: Callable, first: Sighting, colour: np.ndarray | None, *, text: str | None = None,
                 floor: float = TABLE.height, text_min_score: float = 0.0, most: int | None = 8):
        self.segment, self.first, self.colour, self.text, self.floor = segment, first, colour, text, floor
        self.text_min_score, self.most = text_min_score, most
        middle = deepest_pixel(first.mask)
        self.way = None if middle is None else first.camera.ray(middle[:2])[1]
        self.clicks = [] if middle is None else points_over_table(first.camera, middle[:2], middle[2], floor)
        self.tried: dict[str, list[Contender]] = {}

    def _admit(self, view, matcher: Matcher, segments, how: str, found: list[Contender]) -> None:
        blind = view.blind
        for segment in segments:
            mask = without_specks(segment.mask)
            area = int(np.count_nonzero(mask))
            if area < LEAST_PIXELS or np.count_nonzero(mask & blind) > ON_ROBOT * area:
                continue
            if is_background(view.camera, mask, self.floor, table_span([self.first])):
                continue
            if any(overlap(mask, c.mask) > SAME_OVERLAP for c in found):
                continue
            match = matcher.match(mask)
            free = mask & ~blind
            colour = typical_colour(view.lab, free)
            gap = colour_distance(self.colour, colour)
            step = math.nan
            if self.way is not None and math.isfinite(match.depth):
                point = self.first.camera.position + self.way * match.depth
                step = spec.ray_step(self.way, point - view.camera.position, view.camera.focal)
            found.append(Contender(view.cam, mask, float(segment.score), how, match.inside, match.seen, match.cover, match.depth, gap,
                                   min(match.rays_inside, match.rays_cover), step, colour_spread(view.lab, free, colour)))

    def find_in(self, view, *, text_found=None, clicks=()) -> Contender | None:
        """Best candidate of ``view`` for the object (None if no candidate is usable).

        ``text_found`` is the segmenter's reply to the words for this view if it was already
        requested; ``clicks`` are world points tried before this pairing's own.  Every
        click is tried (no early stop); a click inside a candidate already found is that candidate.
        """
        self.tried[view.cam] = found = []
        matcher = Matcher(self.first, Sighting(view.cam, view.camera, np.zeros_like(view.blind), view.blind), self.floor)
        if self.text:
            words = self.segment(view, text=self.text, min_score=self.text_min_score, max_masks=self.most) if text_found is None else text_found
            self._admit(view, matcher, words, "words", found)
        for x, y in _new_clicks(view, (*clicks, *self.clicks), found):
            self._admit(view, matcher, self.segment(view, points=[(x, y)]), f"click ({x:.0f}, {y:.0f})", found)
        return best_contender(found)

    def note(self, cam: str) -> str | None:
        """M  the chosen candidate's fit and the next one's."""
        order = ranked(self.tried.get(cam, []))
        if not order:
            return None
        rest = [c for c in self.tried.get(cam, []) if c is not order[0]]
        second = max((c.fit for c in rest), default=None)
        return f"{cam}: fit {order[0].fit:.2f}" + ("" if second is None else f" (next {second:.2f})")


def _new_clicks(view, points, found: list[Contender]):
    """The pixels of world ``points`` worth a click in ``view``, as the search goes on: shown, not on what hides the scene, not
    near a click before, not inside a candidate found so far (``found`` grows between them)."""
    done: list[tuple[float, float]] = []
    for point in points:
        pixel = view.camera.pixel(point)
        if pixel is not None:
            x, y = pixel
            column, row = (int(min(max(round(v), 0), size - 1)) for v, size in ((x, view.camera.width), (y, view.camera.height)))
            near = any(abs(x - a) + abs(y - b) < CLICK_APART_PX for a, b in done)
            if not (view.blind[row, column] or near or any(c.mask[row, column] for c in found)):
                done.append((x, y))
                yield x, y


def _squared_sum(first, second, third):
    return first ** 2 + second ** 2 + third ** 2
