"""Which points in space are still possible for an object, given its outlines in several cameras.

A point can belong to the object only if every camera that can judge it shows it inside the outline; a camera cannot judge what
lies outside its picture, behind it, or behind the robot.  Probing happens along rays cast through the edge pixels of each outline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..core import spec
from ..core.scene_facts import TABLE
from .cameras import PinholeCamera

EDGE_PX = spec.EDGE_PX  #: an outline is trusted to half a pixel
ROBOT_PAD_PX = spec.ROBOT_PAD_PX  #: pixels around the robot that rule nothing out: one
FINER = 2  #: outlines are looked up on a grid so much finer than the picture
HIGHEST_M = spec.HIGHEST_M  #: highest top searched for above the floor: the head camera's height less CAMERA_NEAR_M, 0.523 m
BELOW_M = spec.BELOW_M  #: space allowed below the floor: a head pixel's height equivalent at its coarsest, 4.9 mm
NEAR_M = spec.CAMERA_NEAR_M  #: a camera does not judge points nearer than this in front of it

OUTSIDE, INSIDE, UNSEEN = 0, 1, 2


def _square(reach: int) -> np.ndarray:
    return np.ones((2 * reach + 1,) * 2, np.uint8)


def _finer(image: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(image, FINER, axis=0), FINER, axis=1)


def _grown(mask, reach: int):
    """The mask dilated by a square ``reach`` pixels each way."""
    kernel = _square(reach)
    return cv2.dilate(np.asarray(mask, np.uint8), kernel) > 0


def borders(mask: np.ndarray) -> tuple[np.ndarray, ...]:
    """The picture's first and last row, then its first and last column."""
    return mask[0], mask[-1], mask[:, 0], mask[:, -1]


@dataclass
class Sighting:
    """One camera's outline of the object; ``robot``: pixels that hide what is behind them; ``table``: its extent in x and y."""

    cam: str
    camera: PinholeCamera
    mask: np.ndarray
    robot: np.ndarray | None = None
    table: tuple | None = None

    def __post_init__(self) -> None:
        self.mask = np.asarray(self.mask, bool)
        outline, reach = _finer(self.mask.astype(np.uint8)), int(round(EDGE_PX * FINER))
        if reach:
            outline = cv2.dilate(outline, _square(reach))
        self.codes = np.where(outline > 0, INSIDE, OUTSIDE).astype(np.uint8)
        self.blind = np.zeros(self.mask.shape, bool)
        if self.robot is not None and np.any(self.robot):
            self.blind = _grown(self.robot, ROBOT_PAD_PX)
            self.codes[_finer(self.blind)] = UNSEEN

    def judge(self, points: np.ndarray) -> np.ndarray:
        """Per world point (N, 3), one code: INSIDE, OUTSIDE or UNSEEN."""
        cam = self.camera
        local = (points - cam.pose[:3, 3]) @ cam.pose[:3, :3]
        depth = -local[:, 2]
        shown = depth > NEAR_M
        divisor, cells = np.where(shown, depth, 1.0), []  # cells of 1 / FINER pixel: x with the columns, y against the rows
        for along, focal, centre, count in ((0, cam.focal, cam.cx, cam.width), (1, -cam.focal, cam.cy, cam.height)):
            cells.append(np.floor(FINER * (focal * local[:, along] / divisor + centre + 0.5)))
            shown = shown & (cells[-1] >= 0) & (cells[-1] <= FINER * count - 1)
        at, out = np.flatnonzero(shown), np.full(len(points), UNSEEN, np.uint8)
        out[at] = self.codes[cells[1][at].astype(np.intp), cells[0][at].astype(np.intp)]
        return out

    def mm_per_pixel(self, point) -> float:
        depth = _depth_along(self.camera, point)  # at least a centimetre
        return 1000.0 * max(depth, 0.01) / self.camera.focal

    @property
    def whole(self) -> bool:
        """True when the outline touches neither the picture border nor the (padded) blind pixels."""
        if any(line.any() for line in borders(self.mask)):
            return False
        return not bool(np.any(_grown(self.mask, ROBOT_PAD_PX) & self.blind))

    def degrees_from_vertical(self, point) -> float:
        """Degrees between the camera's ray to the point and the straight-down direction."""
        way = np.asarray(point, float) - self.camera.position
        down = -way[2] / max(float(np.linalg.norm(way)), 1e-9)
        if not -1.0 < down < 1.0:  # rounding (or NaN, taken as straight up) past the cosine's range
            down = 1.0 if down >= 1.0 else -1.0
        return math.degrees(math.acos(down))


def table_span(sightings: list[Sighting]) -> tuple:
    own = sightings[0].table if sightings else None
    return (TABLE.span_x, TABLE.span_y) if own is None else own


# -- rays ----------------------------------------------------------------------------------------------
_NEIGHBOURS = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy])  #: (x, y) offsets of the eight


def away_from_outline(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """For each given outline pixel, the unit (x, y) vector pointing at its background neighbours on average; zero when none of the eight is background."""
    # the mask framed by a row and column of object on each side, so that outside the picture never counts as background
    framed = np.pad(mask, 1, constant_values=True)
    background = ~framed[ys[:, None] + 1 + _NEIGHBOURS[:, 1], xs[:, None] + 1 + _NEIGHBOURS[:, 0]]  # (pixels, 8)
    total = (background @ _NEIGHBOURS).astype(float)  # whole numbers, so exactly the sums neighbour by neighbour
    length = np.linalg.norm(total, axis=1, keepdims=True)
    return np.where(length > 0, total / np.maximum(length, 1e-9), 0.0)


def edge_pixels(mask: np.ndarray) -> np.ndarray:
    """Border pixels of the mask, as float (x, y): those with a background or off-picture neighbour."""
    mask = np.asarray(mask, bool)
    inner = cv2.erode(mask.astype(np.uint8), _square(1), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return np.argwhere(mask & ~inner)[:, ::-1].astype(float)


def outline_pixels(sighting: Sighting) -> np.ndarray:
    """The pixels on the outline's edge that the robot leaves free (each casts one ray); none when they are too few to judge by.
    The picture's edge ends an outline too: without it the background around an object has only the object's edge left."""
    usable = sighting.mask & ~sighting.blind
    return outline_pixels_of(usable)


def outline_pixels_of(usable: np.ndarray) -> np.ndarray:
    pixels = edge_pixels(usable)
    return pixels if len(pixels) >= spec.MIN_RAYS else np.zeros((0, 2))


def search_box(sightings: list[Sighting], low: float, high: float) -> np.ndarray:
    """[[x0, y0, z0], [x1, y1, z1]]: over the table, between two heights."""
    return np.array([(*starts, z) for starts, z in zip(np.array(table_span(sightings)).T, (low, high))], float)


def is_empty(box: np.ndarray, axes: int = 3) -> bool:
    return bool(np.any(box[1, :axes] <= box[0, :axes]))


def through_box(start: np.ndarray, ways: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where rays enter and leave a box (leave < enter: missed)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = (np.asarray(box)[:, None, :] - start) * (1.0 / ways)  # (face, ray, axis): where each ray crosses each face
    unknown = np.isnan(crossings).any(axis=0)  # a ray along a face's plane meets it nowhere or everywhere: no limit
    nearer, farther = np.minimum(*crossings), np.maximum(*crossings)
    nearer[unknown], farther[unknown] = -np.inf, np.inf
    return np.maximum(nearer.max(axis=1), NEAR_M), farther.min(axis=1)


def _shown_part(sighting: Sighting, start: np.ndarray, ways: np.ndarray, enter: np.ndarray, leave: np.ndarray, window=None):
    """The part of each ray between ``enter`` and ``leave`` that another camera's picture (or its ``window``: first and last column,
    first and last row) shows (each border of the picture and the
    near plane is linear along a ray), and the depths of its ends."""
    cam = sighting.camera
    from_cam, along = (start - cam.position) @ cam.pose[:3, :3], ways @ cam.pose[:3, :3]
    depth0, depth1 = -from_cam[2], -along[:, 2]
    borders = [(depth0 - NEAR_M, depth1)]
    x0, x1, y0, y1 = window if window is not None else (0, cam.width - 1, 0, cam.height - 1)
    for focal, centre, first, last, axis, sign in ((cam.fx, cam.cx, x0, x1, 0, 1.0), (cam.fy, cam.cy, y0, y1, 1, -1.0)):
        at0, at1 = sign * focal * from_cam[axis], sign * focal * along[:, axis]
        borders += [(at0 + (centre + 0.5 - first) * depth0, at1 + (centre + 0.5 - first) * depth1),
                    ((last + 0.5 - centre) * depth0 - at0, (last + 0.5 - centre) * depth1 - at1)]
    near, far = enter.copy(), leave.copy()
    for value, slope in borders:
        with np.errstate(divide="ignore", invalid="ignore"):
            zero = -value / slope
        near = np.where(slope > 0, np.maximum(near, zero), near)
        far = np.where(slope < 0, np.minimum(far, zero), far)
        far = np.where((slope == 0) & (value < 0), -np.inf, far)
    return near, far, depth0 + depth1 * near, depth0 + depth1 * far


STEP_PX = 1.0  #: a ray is looked at once per pixel of the other pictures


def ray_samples(space: "OpenSpace", index: int, ways: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distances (rays, samples) along rays through a box at which the ray moves on by at most a pixel in every other camera's
    picture, in order, and which of them count: between two of them no outline has anything new to say."""
    start = space.sightings[index].camera.position
    enter, leave = through_box(start, ways, box)
    parts, counts = [], []
    for i, other in enumerate(space.sightings):
        if i == index or not len(ways):
            continue
        near, far, depth_near, depth_far = _shown_part(other, start, ways, enter, leave)
        shown = far > near
        ends = [other.camera.project(start + ways[shown] * t[shown, None])[0] for t in (near, far)]
        longest = float(np.linalg.norm(ends[1] - ends[0], axis=1).max(initial=0.0))
        share = np.linspace(0.0, 1.0, int(math.ceil(longest / STEP_PX)) + 1)[None, :]  # evenly along the line in that picture
        with np.errstate(divide="ignore", invalid="ignore"):
            along = share * depth_near[:, None] / (depth_far[:, None] + share * (depth_near - depth_far)[:, None])
            t = near[:, None] + along * (far - near)[:, None]
        parts.append(np.where(shown[:, None], t, np.inf))
        counts.append(t.shape[1])
    if not parts:
        return np.zeros((len(ways), 0)), np.zeros((len(ways), 0), bool)
    t = np.sort(np.concatenate(parts, axis=1), axis=1)
    return t, np.isfinite(t)


def lines_in(sighting: Sighting, camera: PinholeCamera, pixels: np.ndarray, box: np.ndarray, *, window=None, ends: bool = False):
    """The rays of another camera's ``pixels`` through a box as lines in this picture (its ``window``), looked at once per pixel of it
    (``ends``: only where they begin and end) where it is not blind: for every sample the ray's number, the distance along it and
    the place on the finer grid (row, column)."""
    ways = camera.rays(pixels) if len(pixels) else np.zeros((0, 3))
    enter, leave = through_box(camera.position, ways, box)
    near, far, depth_near, depth_far = _shown_part(sighting, camera.position, ways, enter, leave, window)
    rays = np.flatnonzero(far > near)
    near, far, depth_near, depth_far = (v[rays] for v in (near, far, depth_near, depth_far))
    starts, stops = (sighting.camera.project(camera.position + ways[rays] * t[:, None])[0] for t in (near, far))
    counts = np.full(len(rays), 2) if ends else np.ceil(np.linalg.norm(stops - starts, axis=1) / STEP_PX).astype(int) + 1
    k = np.repeat(np.arange(len(rays)), counts)
    share = (np.arange(len(k)) - np.repeat(np.cumsum(counts) - counts, counts)) / np.maximum(counts - 1, 1)[k]
    column, row = np.floor(FINER * (starts[k] + (stops - starts)[k] * share[:, None] + 0.5)).T.astype(np.intp)
    kept = (column >= 0) & (column <= FINER * sighting.camera.width - 1) & (row >= 0) & (row <= FINER * sighting.camera.height - 1)
    kept[kept] = sighting.codes[row[kept], column[kept]] != UNSEEN
    k, share, row, column = k[kept], share[kept], row[kept], column[kept]
    along = share * depth_near[k] / (depth_far[k] + share * (depth_near - depth_far)[k])
    return rays[k], near[k] + along * (far - near)[k], row, column


@dataclass(eq=False)
class OpenSpace:
    """Points no camera has placed outside its outline."""

    sightings: list[Sighting]
    floor: float

    def test(self, points: np.ndarray, skip: int = -1) -> tuple[np.ndarray, np.ndarray]:
        """Two arrays per point: still possible (no camera puts it OUTSIDE) and the count of INSIDE verdicts, camera
        ``skip`` excluded."""
        # no 'below the floor' test here: every point comes from a search box that starts at floor - BELOW_M
        codes = self._verdicts(points, skip)
        return ~np.any(codes == OUTSIDE, axis=0), np.count_nonzero(codes == INSIDE, axis=0).astype(np.int8)

    def _verdicts(self, points: np.ndarray, skip: int) -> np.ndarray:
        """(cameras, points) codes of every camera but ``skip``."""
        voters = [sighting for i, sighting in enumerate(self.sightings) if i != skip]
        return np.array([sighting.judge(points) for sighting in voters], np.uint8).reshape(len(voters), len(points))

    def open(self, points: np.ndarray) -> np.ndarray:
        return ~(self._verdicts(points, -1) == OUTSIDE).any(axis=0)


@dataclass
class RayRuns:
    """What walking one camera's outline rays through the open space of the others produced."""

    pixels: np.ndarray
    hit: np.ndarray  #: another camera confirms some point of the ray
    judged: np.ndarray  #: another camera could judge some point of it
    entry: np.ndarray  #: (N, 3) first confirmed point (NaN: none)
    entry_ok: np.ndarray  #: ... is a real boundary, not where the box or a picture begins
    ways: np.ndarray

    def first(self, ray: int) -> tuple[np.ndarray, bool, np.ndarray] | None:
        """(entry, whether it is a real boundary, the ray's direction) of one ray; None when no other camera confirms it."""
        return (self.entry[ray], bool(self.entry_ok[ray]), self.ways[ray]) if self.hit[ray] else None


def walk_rays(space: OpenSpace, index: int, pixels: np.ndarray, box: np.ndarray) -> RayRuns:
    """Walk the rays of one camera's outline pixels, a pixel of the other cameras at a time, to the first point another camera
    confirms and none rules out."""
    camera = space.sightings[index].camera
    ways = camera.rays(pixels) if len(pixels) else np.zeros((0, 3))
    t, within = ray_samples(space, index, ways, box)
    is_open, backing = np.zeros(t.shape, bool), np.zeros(t.shape, np.int8)
    if within.any():
        points = camera.position + ways[:, None, :] * np.where(within, t, 0.0)[..., None]
        is_open[within], backing[within] = space.test(points[within], index)
    confirmed = is_open & (backing >= 1)
    hit = confirmed.any(axis=1)
    judged = (within & ((backing >= 1) | ~is_open)).any(axis=1)
    first = np.argmax(confirmed, axis=1) if t.shape[1] else np.zeros(len(ways), int)
    rows = np.arange(len(ways))
    entry_ok = hit & (first > 0)
    entry = np.full((len(ways), 3), np.nan)
    if hit.any():
        before = np.where(entry_ok, first - 1, first)
        entry[hit] = (camera.position + ways * 0.5 * (t[rows, first] + t[rows, before])[:, None])[hit]  # between the two samples
    return RayRuns(pixels, hit, judged, entry, entry_ok, ways)


def _depth_along(camera: PinholeCamera, point) -> float:
    offset = np.asarray(point, float) - camera.position
    return float(offset.dot(camera.axis))
