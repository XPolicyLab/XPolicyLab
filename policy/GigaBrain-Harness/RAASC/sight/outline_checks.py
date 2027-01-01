"""Questions to the outlines of one object: what a pixel shows, whether two outlines match, what may be hidden."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core import spec
from ..core.scene_facts import TABLE
from .openspace import (BELOW_M, FINER, HIGHEST_M, INSIDE, OUTSIDE, UNSEEN, OpenSpace, Sighting, is_empty, lines_in, outline_pixels, outline_pixels_of,
                                             search_box, walk_rays)
from .solids import SolidFit

#: how far past a side sections are looked at: no further than ARM_SPAN_M (the largest object), and no
#: further than the last section some camera shows (_last_shown)
FARTHEST_M = spec.ARM_SPAN_M
CLEAR_SHARE = spec.MAJORITY  #: a section is clear when a camera shows most of it outside the outline
SECTION_PX = 1.0  #: sections past a side, and their samples, are a pixel apart
#: but at most so many samples each way
SECTION_MOST = 64


def surface_on_ray(sightings: list[Sighting], index: int, pixel, floor: float = TABLE.height, top: float | None = None):
    """(first point of the pixel's ray inside the space the outlines leave, capped at ``top``, or None; True when that entry is a real boundary rather than the start of the search box)."""
    box, space = search_box(sightings, floor - BELOW_M, floor + HIGHEST_M), OpenSpace(sightings, floor)
    entry = None if is_empty(box) else walk_rays(space, index, np.asarray([pixel], float), box).first(0)
    if entry is None:
        return None, False
    point, real, way = entry
    if top is not None and point[2] > top:
        point = _down_to(space, point, way, top)
    return (None, False) if point is None else (point, real)


def _down_to(space: OpenSpace, point: np.ndarray, way: np.ndarray, top: float) -> np.ndarray | None:
    """Where a ray that enters the open space above ``top`` at ``point`` comes down to that height, when it does so (going
    down) inside the open space; else None."""
    if way[2] >= 0:
        return None
    lower = point + way * ((top - point[2]) / way[2])
    return lower if space.open(lower[None, :])[0] else None


@dataclass
class Match:
    """Scores of one outline pair for being views of a single object."""

    inside: float  #: share of the other outline's rays (of those the first camera can judge) through the first one's cone
    seen: float  #: the share it can judge
    cover: float  #: share of the first outline's rays through the other's cone
    depth: float  #: median distance from the first camera to where its rays enter both (NaN: none)
    rays_inside: int = 0  #: the other outline's judged rays behind ``inside``
    rays_cover: int = 0  #: the first outline's judged rays behind ``cover``


class Matcher:
    """How well outlines of one picture can show the object that ``first`` outlines in another.  ``picture``: any sighting of it (its
    camera and the pixels that hide what is behind them count, not its outline).  Each ray is looked at once per pixel of the other picture, and what depends on neither
    outline is kept, so many outlines of a picture can be asked about."""

    def __init__(self, first: Sighting, picture: Sighting, floor: float = TABLE.height):
        self.first, self.camera, self.blind = first, picture.camera, picture.blind
        self.box = search_box([first], floor - BELOW_M, floor + HIGHEST_M)
        self.back = np.zeros((3, *self.blind.shape), bool)  #: pixels of this picture: asked, the first outline confirms it, could judge it
        pixels = outline_pixels(first)
        at = np.argwhere(first.mask) if first.mask.any() else np.zeros((1, 2), int)
        (y0, x0), (y1, x1) = at.min(axis=0), at.max(axis=0)
        self.window = x0 - 1, x1 + 1, y0 - 1, y1 + 1  #: the only part of the first picture where a ray can meet its outline
        self.ray, self.t, rows, columns = lines_in(picture, first.camera, pixels, self.box)
        high, wide = self.blind.shape
        #: an outline holds half a pixel around its pixels, so a sample on the finer grid is in it when one of these four is
        self.near = [np.clip((rows + i) // FINER, 0, high - 1) * wide + np.clip((columns + j) // FINER, 0, wide - 1)
                     for i in (-1, 1) for j in (-1, 1)]
        self.judged = int(np.count_nonzero(np.bincount(self.ray)))

    def match(self, mask: np.ndarray) -> Match:
        """Scores ``mask`` against the first outline.  A ray the camera cannot judge counts in neither share, which lets a partly occluded object still pair with its full outline seen elsewhere."""
        flat = mask.ravel()
        found = np.flatnonzero(flat[self.near[0]] | flat[self.near[1]] | flat[self.near[2]] | flat[self.near[3]])
        rays, at = np.unique(self.ray[found], return_index=True)
        at = found[at]
        real = (at > 0) & (self.ray[np.maximum(at - 1, 0)] == rays)  # a boundary, not where the box or the picture begins
        depth = float(np.median(self.t[at][real])) if np.count_nonzero(real) >= spec.MIN_RAYS else math.nan
        columns, rows = outline_pixels_of(mask & ~self.blind).T.astype(int)
        hit, judged = self._back(rows, columns)
        count = int(np.count_nonzero(judged))
        return Match(_share(np.count_nonzero(hit), count), count / max(len(rows), 1), _share(len(rays), self.judged), depth, count, self.judged)

    def _back(self, rows: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Whether the rays of this picture's pixels meet the first outline's cone, and whether its picture can judge them."""
        new = ~self.back[0, rows, columns]
        y, x = rows[new], columns[new]
        pixels = np.column_stack([x, y]).astype(float)
        self.back[0, y, x] = True
        ray, _, high, wide = lines_in(self.first, self.camera, pixels, self.box, window=self.window)
        self.back[1, y, x] = np.bincount(ray[self.first.codes[high, wide] == INSIDE], minlength=len(y)) > 0
        judged = np.bincount(lines_in(self.first, self.camera, pixels, self.box, ends=True)[0], minlength=len(y)) > 0
        if not judged.all() and self.first.blind.any():  # blind at both ends: perhaps not between them
            rest = np.flatnonzero(~judged)
            judged[rest[np.unique(lines_in(self.first, self.camera, pixels[rest], self.box)[0])]] = True
        # a ray seen inside the first outline is judged there: the samples along the window (hit) and those over the whole line
        # (judged) are not the same points, so the second may miss what the first found; inside = hit / judged stays a share
        self.back[2, y, x] = judged | self.back[1, y, x]
        return self.back[1, rows, columns], self.back[2, rows, columns]


def _share(part: int, judged: int) -> float:
    return part / judged if judged >= spec.MIN_RAYS else 0.0


@dataclass
class Hidden:
    """No camera shows whether the object carries on past this side."""

    normal: np.ndarray  #: outward (x, y)
    reach: float  #: how far it could go on unseen (m)
    why: dict[str, str]  #: cam -> 'robot', 'edge' (of the picture) or 'outline': the nearest hidden section's other than 'outline'
    points: np.ndarray  #: samples of the first hidden section where some camera's reason is not 'outline' (else of the last)
    #: no camera shows even the first section past the side (the object meets the picture edge): how far it goes on is unknown,
    #: at least to the picture edge, and ``reach`` (one section) is no bound
    unbounded: bool = False

    @classmethod
    def told(cls, normal: np.ndarray, reach, reasons: dict[str, tuple[str, int]], points: np.ndarray, unbounded: bool) -> "Hidden":
        """From each camera's (reason, first section it blames on it), as _blocked_by gives them."""
        return cls(normal, float(reach), {cam: why for cam, (why, _) in reasons.items()}, points, unbounded=unbounded)


def _sides(fit: SolidFit):
    """(outward normal, distance from the centre, half of the side's length) of each side; a round object's are those of the square
    around it along the table's edges (the four directions its sides are told by)."""
    length, width = fit.size[:2]
    turn = 0.0 if fit.round else math.radians(fit.yaw or 0.0)
    along, across = np.array([math.cos(turn), math.sin(turn)]), np.array([-math.sin(turn), math.cos(turn)])
    halves = ((along, 0.5 * length, 0.5 * width), (across, 0.5 * width, 0.5 * length))
    return [(sign * way, off, half) for way, off, half in halves for sign in (1, -1)]


def _blocked_by(sighting: Sighting, sections: np.ndarray, codes: np.ndarray) -> tuple[str, int]:
    """What first hides a section (sections, samples, 3) from a camera other than the object's own outline, and which section."""
    unseen = np.flatnonzero(np.mean(codes == UNSEEN, axis=1) > spec.MAJORITY)
    if not len(unseen):
        return "outline", len(sections)
    first = int(unseen[0])
    return ("robot" if _shown(sighting, sections[first]).mean() > spec.MAJORITY else "edge"), first


def _pixel(sightings: list[Sighting], fit: SolidFit) -> float:
    """Metres one pixel spans at the object's centre, in the camera that resolves it best."""
    return min(s.mm_per_pixel(fit.center) for s in sightings) / 1000.0


def _spaced(low: float, high: float, step: float) -> np.ndarray:
    """Middles of cells ``step`` long between two ends (longer ones when that is more than SECTION_MOST)."""
    count = min(SECTION_MOST, max(1, int(math.ceil((high - low) / step - 1e-9))))
    return low + (np.arange(count) + 0.5) * (high - low) / count


def hidden_sides(sightings: list[Sighting], fit: SolidFit) -> list[Hidden]:
    """Sides of a measured object past which more of it may be hidden by the robot or outside every picture: at least a pixel.  (Where
    only its own outline blocks the view nothing is told.)

    Past a side, sections parallel to it are looked at a pixel apart until a camera shows one clear; the reach ends between that one
    and the last hidden one, halved to well below a pixel.
    """
    if not fit.ok:
        return []
    pixel = _pixel(sightings, fit)
    step = SECTION_PX * pixel
    heights = _spaced(fit.bottom, fit.top, step)
    middle, found = np.array(fit.center[:2]), []
    for normal, off, half in _sides(fit):
        along = np.array([-normal[1], normal[0]])
        spread = _spaced(-half, half, step)[:, None] * along[None, :]

        def sections(aways) -> np.ndarray:
            flat = middle + (off + np.asarray(aways, float))[:, None, None] * normal + spread  # (sections, along, 2)
            level = np.repeat(flat, len(heights), axis=1)
            return np.dstack([level, np.broadcast_to(np.tile(heights, len(spread)), level.shape[:2])])

        steps = np.arange(int(FARTHEST_M / step + 1e-9)) * step + 0.5 * step
        last = _last_shown(sightings, np.column_stack([middle + (off + steps)[:, None] * normal, np.full(len(steps), fit.center[2])]))
        steps = steps[:max(1, min(last + 2, len(steps)))]  # past the pictures' end no camera can tell whether it goes on
        looked, judged, hidden = [], [], 0  # ``hidden``: how many sections no camera shows clear
        while hidden < len(steps):  # in batches, each as long as all before: most sides are clear at once
            points = sections(steps[hidden:2 * hidden + 1])
            clear, codes = _clear(sightings, points)
            more = int(np.argmax(clear)) if clear.any() else len(points)
            looked.append(points[:more])
            judged.append([c[:more] for c in codes])
            hidden += more
            if clear.any():
                break
        if not hidden:
            continue
        points = np.concatenate(looked)
        reasons = {s.cam: _blocked_by(s, points, np.concatenate([c[i] for c in judged])) for i, s in enumerate(sightings)}
        named = min(first for _, first in reasons.values())
        reach = steps[hidden - 1] + 0.5 * step
        if hidden < len(steps):
            reach = _edge_of(lambda d: bool(_clear(sightings, sections([d]))[0][0]), steps[hidden - 1], steps[hidden])
        if named < hidden and (reach >= pixel or last < 0):
            # the object's own outline right past a side is no reason to report: it gives way to what hides a section further on
            found.append(Hidden.told(normal, reach, reasons, points[named], last < 0))
    return found


def _edge_of(clear, hidden: float, seen: float) -> float:
    for _ in range(10):  # a pixel to less than a hundredth of a millimetre
        half = 0.5 * (hidden + seen)
        hidden, seen = (hidden, half) if clear(half) else (half, seen)
    return 0.5 * (hidden + seen)


def _shown(sighting: Sighting, points: np.ndarray) -> np.ndarray:
    """Which points the camera's picture shows (in front of it, inside the picture), robot or not."""
    pixels, depth = sighting.camera.project(points)
    x, y = pixels.T
    return (depth > spec.CAMERA_NEAR_M) & (x >= 0) & (x <= sighting.camera.width - 1) & (y >= 0) & (y <= sighting.camera.height - 1)


def _last_shown(sightings: list[Sighting], middles: np.ndarray) -> int:
    """The last section past a side that some picture shows (within FARTHEST_M); -1 when none: the side meets the picture edge in every
    camera.  ``middles``: the sections' middles (a straight picture border leaves most of a section shown when it shows its middle)."""
    seen = np.flatnonzero(np.any([_shown(s, middles) for s in sightings], axis=0))
    return int(seen[-1]) if len(seen) else -1


def _clear(sightings: list[Sighting], sections: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Which sections (sections, samples, 3) some camera shows outside the outline, and each camera's codes."""
    codes = [s.judge(sections.reshape(-1, 3)).reshape(sections.shape[:2]) for s in sightings]
    return np.any([np.mean(c == OUTSIDE, axis=1) > CLEAR_SHARE for c in codes], axis=0), codes
