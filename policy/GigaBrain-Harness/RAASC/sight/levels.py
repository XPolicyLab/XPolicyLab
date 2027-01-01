"""Finding how high a flat surface under a pixel is by matching image patches between cameras.

Assumption: the patch around the pick is flat and horizontal.  Each candidate height maps the patch into the other pictures,
and at the true height the mapped patch resembles the original, as scored by the zero-mean normalised correlation r.  A
camera's height is its curve's highest point when that is a strict maximum inside the search and r explains most of the
variance (r >= sqrt(1/2)).  Two or more such cameras must agree within their own pixels' height equivalents; a lone one must
lead the rest of its curve (everything outside the peak's main lobe) by PEAK_SIGMAS standard deviations of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..core import spec
from ..core.scene_facts import TABLE

REACH_M = spec.PAD_HALF_M  #: the patch is a square as long as the pads, as the picture shows it
CONTRAST = spec.GREY_LEVEL  #: grey-level spread it needs: one level (8-bit pictures; below that it is quantisation)
SEARCH = (-spec.BELOW_M, spec.HIGHEST_M)  #: heights over the floor searched: from, to
# the search step, per pixel: the least height, over the other cameras and both ends of the search, that moves the point
# by one of their pixels (search_step): a finer step shows nothing a pixel can, a coarser one can step over a match
MATCHES = spec.CORRELATED_R  #: least correlation: r^2 >= 0.5
PEAK_SIGMAS = spec.PEAK_SIGMAS  #: a lone camera's peak leads its best rival by more than 3 sigma of the curve off the lobe
VISIBLE = spec.MAJORITY  #: share of the patch another camera must see
FLAT_RAY_Z = -0.05  #: rays flatter than this do not search heights (numeric guard)


@dataclass
class Peak:
    """One camera's correlation curve over the heights."""

    height: float
    score: float  #: r at the peak
    rival: float  #: the best r outside the peak's main lobe (NaN: none)
    sigma: float  #: spread of r outside the main lobe (NaN: too few)
    step: float  #: the height a pixel of this camera is worth there (m)
    strict: bool  #: a single highest point, inside the search
    agrees: bool = False

    @property
    def lead(self) -> float:
        if not math.isfinite(self.rival):
            return math.inf
        return self.score - self.rival

    def text(self, cam: str) -> str:
        rival = f", rival {self.rival:.2f}" if math.isfinite(self.rival) else ""
        return f"{cam}: r={self.score:.2f} z={self.height:.3f}{rival}"


@dataclass
class LevelFix:
    point: np.ndarray | None  #: on the pixel's ray (None: no answer)
    height: float | None = None
    cams: list[str] = field(default_factory=list)  #: cameras that agreed
    score: float = 0.0  #: the weakest of their correlations
    why: str = ""
    per_cam: dict[str, Peak] = field(default_factory=dict)  #: every camera that judged it
    step: float | None = None  #: the height a pixel is worth for the cameras used (the coarsest, m)

    @classmethod
    def missing(cls, why: str, judged: dict[str, Peak] | None = None) -> "LevelFix":
        """No answer, and why (with the cameras that judged it, when any did)."""
        return cls(None, why=why) if judged is None else cls(None, why=why, per_cam=judged)


def _grey_of(view) -> np.ndarray:
    ready = getattr(view, "grey", None)
    return cv2.cvtColor(view.image, cv2.COLOR_RGB2GRAY).astype(np.float32) if ready is None else ready


def correlation(patch: np.ndarray, samples: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """For each row of ``samples`` (M, N): r between it and ``patch`` (N,), both centred and normalised over the entries ``valid`` marks, NaN for rows with too few valid entries or without contrast."""
    weight = valid.astype(np.float32)
    seen = weight.sum(axis=1)
    rows = [_off_mean(v, weight, np.maximum(seen, 1.0)) for v in (patch[None, :], samples)]
    spread = np.sqrt(_dot_rows(rows[0], rows[0]) * _dot_rows(rows[1], rows[1]))
    r = np.where(spread > 1e-6, _dot_rows(*rows) / np.maximum(spread, 1e-6), np.nan)
    r[~(seen > VISIBLE * patch.size)] = np.nan
    return r


def _off_mean(values: np.ndarray, weight: np.ndarray, count: np.ndarray) -> np.ndarray:
    """``values`` less their weighted mean, row by row, times the weights."""
    mean = (values * weight).sum(axis=1) / count
    return (values - mean[:, None]) * weight


def _dot_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return (first * second).sum(axis=1)


def _seen_by(other, points: np.ndarray, usable: np.ndarray):
    """(pixel maps, which points the other camera sees), both shaped like ``points``."""
    shape = points.shape[:2]
    pixels, depth = other.camera.project(points.reshape(-1, 3))
    x, y = pixels[:, 0], pixels[:, 1]
    right, lower = other.camera.width - 1, other.camera.height - 1
    seen = (depth > spec.CAMERA_NEAR_M) & (x >= 0) & (x <= right) & (y >= 0) & (y <= lower)
    columns = np.clip(np.round(x).astype(int), 0, right)
    rows = np.clip(np.round(y).astype(int), 0, lower)
    seen &= ~other.robot[rows, columns]
    return (x.astype(np.float32).reshape(shape), y.astype(np.float32).reshape(shape)), seen.reshape(shape) & usable[None, :]


def main_lobe(score: np.ndarray, best: int) -> tuple[int, int]:
    """First and last index of the peak's main lobe: from the peak down monotonically to the first minimum on each side."""
    low = best
    while low > 0 and np.isfinite(score[low - 1]) and score[low - 1] < score[low]:
        low -= 1
    high = best
    while high + 1 < len(score) and np.isfinite(score[high + 1]) and score[high + 1] < score[high]:
        high += 1
    return low, high


def peak_of(score: np.ndarray, heights: np.ndarray, step: float = 0.0) -> Peak | None:
    """The curve's highest point (refined by a parabola), its main-lobe rivals and their spread."""
    finite = np.isfinite(score)
    if not finite.any():
        return None
    best = int(np.nanargmax(score))
    top = float(score[best])
    strict = int(np.count_nonzero(score[finite] == top)) == 1 and 0 < best < len(heights) - 1
    low, high = main_lobe(score, best)
    outside = np.concatenate([score[:low], score[high + 1:]])
    outside = outside[np.isfinite(outside)]
    rival = float(outside.max()) if len(outside) else math.nan
    sigma = float(outside.std()) if len(outside) >= 2 else math.nan
    z = float(heights[best])
    if 0 < best < len(heights) - 1:
        before, here, after = score[best - 1:best + 2]
        if np.isfinite([before, here, after]).all():
            bend = before - 2 * here + after
            if bend < -1e-9:  # the parabola's top
                z += float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5)) * float(heights[1] - heights[0])
    return Peak(z, top, rival, sigma, step, strict)


def _height_per_pixel(way: np.ndarray, other, z: float, start: np.ndarray) -> float:
    """The height along the picked pixel's ray (unit ``way`` from ``start``) that one pixel of ``other`` is worth at z."""
    point = start + way * ((z - start[2]) / way[2])
    return spec.ray_step(way, point - other.camera.position, other.camera.focal) * abs(float(way[2]))


def search_step(way: np.ndarray, start: np.ndarray, others, low: float, high: float) -> float:
    """The height step of the search: one pixel of the finest other camera, at the end of the search where a pixel is worth
    least (the whole search when no other camera is given)."""
    steps = [_height_per_pixel(way, other, z, start) for other in others for z in (low, high)]
    steps = [s for s in steps if math.isfinite(s) and s > 0.0]
    return min(steps) if steps else high - low


def _usable(peak: Peak) -> bool:
    gate = peak.strict  # a falsy one is handed back as it is
    if gate:
        gate = peak.score >= MATCHES
    return gate


def _unique_alone(peak: Peak) -> bool:
    """A lone camera: the peak leads its best rival by more than PEAK_SIGMAS sigma (none off the lobe: unique)."""
    if not math.isfinite(peak.rival):
        return True
    sigma = peak.sigma if math.isfinite(peak.sigma) else 0.0
    return peak.lead > PEAK_SIGMAS * sigma


def patch_reach(camera, way: np.ndarray, floor: float) -> int:
    """How many pixels the patch reaches around the picked one: REACH_M at the distance where its ray meets the floor, at least one."""
    distance = (floor - float(camera.position[2])) / float(way[2])
    return max(1, round(REACH_M / spec.pixel_size(distance, camera.focal)))


def level_at(views: dict, cam: str, xy, *, floor: float = TABLE.height) -> LevelFix:
    """Searches for the height of a flat surface at pixel ``xy`` of camera ``cam``.  Each view needs ``camera``, ``image`` and a boolean ``robot`` mask."""
    view = views[cam]
    camera = view.camera
    x, y = (int(round(v)) for v in xy[:2])
    start, way = camera.ray((xy[0], xy[1]))
    if way[2] > FLAT_RAY_Z:
        return LevelFix.missing("the pixel's ray is too nearly horizontal for a height search")
    reach = patch_reach(camera, way, floor)
    if not (reach <= x < camera.width - reach and reach <= y < camera.height - reach):
        return LevelFix.missing("the pixel sits too near the picture border for a patch match")
    rows, columns = (g.ravel() for g in np.mgrid[y - reach:y + reach + 1, x - reach:x + reach + 1])
    grey = _grey_of(view)
    usable = ~view.robot[rows, columns]
    if usable.mean() <= VISIBLE:
        return LevelFix.missing("the robot covers this pixel")
    patch = grey[rows, columns]
    if float(patch[usable].std()) < CONTRAST:
        return LevelFix.missing("the pixel's surroundings are too uniform to find again in another picture")
    rays = camera.rays(np.stack([columns, rows], axis=1).astype(float))
    if np.any(rays[:, 2] > FLAT_RAY_Z):
        return LevelFix.missing("the pixel's ray is too nearly horizontal for a height search")
    low, high = SEARCH
    step = search_step(way, start, [v for name, v in views.items() if name != cam], floor + low, floor + high)
    heights = floor + np.arange(low, high + step / 2, step)
    points = start + rays[None, :, :] * ((heights[:, None] - start[2]) / rays[None, :, 2])[..., None]
    judged: dict[str, Peak] = {}
    for name, other in views.items():
        if name == cam:
            continue
        maps, seen = _seen_by(other, points, usable)
        if not seen.any():
            continue
        samples = cv2.remap(_grey_of(other), *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        peak = peak_of(correlation(patch, samples, seen), heights)
        if peak is not None:
            peak.step = _height_per_pixel(way, other, peak.height, start)
            judged[name] = peak
    good = {name: peak for name, peak in judged.items() if _usable(peak)}
    tried = "; ".join(peak.text(name) for name, peak in judged.items())
    if not good:
        why = f"the other cameras find no clear height for it ({tried})" if tried else "none of the other cameras has a usable view along this pixel's ray"
        return LevelFix.missing(why, judged)
    if len(good) == 1:
        (name, peak), = good.items()
        if not _unique_alone(peak):
            return LevelFix.missing(f"one camera matches it, at several heights ({tried})", judged)
    else:
        names = list(good)
        apart = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
                 if abs(good[a].height - good[b].height) > good[a].step + good[b].step]  # each within its pixel
        if apart:
            return LevelFix.missing(f"the cameras disagree on its height ({tried})", judged)
    for peak in good.values():
        peak.agrees = True
    z = float(np.mean([peak.height for peak in good.values()]))
    return LevelFix(start + way * ((z - start[2]) / way[2]), z, list(good), min(p.score for p in good.values()), per_cam=judged,
                    step=max(p.step for p in good.values()))
