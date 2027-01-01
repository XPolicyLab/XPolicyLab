"""Annotated images shown to the model: a pixel grid, marked points, object outlines, zoomed crops, and several pictures joined
in a row.

Labels are always in the full picture's pixels, also on an enlarged region.  Every function here works on RGB uint8 arrays.
"""

from __future__ import annotations

import io
import math
from itertools import cycle
from typing import Any, Callable, Iterable

import cv2
import numpy as np
from PIL import Image

from ..core.faults import BadRequest

YELLOW, WHITE, BLACK = (255, 255, 0), (255, 255, 255), (0, 0, 0)
PALETTE = [(255, 40, 40), (40, 220, 40), (60, 140, 255), (255, 170, 0), (230, 60, 230), (0, 230, 230)]
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_STEPS = (2, 5, 10, 20, 25, 40, 50, 80, 100, 200)


def _grid_step(span: float, lines: int) -> int:
    wanted = span / max(1, lines)
    return next((s for s in _STEPS if s >= wanted), _STEPS[-1])


def _clamped(value, low, high) -> int:
    return int(min(max(low, value), high))


def _write(img: np.ndarray, text: str, at: tuple[int, int], scale: float = 0.4, color=WHITE) -> None:
    size = cv2.getTextSize(text, _FONT, scale, 1)
    origin = _text_origin(img.shape, at, *size)
    _backing(img, origin, *size)
    cv2.putText(img, text, origin, _FONT, scale, color, thickness=1, lineType=cv2.LINE_AA)


def _text_origin(shape, at, extent, below) -> tuple[int, int]:
    # the text's start on its baseline, moved inside the picture
    (wide, tall), (rows, columns) = extent, shape[:2]
    return _clamped(at[0], 0, columns - wide - 1), _clamped(at[1], tall + 1, rows - below - 1)


def _backing(img: np.ndarray, origin: tuple[int, int], extent: tuple[int, int], below: int) -> None:
    # a black box under text of that size written at ``origin``, one pixel wider all round
    (left, base), (wide, tall) = origin, extent
    cv2.rectangle(img, (left - 1, base - tall - 1), (left + wide + 1, base + below), BLACK, -1)


def _region(image: np.ndarray, crop) -> tuple[int, int, int, int]:
    h, w = image.shape[:2]
    if crop is None:
        return 0, 0, w, h
    try:
        a, b, c, d = (float(v) for v in crop)
    except (TypeError, ValueError):
        raise BadRequest("give crop as the pixel corners (x0, y0, x1, y1)") from None
    (x0, x1), (y0, y1) = sorted((a, c)), sorted((b, d))
    x0, y0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    x1, y1 = min(w, int(math.ceil(x1))), min(h, int(math.ceil(y1)))
    if min(x1 - x0, y1 - y0) < 8:
        raise BadRequest("inside the picture, this crop is narrower or shorter than 8 pixels")
    return x0, y0, x1, y1


def _enlargement(zoom, cropped: bool, w: int, h: int) -> float:
    if zoom is None:
        zoom = min(6.0, max(1.0, 640.0 / max(w, 1), 480.0 / max(h, 1))) if cropped else 1.0
    try:
        zoom = float(zoom)
    except (TypeError, ValueError):
        zoom = math.nan
    if not (math.isfinite(zoom) and zoom > 0):
        raise BadRequest("zoom is a factor in the range 0.25 to 8") from None
    # more than 8 shows no more; at most about 1600 pixels on the long side
    return min(min(max(zoom, 0.25), 8.0), 1600.0 / max(w, h))


def _covers(start: int, stop: int, at: float) -> bool:
    # pixels start .. stop - 1, each reaching half a pixel either side of its centre
    return start - 0.5 <= at <= stop - 0.5


class Canvas:
    """A crop of one picture, scaled up, that takes its coordinates in the uncropped picture's pixels."""

    def __init__(self, image: np.ndarray, crop=None, zoom=None):
        self.x0, self.y0, self.x1, self.y1 = _region(image, crop)
        w, h = self.x1 - self.x0, self.y1 - self.y0
        self.zoom = _enlargement(zoom, crop is not None, w, h)
        part = image[self.y0:self.y1, self.x0:self.x1]
        if self.zoom == 1.0:
            part = part.copy()
        else:
            size = tuple(max(1, int(round(v * self.zoom))) for v in (w, h))
            part = cv2.resize(part, size, interpolation=cv2.INTER_NEAREST if self.zoom >= 3 else cv2.INTER_LINEAR)
        self.image = np.ascontiguousarray(part)

    def _column(self, x: float) -> int:
        return int(round((x - self.x0 + 0.5) * self.zoom - 0.5))

    def _row(self, y: float) -> int:
        return int(round((y - self.y0 + 0.5) * self.zoom - 0.5))

    def shows(self, x: float, y: float) -> bool:
        return _covers(self.x0, self.x1, x) and _covers(self.y0, self.y1, y)

    def draw_grid(self) -> None:
        img = self.image
        bottom, right = img.shape[0] - 1, img.shape[1] - 1
        step = _grid_step(max(self.x1 - self.x0, self.y1 - self.y0), 12)
        xs, ys = (range(int(math.ceil(lo / step) * step), hi, step) for lo, hi in ((self.x0, self.x1), (self.y0, self.y1)))
        lines = img.copy()
        for column in map(self._column, xs):
            cv2.line(lines, (column, 0), (column, bottom), YELLOW, 1)
        for row in map(self._row, ys):
            cv2.line(lines, (0, row), (right, row), YELLOW, 1)
        cv2.addWeighted(lines, 0.35, img, 0.65, 0, dst=img)
        every = 2 if len(xs) > 10 or len(ys) > 8 else 1
        for x in xs[::every]:
            for row in (11, img.shape[0] - 3):
                _write(img, str(x), (self._column(x) + 2, row))
        for y in ys[::every]:
            for column in (2, img.shape[1] - 30):
                _write(img, str(y), (column, self._row(y) - 2))

    def draw_mark(self, x: float, y: float, label: str | None, color) -> bool:
        if not self.shows(x, y):
            return False
        img, column, row, r = self.image, self._column(x), self._row(y), 7
        for shade, thick in ((BLACK, 3), (color, 1)):
            cv2.circle(img, (column, row), r, shade, thick, cv2.LINE_AA)
        near, far = 2, r + 4
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ends = sorted([(column + dx * far, row + dy * far), (column + dx * near, row + dy * near)])
            cv2.line(img, *ends, color, 1)
        place = f"({x:.0f},{y:.0f})"
        _write(img, f"{label} {place}" if label else place, (column + r + 3, row - r), 0.42, color)
        return True

    def _fitted(self, mask: np.ndarray) -> np.ndarray | None:
        """The canvas's share of a full-picture mask, as uint8 at the canvas's size, or None if the mask has nothing there."""
        cut = mask[self.y0:self.y1, self.x0:self.x1].astype(np.uint8)
        if not cut.any():
            return None
        if self.zoom == 1.0:
            return cut
        return cv2.resize(cut, self.image.shape[1::-1], interpolation=cv2.INTER_NEAREST)

    def draw_outline(self, mask: np.ndarray, label: str | None, color) -> bool:
        inside = self._fitted(mask)
        if inside is not None:
            self._shade(inside, color)
            self._name_at(inside, label, color)
        return inside is not None

    def _shade(self, inside: np.ndarray, color) -> None:
        # a quarter-strength wash over the outline's pixels, then its rim
        rims = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        wash = self.image.copy()
        wash[inside > 0] = color
        cv2.addWeighted(wash, 0.25, self.image, 0.75, 0, dst=self.image)
        cv2.drawContours(self.image, rims, -1, color, 3 if self.zoom >= 3 else 2, cv2.LINE_AA)

    def _name_at(self, inside: np.ndarray, label: str | None, color) -> None:
        # the label, if any, at the outline's top left
        if label:
            left, top = _top_left(inside)
            _write(self.image, label, (left, max(12, top - 3)), 0.45, color)


def _top_left(inside: np.ndarray) -> tuple[int, int]:
    # the leftmost column and the topmost row that hold any of the outline
    filled = [np.flatnonzero(inside.any(axis=axis)) for axis in (0, 1)]
    return tuple(int(spots.min()) for spots in filled)


def draw(image: np.ndarray, *, cam: str, grid: bool = False, marks: Iterable | None = None, world: Iterable | None = None,
         outlines: list[tuple[np.ndarray, str]] | None = None, crop=None, zoom=None,
         project: Callable[[Any], tuple[float, float] | None] | None = None) -> tuple[np.ndarray, list[str]]:
    """Return the decorated image together with a list of notes about anything that had to be skipped.  ``marks`` are pixels;
    ``world`` are points of the world, placed through ``project`` and drawn after the marks, in the same run of colours."""
    canvas = Canvas(image, crop, zoom)
    where = "" if crop is None else " region"
    notes = [f"this {cam} picture shows no part of {label or 'outline'}{where}" for label in _unshown(canvas, outlines or [])]
    if grid:
        canvas.draw_grid()
    every = [(False, mark) for mark in marks or []] + [(True, point) for point in world or []]
    notes += _mark_notes(canvas, every, project, f"{cam} picture{where}")
    _write(canvas.image, _title(canvas, cam, crop), (4, canvas.image.shape[0] - (18 if grid else 4)), 0.5, YELLOW)
    return canvas.image, notes


def _unshown(canvas: Canvas, outlines) -> Iterable[str | None]:
    # draws the outlines in palette order and yields the label of each that has nothing on the canvas
    for (mask, label), color in zip(outlines, cycle(PALETTE)):
        if not canvas.draw_outline(mask, label, color):
            yield label


def _mark_notes(canvas: Canvas, marks, project, picture: str) -> Iterable[str]:
    # draws the marks in palette order and yields a note for each that could not be drawn
    counted = {False: 0, True: 0}  # marks and world points are numbered apart, each from 0 in the order given
    for (in_world, mark), color in zip(marks, cycle(PALETTE)):
        x, y, label = _world_mark(mark, project) if in_world else placed(mark)
        name = f"{'world point' if in_world else 'mark'} {label or counted[in_world]}"
        counted[in_world] += 1
        if x is None:
            yield f"{name}: {y}"
        elif not canvas.draw_mark(x, y, label, color):
            yield f"({x:.0f}, {y:.0f}) lies off the {picture}, so {name} was skipped"


def _title(canvas: Canvas, cam: str, crop) -> str:
    return cam if crop is None else f"{cam} x{canvas.zoom:.1f} [{canvas.x0}..{canvas.x1}]x[{canvas.y0}..{canvas.y1}]"


def _label(mark) -> str | None:
    return str(mark[2]) if len(mark) > 2 and mark[2] is not None else None


def placed(mark) -> tuple[float | None, Any, str | None]:
    """Resolve one pixel mark, (x, y) or (x, y, 'label'), to its x, y and its label.  If that is impossible, the first item is
    None and the second one explains the reason."""
    try:
        x, y = float(mark[0]), float(mark[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None, "view: marks= takes pixels, (x, y) or (x, y, 'label'); points of the world go in world=", None
    return x, y, _label(mark)


def point_and_label(item) -> tuple[Any, str | None]:
    # a world= item: a point (three numbers, or an object that stands for one), or (point, 'label')
    if isinstance(item, (list, tuple)) and len(item) == 2 and (item[1] is None or isinstance(item[1], str)):
        return item[0], None if item[1] is None else str(item[1])
    return item, None


def _world_mark(item, project) -> tuple[float | None, Any, str | None]:
    # a point of the world, placed through ``project``
    point, label = point_and_label(item)
    reason = "a point of the world can only be drawn into a camera's picture"
    if project is not None:
        try:
            pixel = project(point)
        except (TypeError, ValueError) as exc:
            return None, f"bad world point ({exc}); view: world= takes (x, y, z), ((x, y, z), 'label'), a Located or a PointFix", label
        if pixel is not None:
            return float(pixel[0]), float(pixel[1]), label
        reason = "this camera does not see that world point"
    return None, reason, label


def tiled(images: list[np.ndarray], gap: int = 6) -> np.ndarray:
    """Pictures in a row with white bars between them, shorter ones padded with black below."""
    height = max(len(im) for im in images)
    bar, row = np.full((height, gap, 3), 255, np.uint8), []
    for im in images:
        missing = height - len(im)
        row += [bar, np.vstack([im, np.zeros((missing, im.shape[1], 3), np.uint8)]) if missing else im]
    return np.hstack(row[1:])


def as_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    return _saved(_rgb_image(image), format="JPEG", quality=int(quality))


def _rgb_image(image: np.ndarray) -> Image.Image:
    pixels = np.ascontiguousarray(image, dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def _saved(picture: Image.Image, **settings) -> bytes:
    # the file PIL writes with these settings, as bytes
    with io.BytesIO() as sink:
        picture.save(sink, **settings)
        return sink.getvalue()
