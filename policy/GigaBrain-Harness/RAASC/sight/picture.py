"""A camera image together with its camera model and robot pose, plus helpers that project solids into images."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable

import cv2
import numpy as np

from ..core import spec
from ..core.observation import ArmState, Frame
from .cameras import PinholeCamera, cameras_of
from .silhouette import finger_pixels, label_text, part_pixels, robot_pixels


@dataclass
class Picture:
    cam: str
    seq: int
    camera: PinholeCamera
    image: np.ndarray
    arms: dict[str, ArmState]
    openings: dict[str, float] | None = None
    #: outlines what this wrist camera's own gripper holds (set while it holds something)
    outline_held: Callable[["Picture"], np.ndarray] | None = field(default=None, repr=False)
    #: the bare table top, once outlined
    bare_table: np.ndarray | None = field(default=None, repr=False)

    def _drawn(self, draw, *only, **options) -> np.ndarray:
        """``draw`` (a silhouette renderer) given this picture's camera, its arms (only those named) and the gripper openings."""
        arms = {arm: self.arms[arm] for arm in only} if only else self.arms
        return draw(self.camera, arms, self.openings, **options)

    @cached_property
    def robot(self) -> np.ndarray:
        """Pixels of the robot."""
        return self._drawn(robot_pixels)

    @cached_property
    def _held(self) -> np.ndarray:
        return self.outline_held(self)

    @property
    def held(self) -> np.ndarray | None:
        """Mask of the object held by this wrist camera's own gripper, or None as long as the gripper holds nothing."""
        outline = self.outline_held
        return outline and self._held

    @cached_property
    def blind(self) -> np.ndarray:
        """Robot pixels, plus held-object pixels when there are any."""
        over = self.held
        if over is None:
            return self.robot
        return self.robot | over

    #: the image in OpenCV's 8-bit Lab
    lab = cached_property(lambda self: cv2.cvtColor(self.image, cv2.COLOR_RGB2LAB))
    #: the arm ('left' or 'right') a part label belongs to
    arm_of = staticmethod(lambda label: label_text(label).split()[0])

    def parts(self, growth: int = 0):
        """Labels of the robot's parts (0 elsewhere), each widened by ``growth`` pixels."""
        return self._drawn(part_pixels, growth=growth)

    def arm_pixels(self, arm: str):
        return self._drawn(robot_pixels, arm)

    def fingers(self, arm: str):
        return self._drawn(finger_pixels, arm=arm)

    def nearest(self, xy) -> tuple[int, int]:
        """(row, column) of the pixel nearest xy, inside the picture."""
        column, row = (min(max(int(round(v)), 0), size - 1) for v, size in zip(xy, (self.camera.width, self.camera.height)))
        return row, column


def pictures_of(frame: Frame, openings: dict[str, float] | None = None) -> dict[str, Picture]:
    found = {}
    for cam, camera in cameras_of(frame).items():
        image = frame.images.get(cam)
        if image is not None:
            found[cam] = Picture(cam, frame.seq, camera, image, frame.arms_in_pictures, openings)
    return found


def bounds(pixels: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the pixels set, half-open: x1 and y1 lie one past the last column and row (as crop= takes them)."""
    used = [np.flatnonzero(np.any(pixels, axis=across)) for across in (0, 1)]  # columns, then rows
    return tuple(int(end(line)) + past for end, past in ((np.min, 0), (np.max, 1)) for line in used)


def bounding_solid(center, size, yaw, is_round: bool, bottom: float, top: float) -> np.ndarray:
    """Vertices (bottom ring, then top ring) of a yawed box, or of a 24-sided prism standing in for a cylinder."""
    middle = np.array([float(center[0]), float(center[1])])
    length, width = (float(v) for v in size[:2])
    ring = _circle_ring(middle, length) if is_round else _box_ring(middle, length, width, yaw)
    return _stacked(ring, bottom, top)


def _circle_ring(middle: np.ndarray, diameter: float) -> np.ndarray:
    radius, turns = 0.5 * diameter, np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    return middle + radius * np.column_stack([np.cos(turns), np.sin(turns)])


def _box_ring(middle: np.ndarray, length: float, width: float, yaw) -> np.ndarray:
    """The four corners, counter-clockwise from the one ahead and to the left of the long side."""
    turn = math.radians(yaw or 0.0)
    cos, sin = math.cos(turn), math.sin(turn)
    ahead, left = np.array([cos, sin]) * 0.5 * length, np.array([-sin, cos]) * 0.5 * width
    behind = -ahead
    return middle + np.array([ahead + left, ahead - left, behind - left, behind + left])


def _stacked(ring: np.ndarray, bottom: float, top: float) -> np.ndarray:
    """The ring at both heights, as (x, y, z) rows."""
    return np.vstack([np.column_stack([ring, np.full(len(ring), z)]) for z in (bottom, top)])


def region_of(camera: PinholeCamera, points: np.ndarray) -> tuple[np.ndarray | None, float]:
    """(mask of the image area covered by the projected hull of the points, None when fewer than three are in front of the camera; fraction of the points that project into the image)."""
    pixels, depth = camera.project(points)
    ahead = depth > spec.CAMERA_NEAR_M
    if np.count_nonzero(ahead) < 3:
        return None, 0.0
    shown = _on_picture(camera, *pixels.T) & ahead
    return _filled_hull(camera, pixels[ahead]), float(shown.mean())


def _on_picture(camera, x, y):
    """Which (x, y) lie on the picture at all: from pixel 0's outer edge to the last pixel's."""
    return (x >= -0.5) & (y >= -0.5) & (x <= camera.width - 0.5) & (y <= camera.height - 0.5)


def within(camera: PinholeCamera, pixels: np.ndarray, margin: float) -> np.ndarray:
    """Which (x, y) pixels lie ``margin`` or more inside the border pixels' centres (-0.5: anywhere on the picture)."""
    column, row = pixels[:, 0], pixels[:, 1]
    return (column >= margin) & (row >= margin) & (column <= camera.width - 1 - margin) & (row <= camera.height - 1 - margin)


def _filled_hull(camera: PinholeCamera, pixels: np.ndarray) -> np.ndarray:
    """The convex hull of (x, y) pixels drawn in a picture-sized mask (corners to a sixteenth of a pixel)."""
    canvas = np.zeros((camera.height, camera.width), np.uint8)
    corners = cv2.convexHull(np.round(pixels * 16).astype(np.int32))
    cv2.fillConvexPoly(canvas, corners, 1, cv2.LINE_8, 4)
    return canvas > 0


def share_shown(camera: PinholeCamera, points: np.ndarray, robot: np.ndarray) -> float:
    """Fraction of the projected hull's area that is in the image and not covered by ``robot``; 0 if any point is too
    near or behind the camera."""
    region = region_of(camera, points)[0]
    if region is None:
        return 0.0
    pixels, depth = camera.project(points)
    return 0.0 if np.any(depth <= spec.CAMERA_NEAR_M) else min(1.0, np.count_nonzero(region & ~robot) / max(_hull_area(pixels), 1.0))


def _hull_area(pixels: np.ndarray) -> float:
    hull = cv2.convexHull(pixels.astype(np.float32))
    return float(cv2.contourArea(hull))


def hidden_shares(camera: PinholeCamera, points: np.ndarray, robot: np.ndarray | None, nearer=()) -> dict[str, float]:
    """Of the points' hull, the shares a picture shows ('seen') and hides: past the picture's edge ('edge'), behind the robot
    ('robot'), behind the hulls of ``nearer`` solids (measured objects in front of it: 'objects').  They add up to 1: the edge's share
    from the hull's area, the others from its pixels in the picture (share_shown divides those by the area, a little more)."""
    pixels, depth = camera.project(points)
    region, _ = region_of(camera, points)
    if region is None or (depth <= spec.CAMERA_NEAR_M).any():
        return {"seen": 0.0, "edge": 1.0}
    hull = cv2.convexHull(pixels.astype(np.float32))
    frame = np.array([[-0.5, -0.5], [camera.width - 0.5, -0.5], [camera.width - 0.5, camera.height - 0.5], [-0.5, camera.height - 0.5]],
                     np.float32)
    whole = max(float(cv2.contourArea(hull)), 1e-9)
    inside = float(cv2.intersectConvexConvex(hull, frame)[0]) / whole
    robot = np.zeros_like(region) if robot is None else np.asarray(robot, bool)
    front = np.zeros_like(region)
    for solid in nearer:
        other, _ = region_of(camera, solid)
        front |= np.zeros_like(region) if other is None else other
    count = max(np.count_nonzero(region), 1)
    share = lambda pixels: round(min(inside, 1.0) * np.count_nonzero(pixels) / count, 2)  # noqa: E731
    out = {"edge": round(max(0.0, 1.0 - inside), 2), "robot": share(region & robot), "objects": share(region & ~robot & front)}
    out["seen"] = share(region & ~robot & ~front)
    return out


def box_distance(point, center, size, yaw) -> float:
    """Euclidean gap between a point and a yawed box, zero when the point is in it."""
    away = np.asarray(point, float) - np.asarray(center, float)
    turn = math.radians(yaw or 0.0)
    cos, sin = math.cos(turn), math.sin(turn)
    local = np.array([away[0] * cos + away[1] * sin, -away[0] * sin + away[1] * cos, away[2]])
    return float(np.linalg.norm(np.maximum(np.abs(local) - 0.5 * np.asarray(size, float), 0.0)))


def ray_into_box(camera: PinholeCamera, xy, fit) -> np.ndarray | None:
    """Entry point of a pixel's ray into the yawed box of a fit (slab method), or None when the ray misses it."""
    start, way = camera.ray(xy)
    into, middle, half = _box_axes(fit)
    span = _slabs(into @ (start - middle), into @ way, half)
    return start + span[0] * way if span[1] >= span[0] > 0 else None


def _box_axes(fit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rotation from world axes into the fit box's own, the box's middle, its half extents)."""
    turn = math.radians(fit.yaw or 0.0)
    cos, sin = math.cos(turn), math.sin(turn)
    rows = [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]]
    low, high = fit.bottom, fit.top
    return np.array(rows), np.array([fit.center[0], fit.center[1], 0.5 * (high + low)]), 0.5 * np.array([fit.size[0], fit.size[1], high - low])


def _slabs(origin: np.ndarray, way: np.ndarray, half: np.ndarray) -> tuple[float, float]:
    """(entry, exit) distances of a ray in box axes through the box (+-half); exit < entry: missed.  NaNs are skipped."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lower, upper = (-half - origin) / way, (half - origin) / way
    return np.nanmax(np.minimum(lower, upper)), np.nanmin(np.maximum(lower, upper))
