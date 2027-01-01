"""Outlines as convex cones, cut exactly.

In every picture, an object is contained in the cone spanned by its outline.  The cone of the outline's convex hull is a set of planes, so where
a ray or a level plane meets the cones is computed, not searched: no grid, no probe spacing.  Sizes and heights are read from these
cones; whether two outlines match and what hides an object is asked of the outlines themselves (openspace, outline_checks).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core import spec
from .openspace import Sighting, edge_pixels

#: a pixel is in an outline by its centre, so the true edge is at most one pixel past the edge pixels' centres (EDGE_PX on
#: either side of the half-way line between the two centres)
BOUND_PX = 2.0 * spec.EDGE_PX


def _cut(sighting: Sighting, pixels: np.ndarray) -> np.ndarray:
    """Which pixels lie on the picture's edge or next to the robot: the object may go on there."""
    high, wide = sighting.mask.shape
    columns, rows = pixels.T.astype(int)
    beside = cv2.dilate(sighting.blind.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return beside[rows, columns] | (rows == 0) | (columns == 0) | (rows == high - 1) | (columns == wide - 1)


def hull_of(sighting: Sighting, outward: float) -> tuple[np.ndarray, np.ndarray]:
    """The outline's convex hull (V, 2), its edge ``outward`` pixels past the edge pixels' centres, and which of its vertices come
    from pixels where the outline is cut (the picture's edge, the robot)."""
    pixels = edge_pixels(sighting.mask)
    if not len(pixels):
        return np.zeros((0, 2)), np.zeros(0, bool)
    corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float) * outward
    around = (pixels[:, None, :] + corners[None, :, :]).reshape(-1, 2)
    order = cv2.convexHull(around.astype(np.float32), returnPoints=False).ravel()
    return around[order], _cut(sighting, pixels)[order // len(corners)]


@dataclass
class Cone:
    """Half spaces ``normals @ p <= offsets`` that hold the object one outline shows."""

    normals: np.ndarray
    offsets: np.ndarray

    @classmethod
    def of(cls, sighting: Sighting, outward: float = BOUND_PX) -> "Cone":
        hull, cut = hull_of(sighting, outward)
        if len(hull) < 3:
            return cls(np.zeros((0, 3)), np.zeros(0))
        camera = sighting.camera
        ways = camera.rays(hull)
        normals = np.cross(ways, np.roll(ways, -1, axis=0))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        inward = camera.rays(hull.mean(axis=0)[None, :])[0]
        normals *= -np.sign(normals @ inward)[:, None]
        normals = normals[~(cut | np.roll(cut, -1))]  # where the outline is cut the object may go on past its hull's edge
        return cls(normals, normals @ camera.position)

    def upright(self, low: float, high: float) -> "Cone":
        """D  The half spaces that hold the points whose whole column between two heights lies in this one (a plane holds a column that it
        holds both ends of)."""
        level = self.normals * np.array([1.0, 1.0, 0.0])
        return Cone(level, self.offsets - np.maximum(self.normals[:, 2] * low, self.normals[:, 2] * high))


def together(cones) -> Cone:
    return Cone(np.concatenate([c.normals for c in cones]), np.concatenate([c.offsets for c in cones]))


def through(start: np.ndarray, ways: np.ndarray, cone: Cone, low: float, high: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where rays enter and leave the part of ``cone`` between two heights, and which rays meet it."""
    slope, room = ways @ cone.normals.T, cone.offsets - cone.normals @ start
    with np.errstate(divide="ignore", invalid="ignore"):
        meets = room / slope
        ends = (np.array([low, high])[:, None] - start[2]) / ways[None, :, 2]
    far = np.where(slope > 0, meets, np.inf).min(axis=1, initial=np.inf)
    near = np.where(slope < 0, meets, -np.inf).max(axis=1, initial=-np.inf)
    never = ((slope == 0) & (room < 0)).any(axis=1)
    near = np.maximum(np.maximum(near, np.nanmin(ends, axis=0)), spec.CAMERA_NEAR_M)
    far = np.minimum(far, np.nanmax(ends, axis=0))
    return near, far, (near <= far) & ~never


def nearest(start: np.ndarray, ways: np.ndarray, cone: Cone, near: np.ndarray, far: np.ndarray) -> np.ndarray:
    """Where between two distances each ray is the least outside ``cone`` (past its farthest plane).  That is convex along a ray: the
    stretch is cut down by thirds."""
    slope, offset = ways @ cone.normals.T, cone.normals @ start - cone.offsets
    for _ in range(40 if cone.normals.size else 0):  # 1 m to less than a thousandth of a millimetre
        a, b = near + (far - near) / 3.0, far - (far - near) / 3.0
        lower = (slope * a[:, None] + offset).max(axis=1) <= (slope * b[:, None] + offset).max(axis=1)
        near, far = np.where(lower, near, a), np.where(lower, b, far)
    return near


def clipped(polygon: np.ndarray, normals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """A convex polygon (N, 2) cut by half planes ``normals @ p <= offsets``."""
    for normal, offset in zip(normals, offsets):
        past = polygon @ normal - offset
        if len(polygon) and past.max() <= 0.0:
            continue
        kept = past <= 0.0
        if not kept.any():
            return np.zeros((0, 2))
        after, past_after = np.roll(polygon, -1, axis=0), np.roll(past, -1)
        crosses = kept != np.roll(kept, -1)
        share = past / np.where(crosses, past - past_after, 1.0)
        corners = polygon + (after - polygon) * share[:, None]
        polygon = np.stack([polygon, corners], axis=1).reshape(-1, 2)[np.stack([kept, crosses], axis=1).ravel()]
    return polygon


def half_planes(polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The half planes that bound a convex polygon."""
    along = np.roll(polygon, -1, axis=0) - polygon
    along = along[np.linalg.norm(along, axis=1) > 0]
    corners = polygon[np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1) > 0]
    normals = np.column_stack([along[:, 1], -along[:, 0]])
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = np.einsum("ij,ij->i", normals, corners)
    flip = (normals @ polygon.mean(axis=0) > offsets)[:, None]
    normals = np.where(flip, -normals, normals)
    return normals, np.einsum("ij,ij->i", normals, corners)


def _room(cone: Cone, around: np.ndarray, z: float) -> bool:
    """Whether the cones leave room at a height, inside the polygon ``around``."""
    return bool(len(clipped(around, cone.normals[:, :2], cone.offsets - cone.normals[:, 2] * z)))


def _last_room(cone: Cone, around: np.ndarray, inside: float, outside: float) -> float:
    """The height farthest from ``inside`` (where the cones leave room) towards ``outside`` that still leaves room.  The shared part
    of convex cones is convex, so its heights are one interval: halved."""
    if _room(cone, around, outside):
        return outside
    for _ in range(20):  # 0.5 m to less than a thousandth of a millimetre
        middle = 0.5 * (inside + outside)
        inside, outside = (middle, outside) if _room(cone, around, middle) else (inside, middle)
    return inside


def highest_point(cone: Cone, around: np.ndarray, inside: float, high: float) -> float:
    return _last_room(cone, around, inside, high)


def lowest_point(cone: Cone, around: np.ndarray, low: float, inside: float) -> float:
    return _last_room(cone, around, inside, low)
