"""How low a hand comes: its wrist, camera and fingers, and the measured Thing it holds, as points.

The shape is that of the meshes the robot mask is drawn from (``assets/robot_model.npz``, see
vision/robotmask.py), kept in the grasp frame: x where the fingers point, y the way they close, the
grasp point at the origin."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

#: what the meshes of the hand are called in a result
PARTS = {"link6": "wrist", "camera_base": "wrist camera", "camera": "wrist camera", "link7": "fingers",
         "link8": "fingers"}


@dataclass(frozen=True, eq=False)
class Hand:
    points: np.ndarray  # (n, 3), with the fingers closed
    slide: np.ndarray  # (n, 3): how each moves per metre of finger travel (0: it is not on a finger)
    names: tuple  # of the parts
    part: np.ndarray  # (n,): index into names

    def at(self, pose: np.ndarray, gap: float) -> np.ndarray:
        """The points in the world with the hand at grasp pose ``pose``, its pads ``gap`` (m) apart."""
        return put(self.points + 0.5 * gap * self.slide, pose)


@dataclass(frozen=True)
class Lowest:
    """The lowest point of a hand, and of what it holds, at a pose."""

    z: float | None = None
    part: str = ""
    under: str = ""  # a note, when something that is over the table would be inside it
    by_held: bool = False  # that is the measured Thing it holds
    hand_z: float | None = None  # where the lowest point is the held Thing's: the hand's own,
    hand_part: str = ""  # and which part of it


def put(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return points @ pose[:3, :3].T + pose[:3, 3]


@lru_cache(maxsize=4)
def load_hand(path: Path, grasp_reach: float) -> Hand:
    data = np.load(path, allow_pickle=False)
    finger = {str(link): k for k, link in enumerate(data["finger_links"])}
    points, slides, part = [], [], []
    names = tuple(dict.fromkeys(PARTS.values()))
    for i, name in enumerate(data["part_names"]):
        if str(name) not in PARTS:
            continue
        start, count = int(data["vertex_start"][i]), int(data["vertex_count"][i])
        p = data["vertices"][start:start + count].astype(float)
        slide = np.zeros(3)
        if str(name) in finger:
            origin = data["finger_origins"][finger[str(name)]]
            p = p @ origin[:3, :3].T + origin[:3, 3]
            slide = origin[:3, :3] @ data["finger_axes"][finger[str(name)]]
        points.append(p - [grasp_reach, 0.0, 0.0])
        slides.append(np.tile(slide, (count, 1)))
        part.append(np.full(count, names.index(PARTS[str(name)])))
    return Hand(np.concatenate(points), np.concatenate(slides), names, np.concatenate(part))


@dataclass(frozen=True, eq=False)
class Skin:
    """Points all over the surface of the hand, at most about a centimetre apart: nothing wider than that passes between them."""

    points: np.ndarray  # as in Hand
    slide: np.ndarray

    at = Hand.at


@lru_cache(maxsize=4)
def load_skin(path: Path, grasp_reach: float, apart: float = 0.01) -> Skin:
    data, hand = np.load(path, allow_pickle=False), load_hand(path, grasp_reach)
    points, slides, first = [], [], 0
    for i, name in enumerate(data["part_names"]):
        if str(name) not in PARTS:
            continue
        count = int(data["vertex_count"][i])
        p, slide = hand.points[first:first + count], hand.slide[first]
        first += count
        start, faces = int(data["face_start"][i]), int(data["face_count"][i])
        corners = data["faces"][start:start + faces].astype(int)
        triangles = p[corners]
        found = [p]
        cuts = np.ceil(np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max(axis=1) / apart).astype(int)
        for n in np.unique(cuts[cuts > 1]):
            u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n, indexing="ij")
            u, v = u[u + v <= 1.0 + 1e-9][:, None], v[u + v <= 1.0 + 1e-9][:, None]
            t = triangles[cuts == n][:, None]
            found.append((t[:, :, 0] * (1 - u - v) + t[:, :, 1] * u + t[:, :, 2] * v).reshape(-1, 3))
        found = np.concatenate(found)
        found = found[np.unique(np.round(found / (0.6 * apart)).astype(int), axis=0, return_index=True)[1]]
        points.append(found)
        slides.append(np.tile(slide, (len(found), 1)))
    return Skin(np.concatenate(points), np.concatenate(slides))


def depth_in(points: np.ndarray, boxes: np.ndarray) -> float:
    """How deep the deepest of ``points`` lies inside one of the upright ``boxes`` (n, 2, 3) (m; negative: outside all)."""
    inside = np.minimum(points[:, None] - boxes[None, :, 0], boxes[None, :, 1] - points[:, None]).min(axis=2)
    return float(inside.max())


def filled(corners: np.ndarray, apart: float = 0.015) -> np.ndarray:
    """Points through the volume of a box given by its corners as :func:`box_points` gives them (of a round thing, between
    its top and bottom)."""
    half = len(corners) // 2
    low, high = corners[:half], corners[half:]
    n = max(2, math.ceil(float(np.linalg.norm(high[0] - low[0])) / apart) + 1)
    if half == 4:
        a = max(2, math.ceil(float(np.linalg.norm(low[2] - low[0])) / apart) + 1)
        b = max(2, math.ceil(float(np.linalg.norm(low[1] - low[0])) / apart) + 1)
        u, v = (g.reshape(-1, 1) for g in np.meshgrid(np.linspace(0, 1, a), np.linspace(0, 1, b), indexing="ij"))
        flat = low[0] + u * (low[2] - low[0]) + v * (low[1] - low[0])
    else:
        middle = low.mean(axis=0)
        flat = np.concatenate([middle + r * (low - middle) for r in (0.0, 0.33, 0.67, 1.0)])
    return np.concatenate([flat + t * (high[0] - low[0]) for t in np.linspace(0.0, 1.0, n)])


def box_points(solid) -> np.ndarray:
    """The corners of a measured Thing (motion.driver.Solid); of a round one, points round its top and bottom."""
    if solid.round:
        turns = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        flat = solid.half[0] * np.stack([np.cos(turns), np.sin(turns)], axis=1)
    else:
        h = math.radians(solid.heading)
        long, wide = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        flat = np.array([i * solid.half[0] * long + j * solid.half[1] * wide for i in (-1, 1) for j in (-1, 1)])
    flat = flat + np.asarray(solid.center, float)
    return np.concatenate([np.column_stack([flat, np.full(len(flat), z)]) for z in (solid.bottom, solid.top)])
