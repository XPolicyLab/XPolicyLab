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
