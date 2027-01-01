"""Comparing pictures: what changed between two of them, where the hands are in one.

A pixel changed when a colour channel differs by more than that camera's own noise between two still frames explains
and by more than one grey level (8-bit quantisation); a changed region counts when it covers a CHANGE_SIDE_M square at its depth; whether something arrived or
left is which picture differs more from the region's surroundings, with both differences reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import cv2
import numpy as np

from ..arms.wrist import wrist_rotation
from .hand_math import camera_points, joined_pixels, listed_text, notes_text, on_plane, plane_depth, point_text
from ..core import spec


@dataclass
class SavedView:
    """Pictures, camera poses and hand poses at one moment."""
    id: int
    step: Any
    images: dict
    infos: dict
    arms: dict  #: arm -> (at, angles, gripper)

    def __repr__(self):
        return f"Snapshot#{self.id} was taken at step {self.step} with {', '.join(self.images)}"


@dataclass
class ViewRegion:
    """A changed region in one picture."""
    cam: str
    kind: str  #: 'arrived' (now it differs more from its surroundings than before), 'left' (the reverse), 'changed'
    box: tuple
    area: int
    centroid: tuple
    xyz: Any = None
    by_hand: bool = False  #: touches where a hand moved
    t0: Any = None  #: steps after the start when the place stopped looking as at the start
    t1: Any = None  #: ... and when it settled into its final look
    order: int = 0
    was_off: float | None = None  #: mean colour difference (0..255) from its surroundings before
    now_off: float | None = None  #: ... and now
    least_px: float = 0.0  #: the area a region there needs to count

    def __repr__(self):
        number = f"#{self.order} " if self.order else ""
        where = "(no world point)" if self.xyz is None else point_text(self.xyz)
        left, upper, right, lower = self.box  # half-open, as crop= takes it (x1, y1 one past the last pixel)
        when = "" if self.t0 is None else f"  steps +{self.t0}..+{self.t1}"
        off = "" if self.was_off is None else f"  off its surroundings {self.was_off:.0f} -> {self.now_off:.0f}"
        hand = "  ⚠ touches where a hand moved (the arm, or what it carried)" if self.by_hand else ""
        return (f"{number}{self.cam} {self.kind} at {where}  centred near pixel ({self.centroid[0]:.0f}, {self.centroid[1]:.0f}), "
                f"box=({left}, {upper}, {right}, {lower}), {self.area} px{off}{when}{hand}")


class ViewDifference(list):
    """Changed regions, printed one per line."""

    def __init__(self, items=(), notes=(), steps=0, caption="Changes"):
        super().__init__(items)
        self.notes, self.steps, self.caption = list(notes), steps, caption

    @property
    def marks(self):
        """World points for robot.view(world=...)."""
        return [(r.xyz, f"{r.order or number}{r.kind[0].upper()}") for number, r in enumerate(self, 1) if r.xyz is not None]

    def __repr__(self):
        used = f"  ({self.steps} steps used)" if self.steps else ""
        return listed_text(f"{self.caption}: {len(self)} region{'' if len(self) == 1 else 's'}{used}", self, self.notes)

    __str__ = __repr__


@dataclass
class StillReport:
    still: bool
    steps: int
    changed_px: list
    notes: list = field(default_factory=list)

    def __repr__(self):
        reads = ", ".join(map(str, self.changed_px))
        return f"{'Still' if self.still else 'NOT still'} after {self.steps} steps  changed px per read: {reads}{notes_text(self.notes)}"


@dataclass
class StayReport:
    stayed: bool | None  #: None: a measurement has no reported error, so there is no margin to judge by
    shift_m: Any  #: horizontal shift of the centre
    dz_m: Any
    margin_m: float | None
    before: Any
    after: Any
    changed_share: Any = None  #: share of its outline's pixels that changed since the saved view (hands left out)
    turn_deg: Any = None
    notes: list = field(default_factory=list)

    def __repr__(self):
        text = "NOT stayed: not found where it was measured again"
        if self.shift_m is not None:
            turned = "" if self.turn_deg is None else f", grip_yaw turned {self.turn_deg:.0f}°"
            if self.stayed is None:
                verdict, margin = "UNKNOWN", "no measurement error reported to judge it by"
            else:
                verdict, margin = ("Stayed" if self.stayed else "MOVED"), f"margin {1000 * self.margin_m:.1f} mm from the measurements' errors"
            text = f"{verdict}: shifted {1000 * self.shift_m:.1f} mm ({margin}), dz {1000 * self.dz_m:+.1f} mm{turned}"
        if self.changed_share is not None:
            text += f", the pictures show {100 * self.changed_share:.0f}% of its outline changed"
        return text + notes_text(self.notes)


# -- pictures ----------------------------------------------------------------------------------------
def channel_noise(one, two) -> float:
    """the noise between two still frames: the size that fewer than one of their channel differences is expected to reach by noise
    alone (normally distributed, with the differences' own robust spread about their median - the median absolute deviation -,
    so what moves in fewer than half of the pixels does not count as noise)."""
    differences = (np.asarray(one, np.int16) - np.asarray(two, np.int16)).astype(np.float32).ravel()
    off = float(np.median(np.abs(differences - np.median(differences))))
    normal = NormalDist()
    return off / normal.inv_cdf(0.75) * normal.inv_cdf(1.0 - 0.5 / len(differences))


def change_limit(noise: float) -> float:
    """a channel difference above this is a change: the camera's noise, at least GREY_LEVEL (one 8-bit level, so that
    deterministic rendering, noise 0, does not make every difference a change)."""
    return max(float(noise), spec.GREY_LEVEL)


def camera_moved(now, then) -> bool:
    """a camera moved by more than what a settled arm stands off (STANDS_M, STANDS_RAD)."""
    shift = float(np.linalg.norm(np.subtract(now.position, then.position)))
    turn = np.asarray(now.R, float).T @ np.asarray(then.R, float)
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(turn)) - 1.0) / 2.0)))
    return shift > spec.STANDS_M or angle > spec.STANDS_RAD


def hand_moved(then, now) -> bool:
    """a hand's grasp point, angles or gripper reading changed by more than the motion layer's tolerances."""
    (at0, angles0, grip0), (at1, angles1, grip1) = then, now
    return (float(np.linalg.norm(np.subtract(at1, at0))) > spec.STANDS_M or abs(grip1 - grip0) > spec.READING_AT_GOAL
            or float(np.abs(np.subtract(angles1, angles0)).max()) > spec.SAME_DEG)


def hand_envelopes(info, hands: dict, shape) -> np.ndarray:
    """Pixels covered by the envelope of each hand ({arm: (at, angles)}), from the arm state alone: balls of HAND_RADIUS_M from
    HAND_AHEAD_M ahead of the grasp point to HAND_BEHIND_M behind it.  Points closer to the camera than that radius (the
    camera is inside the envelope: its own hand) are not drawn."""
    covered, focal = np.zeros(shape, np.uint8), float(info.K[0][0])
    for at, angles in hands.values():
        pointing = wrist_rotation(*angles)[:, 0]
        spots = np.asarray(at, float) + np.linspace(spec.HAND_AHEAD_M, -spec.HAND_BEHIND_M, spec.ENVELOPE_SAMPLES)[:, None] * pointing
        for column, row, depth in zip(*camera_points(info, spots)):
            if not np.isfinite(column) or depth <= spec.HAND_RADIUS_M:
                continue
            middle = int(np.clip(column, -1e4, 1e4)), int(np.clip(row, -1e4, 1e4))
            cv2.circle(covered, middle, int(focal * spec.HAND_RADIUS_M / depth) + 1, 1, -1)
    return covered > 0


def table_disc(info, near, radius, z, shape) -> np.ndarray:
    """Pixels whose ray meets the plane z within ``radius`` of ``near`` (x, y)."""
    xs, ys, ahead = on_plane(info, z)
    disc = ahead & (np.hypot(xs - near[0], ys - near[1]) <= radius)
    return disc[:shape[0], :shape[1]]


def changed_pixels(one, two, limit) -> np.ndarray:
    """Where the largest channel difference exceeds ``limit``, specks (single pixels) removed."""
    largest = np.abs(np.asarray(one, np.int16) - np.asarray(two, np.int16)).max(-1)
    return cv2.morphologyEx((largest > limit).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def least_region_px(info, depth: float) -> float:
    """pixels a CHANGE_SIDE_M (half the pads' length) square covers ``depth`` m from the camera: (f side / depth)^2."""
    return (float(info.K[0][0]) * spec.CHANGE_SIDE_M / float(depth)) ** 2


def regions_of(flags, info, z: float, min_px=None) -> list[tuple[np.ndarray, float]]:
    """(region, the area it needed) of the changed regions that count: at least ``min_px`` pixels when given, else a
    CHANGE_SIDE_M square at the depth of the plane z under the region (off that plane: the farthest depth in the picture)."""
    labels, pieces = joined_pixels(flags)
    if not pieces:
        return []
    depth = plane_depth(info, z)[:flags.shape[0], :flags.shape[1]] if min_px is None else None
    farthest = float(np.nanmax(depth)) if depth is not None and np.isfinite(depth).any() else None
    out = []
    for k, area in pieces:
        region = labels == k
        if min_px is not None:
            least = float(min_px)
        else:
            rows, columns = np.nonzero(region)
            middle = int(np.argmin((columns - columns.mean()) ** 2 + (rows - rows.mean()) ** 2))
            there = float(depth[rows[middle], columns[middle]])
            there = there if math.isfinite(there) else farthest
            least = 1.0 if there is None else least_region_px(info, there)
        if area >= least:
            out.append((region, least))
    return out


def widened(flags, size: int) -> np.ndarray:
    grown = flags.astype(np.uint8)
    for shape in ((1, size), (size, 1)):  # a square's dilation is a row's after a column's
        grown = cv2.dilate(grown, np.ones(shape, np.uint8))
    return grown > 0


def kind_of_change(before, after, region, changed) -> tuple[str, float | None, float | None]:
    """(kind, mean colour difference from the surroundings before, and now): 'arrived' when it differs more from its
    surroundings now, 'left' when less, 'changed' when equal or without surroundings.  The surroundings are the unchanged pixels
    nearest it, as many as it has, past the pixel its edge may fall in (GROWTH_PX)."""
    away = cv2.distanceTransform((~region).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    around = (away > spec.GROWTH_PX) & ~changed
    if not around.any():
        return "changed", None, None
    size = min(int(region.sum()), int(around.sum()))
    around &= away <= np.partition(away[around], size - 1)[size - 1]
    surroundings = np.median(np.asarray(before)[around].astype(float), 0)
    was, now = (float(np.abs(np.asarray(picture)[region].astype(float) - surroundings).max(-1).mean()) for picture in (before, after))
    kind = "arrived" if now > was else "left" if was > now else "changed"
    return kind, was, now
