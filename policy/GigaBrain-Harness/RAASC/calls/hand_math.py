"""Facts of the hand and geometry shared by the calls.

The hand's numbers come from core/spec.py (single source); the table height from core/scene_facts.py.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..arms.branches import exact_joints
from ..arms.kinematics import arm_model
from ..arms.solver import joint_travel, travel_weights
from ..arms.wrist import wrist_rotation
from .motion_reports import xyz_text
from ..core import spec
from ..core.frames import make_pose
from ..core.scene_facts import TABLE

PAD_AT_ZERO, PAD_PER_OPENING = spec.PAD_FREE  #: the free pad-gap line: gap (m) = PAD_AT_ZERO + PAD_PER_OPENING * opening
PAD_MOST = spec.OPEN_GAP_M  #: the pad gap fully open
#: how far a pad reaches across the pointing axis either way; the fingertips beyond the grasp point
PAD_ACROSS, TIPS_BEYOND = spec.PAD_ACROSS_M, spec.TIPS_BEYOND
#: table top height (m): core/spec.py TABLE_HEIGHT, 0.765 (RoboDojo default.yml)
TABLE_HEIGHT = TABLE.height

#: numbers the composite calls' docstrings cite, generated from core/spec.py (the docstrings use ``{name}``)
DOC_NUMBERS = {
    "open_cm": f"{100 * spec.OPEN_GAP_M:.1f}",
    "step_s": f"{spec.ACTION_SECONDS:.2f}",
    "stands_mm": f"{1000 * spec.STANDS_M:.0f}",
    "arrived_mm": f"{1000 * spec.ARRIVED_M:.1f}",
    "arrived_behind_mm": f"{1000 * spec.ARRIVED_BEHIND_M:.1f}",
    "arrived_across_mm": f"{1000 * spec.ARRIVED_ACROSS_M:.1f}",
    "rotate_deg": f"{spec.ROTATE_STEP_DEG:.1f}",
    "pace_deg": f"{math.degrees(spec.SPEED_STEP_RAD):.1f}",
    "slow_deg": f"{math.degrees(spec.SLOW_STEP_RAD):.1f}",
    "off_line_mm": f"{1000 * spec.OFF_LINE_USUAL_M:.0f}",
    "tips_mm": f"{1000 * spec.TIPS_BEYOND:.1f}",
    "pad_across_mm": f"{1000 * spec.PAD_ACROSS_M:.1f}",
    "pad_behind_mm": f"{1000 * spec.PAD_BEHIND_M:.1f}",
    "grasp_below_mm": f"{1000 * spec.GRASP_BELOW_TOP_M:.1f}",
    "change_side_mm": f"{1000 * spec.CHANGE_SIDE_M:.1f}",
    "finger_mm": f"{1000 * spec.FINGER_THICK_M:.0f}",
    "yaw_grid": f"{spec.YAW_GRID_DEG:.1f}",
    "noise_hold": str(spec.NOISE_HOLD_ACTIONS),
}


def numbered(function):
    """Fill a docstring's ``{name}`` fields from DOC_NUMBERS (the numbers come from the code, not from text)."""
    function.__doc__ = function.__doc__.format(**DOC_NUMBERS)
    return function


def by_travel(arm: str, joints, poses) -> list[int]:
    """The ``poses`` (point, pitch, yaw, roll) some joint set in the joint ranges reaches, by the least joint travel there from
    ``joints`` (as arms/poses.py Offers orders its yaws); dry runs decide."""
    model, q = arm_model(arm), np.asarray(joints, float)
    if not poses:
        return []
    weights = travel_weights(model, q)
    answers, reaches = exact_joints(model, [make_pose(wrist_rotation(*angles), point) for point, *angles in poses])
    travels = [min((joint_travel(q, a, weights) for a, ok in zip(found, there) if ok and model.allowed(a)), default=None)
               for found, there in zip(answers, reaches)]
    return [k for _, k in sorted((travel, k) for k, travel in enumerate(travels) if travel is not None)]


# -- names and numbers -------------------------------------------------------------------------------
def wrist_camera(name: str) -> str:
    return f"{name}_wrist" if name in ("left", "right") else name


def other_arm(arm: str) -> str:
    return "left" if arm != "left" else "right"


def floats(values) -> tuple:
    return tuple(float(v) for v in values)


point_text = xyz_text  #: "(x, y, z)" to the millimetre, as the motion reports print points


def notes_text(notes) -> str:
    return "".join(f"\n  note: {n}" for n in notes)


def listed_text(head: str, items, notes) -> str:
    """A list report's text: its head line, then each item's repr and each note on a line of its own."""
    return head + "".join(f"\n  {item!r}" for item in items) + notes_text(notes)


def _given_mm(located, name: str) -> float:
    return getattr(located, name, None) or 0.0


def error_m(located) -> float | None:
    """A measurement's own reported error (m), or None when perception reported none."""
    reported = getattr(located, "err_mm", None)
    return None if reported is None else float(reported) / 1000.0


def place_error_m(located) -> float | None:
    """The error of its place alone (m): err_mm holds shape_mm as well, which makes what avoids it larger, not smaller."""
    error = error_m(located)
    shape = shape_m(located)
    return None if error is None else math.sqrt(max(error * error - shape * shape, 0.0))


def shape_m(located) -> float:
    """How far it may reach past its footprint (m)."""
    return _given_mm(located, "shape_mm") / 1000.0


def top_error_m(located) -> float:
    """Added to a measured top for passing over it (m): its place's error (place_error_m; shape_mm is how far it reaches sideways,
    not up) and a pixel's height there.  The top is the least height the outlines prove, so a pointed top or a thin rod (too few
    pixels wide to be read) can still stand higher.
    The two are bounds, not standard deviations, so they are added: at worst both are reached at once, and the sum still covers
    it."""
    return (place_error_m(located) or 0.0) + _given_mm(located, "top_err_mm") / 1000.0


# -- the hand ----------------------------------------------------------------------------------------
def pad_gap(opening: float) -> float:
    """Gap between the pads at a free opening (core/spec.py pad_gap), 0 when they touch."""
    return spec.pad_gap(reading=float(opening), squeezing=False)


def opening_for(gap: float) -> float:
    """The free opening whose pad gap is ``gap`` (0..1)."""
    return max(0.0, min(1.0, (float(gap) - PAD_AT_ZERO) / PAD_PER_OPENING))


def closing_direction(yaw: float, pitch: float = 90.0) -> np.ndarray:
    """Horizontal unit vector along which the fingers close for ``yaw`` and ``pitch``."""
    way = wrist_rotation(pitch, float(yaw), 0.0)[:2, 1]
    return way / np.linalg.norm(way)


# -- vectors -----------------------------------------------------------------------------------------
def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, float)
    size = float(np.linalg.norm(vector))
    if size < 1e-12:
        raise ValueError("zero-length direction")
    return vector / size


def half_turns(degrees: float) -> float:
    """Equivalent of ``degrees`` from -180 inclusive to 180 exclusive."""
    return (float(degrees) + 180.0) % 360.0 - 180.0


def mod_180(degrees: float) -> float:
    """``degrees`` in [-90, 90): for directions without a sense."""
    return (degrees + 90.0) % 180.0 - 90.0


def heading_of(way) -> float:
    return math.degrees(math.atan2(float(way[1]), float(way[0])))


def turn_2d(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    out = np.empty((2, 2))
    out[0] = math.cos(angle), -math.sin(angle)
    out[1] = -out[0, 1], out[0, 0]  # the second row is the first turned a quarter: (sin, cos)
    return out


def turn_about_z(degrees: float) -> np.ndarray:
    out = np.eye(3)
    out[:2, :2] = turn_2d(degrees)
    return out


def turn_about(axis, degrees: float) -> np.ndarray:
    x, y, z = unit(axis)
    angle = math.radians(degrees)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


# -- cameras -----------------------------------------------------------------------------------------
def _lens(info):
    (fx, _, cx), (_, fy, cy) = info.K[0], info.K[1]
    return float(fx), float(fy), float(cx), float(cy)


def pixel_rays(info, columns, rows) -> np.ndarray:
    """For pixels of a camera report, the world-frame direction each one looks along."""
    fx, fy, cx, cy = _lens(info)
    local = np.stack([(np.asarray(columns, float) - cx) / fx, -(np.asarray(rows, float) - cy) / fy, -np.ones(np.shape(columns), float)], -1)
    return local @ np.asarray(info.R, float).T


def picture_rays(info) -> np.ndarray:
    return pixel_rays(info, *np.indices((int(info.height), int(info.width)))[::-1])  # columns, then rows


def on_plane(info, z: float):
    """For every pixel where its ray meets the plane z (x, y), and whether that is in front."""
    rays, start = picture_rays(info), np.asarray(info.position, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (float(z) - start[2]) / rays[..., 2]
    return start[0] + along * rays[..., 0], start[1] + along * rays[..., 1], np.isfinite(along) & (along > 0)


def plane_depth(info, z: float) -> np.ndarray:
    """For every pixel the distance from the camera to where its ray meets the plane z; nan where it does not (behind)."""
    rays, start = picture_rays(info), np.asarray(info.position, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (float(z) - start[2]) / rays[..., 2]
    distance = along * np.linalg.norm(rays, axis=-1)
    return np.where(np.isfinite(along) & (along > 0), distance, np.nan)


def camera_points(info, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(column, row, depth) of world points (..., 3); wrong behind the camera (depth <= 0)."""
    local = (np.asarray(points, float) - np.asarray(info.position, float)) @ np.asarray(info.R, float)
    fx, fy, cx, cy = _lens(info)
    depth = -local[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return cx + fx * local[..., 0] / depth, cy - fy * local[..., 1] / depth, depth


def joined_pixels(flags: np.ndarray):
    """8-connected pieces: (labels, [(label, area), ...])."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(flags.astype(np.uint8), connectivity=8)
    return labels, [(k, int(stats[k, cv2.CC_STAT_AREA])) for k in range(1, count)]


# -- measured objects --------------------------------------------------------------------------------
class Footprint:
    """What a measured object covers on the table: a rectangle, or a disc."""

    def __init__(self, located):
        self.center = np.asarray(located.center_xyz[:2], float)
        length, width = floats(located.size[:2])
        self.radius = self.half = self.along = None
        self.err, grow = place_error_m(located), shape_m(located)
        if located.grip_yaw is None or getattr(located, "round", False):
            self.radius = 0.5 * max(length, width) + grow
        else:
            narrow = closing_direction(located.grip_yaw)
            self.along = np.array([-narrow[1], narrow[0]])
            self.half = (0.5 * length + grow, 0.5 * width + grow)

    def distance(self, points) -> np.ndarray:
        """From xy points, 0 inside."""
        away = np.asarray(points, float).reshape(-1, 2) - self.center
        if self.radius is not None:
            return np.maximum(0.0, np.linalg.norm(away, axis=1) - self.radius)
        across = np.array([-self.along[1], self.along[0]])
        beyond = [np.maximum(np.abs(away @ way) - half, 0.0) for way, half in zip((self.along, across), self.half)]
        return np.hypot(*beyond)
