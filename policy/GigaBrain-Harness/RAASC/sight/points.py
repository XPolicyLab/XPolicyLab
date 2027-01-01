"""Turning picked pixels into 3-D points.

A pixel is a ray; its depth comes from the surface seen there (``on='surface'``), from a horizontal plane (``on=`` a height),
or from the same point in a second picture (``on=(cam2, (x2, y2))``).  Each reply states the shift one pixel of picking error causes, and a pick that lands on the robot gets a warning.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from ..calls.sight_reports import PointFix, Projection, projected_pixel
from ..core import spec
from ..core.faults import BadRequest
from ..core.scene_facts import TABLE
from .cameras import PinholeCamera, cameras_of, known_camera, meet_rays
from .silhouette import robot_pixels

AREA = (TABLE.span_x, TABLE.span_y)  #: the table top


def picture_pixel(value, camera: PinholeCamera) -> tuple[float, float]:
    xy = _two_numbers(projected_pixel(value, camera.name))
    if xy is None:
        raise BadRequest("pass two numbers (x, y) for a pixel, x across the columns and y down the rows, starting at the top-left") from None
    if camera.holds(*xy):
        return xy
    raise BadRequest(f"the {camera.name} picture spans x 0..{camera.width - 1} and y 0..{camera.height - 1}; pixel ({xy[0]:.0f}, {xy[1]:.0f}) is not in it")


def _two_numbers(value) -> tuple[float, float] | None:
    """(x, y) as floats when ``value`` holds exactly two finite numbers, else None."""
    try:
        flat = np.asarray(value, float).reshape(-1)
    except (TypeError, ValueError):
        return None
    return (float(flat[0]), float(flat[1])) if flat.size == 2 and np.isfinite(flat).all() else None


def plane_mm_per_pixel(camera, point, way) -> float:
    """Millimetres the plane point (numpy, like ``way``, the ray's unit direction) shifts when the pick is off by one pixel, along
    the direction where that shift is largest."""
    return _square_span_mm(camera, point) / max(abs(float(way[2])), 1e-3)


def _square_span_mm(camera, point) -> float:
    """Millimetres one pixel spans at ``point``, square to the view."""
    return 1000.0 * float(np.linalg.norm(point - camera.position)) / camera.focal


def _rounded(point) -> tuple:
    return tuple(round(float(v), 4) for v in point)


def plane_point(camera: PinholeCamera, xy: tuple[float, float], z: float, source: str, *, table_z: float = TABLE.height,
                area: tuple | None = None) -> PointFix:
    """Intersection of the pixel's ray with the horizontal plane z, with warnings for a point below the table top or off it."""
    start, way = camera.ray(xy)
    along, miss = _to_plane(start, way, z)
    if miss is not None:
        return PointFix(None, camera.name, xy, source, warning=miss)
    point = start + along * way
    # (a grazing ray shows in mm_per_px, which carries the slope: no separate warning)
    return PointFix(_rounded(point), camera.name, xy, source, warning=_plane_doubts(point, z, table_z, area or AREA),
                    mm_per_px=round(plane_mm_per_pixel(camera, point, way), 1))


def _to_plane(start: np.ndarray, way: np.ndarray, z: float) -> tuple[float | None, str | None]:
    """(how far along the ray the plane z is, None), or (None, why the ray does not reach it in front of the camera)."""
    if abs(way[2]) < 1e-6:
        return None, "parallel ray: it never reaches that plane"
    along = (z - start[2]) / way[2]
    if along <= 0:
        return None, f"this ray reaches z = {z:.3f} only behind the camera (the plane is {'above' if z > start[2] else 'below'} it)"
    return along, None


def _plane_doubts(point: np.ndarray, z: float, table_z: float, area) -> str | None:
    """The warnings a point on a level plane gets: inside the table, off the table (``area``: its x and y extent)."""
    inside = round(z, 3) < round(table_z, 3)  # below the table top at the 3 decimals z prints in
    off = not all(low <= v <= high for v, (low, high) in zip(point, area))
    texts = [f"z = {z:.3f} would put it inside the table (its top is at {table_z:.3f})"] if inside else []
    return "; ".join(texts + ["off the table: the point is past its edges"] * off) or None


def pair_point(cams: dict[str, PinholeCamera], cam: str, xy: tuple[float, float], pair) -> PointFix:
    try:
        second, xy2 = pair
    except (TypeError, ValueError):
        raise BadRequest("on= as a second view is a camera and a pixel: on=('left_wrist', (310, 222)) is pixel (310, 222) of left_wrist") from None
    second = known_camera(second)
    if second == cam:
        raise BadRequest("pixel_to_point: the second view in on= must come from another camera than the first pixel's")
    a, b = cams[cam], cams[second]
    (start1, way1), (start2, way2) = a.ray(xy), b.ray(picture_pixel(xy2, b))
    point, gap, angle = meet_rays(start1, way1, start2, way2)
    fix = PointFix(None, cam, xy, f"the closest approach of the rays from {cam} and {second}", gap_mm=round(1000 * gap, 1), angle_deg=round(angle, 1))
    if (point - start1) @ way1 <= 0 or (point - start2) @ way2 <= 0:
        fix.warning = "behind a camera is the only place the rays come together, so the pixels show two different points"
        return fix
    sizes = [spec.pixel_size(float(np.linalg.norm(point - start)), camera.focal) for start, camera in ((start1, a), (start2, b))]
    # rays through one point, each pick off by a pixel, pass at most sqrt(2) (d1 / f1 + d2 / f2) apart
    bound = spec.ray_gap_bound(float(np.linalg.norm(point - start1)), a.focal, float(np.linalg.norm(point - start2)), b.focal)
    fix.gap_px = round(2.0 * gap / sum(sizes), 1)  # in pixels of the two cameras there (their mean)
    mm_per_px = 1000.0 * max(sizes) / max(math.sin(math.radians(angle)), 1e-3)
    fix.xyz, fix.warning = _rounded(point), _pair_doubts(gap, bound, point, mm_per_px)
    fix.mm_per_px = round(mm_per_px, 1)
    return fix


def _pair_doubts(gap: float, bound: float, point: np.ndarray, mm_per_px: float) -> str | None:
    """Why the two pixels likely show different points: rays further apart than a pixel's error explains, or a point below the
    table top by more than a pixel's worth."""
    texts = []
    if gap > bound:
        texts.append(f"the rays miss each other by {1000 * gap:.1f} mm, which a pixel of picking error per picture "
                     f"({1000 * bound:.1f} mm) does not explain, so the pixels likely show two different points")
    sunk = TABLE.height - point[2]
    if sunk > mm_per_px / 1000.0:
        texts.append(f"{1000 * sunk:.0f} mm below the table top is where the point lands, so the pixels likely show two different points")
    return "; ".join(texts) or None


def on_robot(software, cam: str, xy) -> bool:
    """True when the picked pixel lies on the robot, as drawn (grown by GROWTH_PX) for the picture it came from, i.e. that
    camera's latest one shown to the model."""
    frame = (getattr(software, "shown", None) or {}).get(cam) or software.snap
    mask = robot_pixels(cameras_of(frame)[cam], frame.arms_in_pictures, growth=spec.GROWTH_PX)
    column, row = (min(max(int(round(v)), 0), size - 1) for v, size in zip(xy, mask.shape[::-1]))
    return bool(mask[row, column])  # the pixel itself on the robot widened by GROWTH_PX (as lookout.covered_pixel)


def robot_warning(software, picks) -> str | None:
    """Text warning about picks, each (cam, xy), that landed on the robot, or None if none did."""
    hit = [cam for cam, xy in picks if on_robot(software, cam, xy)]
    if len(hit) > 1:
        return (f"the pixels picked in {hit[0]} and {hit[1]} both show the robot (arm or gripper), not the scene. "
                + " ".join(f"In {cam}: {_clear_pick(cam)}." for cam in hit))
    return f"the pixel picked in {hit[0]} shows the robot (arm or gripper), not the scene: {_clear_pick(hit[0])}" if hit else None


def _height(z) -> float:
    try:
        value = float(z)
        good = math.isfinite(value)
    except (TypeError, ValueError):
        good = False
    if not good:
        raise BadRequest("on= as a height wants metres above the world origin; the table top sits at 0.765") from None
    return value


_ON = "pixel_to_point: on= takes 'surface', a height in metres, or (cam2, (x2, y2)), the same point in another camera"


def _source(on) -> tuple[float | None, object]:
    """(height, second view) that ``on`` names: (None, None) for the surface seen there."""
    if isinstance(on, str):
        if on != "surface":
            raise BadRequest(_ON)
        return None, None
    if isinstance(on, (bool, np.bool_)):
        raise BadRequest(_ON)
    if isinstance(on, Projection):  # a pixel of a second camera, which it names
        return None, (on.cam, on)
    if isinstance(on, (list, tuple)):
        return None, on
    if isinstance(on, (numbers.Real, np.ndarray)):
        return on, None
    raise BadRequest(_ON)


def pixel_to_point(software, cam: str, xy, *, on="surface") -> PointFix:
    cam = known_camera(cam)
    cams = cameras_of(software.snap)
    xy = picture_pixel(xy, cams[cam])
    z, pair = _source(on)
    fix, also = _depth_from(software, cams, cam, xy, z, pair)
    for warning in filter(None, [robot_warning(software, [(cam, xy), *also])]):
        fix._add_warning(warning)
    return fix


def _depth_from(software, cams: dict, cam: str, xy, z, pair) -> tuple[PointFix, list]:
    """The answer from the one source given (a height, a second pixel, else perception, else the table top), and the pixels
    picked in other cameras on the way."""
    camera = cams[cam]
    if z is not None:
        height = _height(z)
        return plane_point(camera, xy, height, f"plane z = {height:.3f}"), []
    if pair is not None:
        fix, second = pair_point(cams, cam, xy, pair), known_camera(pair[0])
        return fix, [(second, picture_pixel(pair[1], cams[second]))]
    if software.scene is not None:
        return software.scene.surface_point(cam, xy), []
    guess = plane_point(camera, xy, TABLE.height, "the table top, assumed because this run has no perception")
    guess._add_warning("table top assumed. For a point on an object, pass on= its height, or on=(cam2, (x2, y2)) for a second view.")
    return guess, []


def _clear_pick(cam: str) -> str:
    """What to do about a picked pixel on the robot in this camera's picture.  A wrist camera always shows its own gripper,
    which cannot leave that view; only the other arm can."""
    if not cam.endswith("_wrist"):
        return f"take the arm shown there out of the {cam} camera's view before looking and picking again"
    own = cam.removesuffix("_wrist")
    other = "right" if own == "left" else "left"
    return (f"if it is the {own} gripper, which stays in its own {cam} picture, pick the point in a different camera's picture; "
            f"if it is the {other} arm, take that arm out of the {cam} camera's view before looking and picking again")
