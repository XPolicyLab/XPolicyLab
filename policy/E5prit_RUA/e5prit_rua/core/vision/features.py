"""Geometric feature extraction: occlusion masks, recess profiling, and planar outlines."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from e5prit_rua.core.robot.schema import CameraFrame, Observation
from e5prit_rua.core.vision import multiview
from e5prit_rua.core.vision.models import VisionError

if TYPE_CHECKING:
    from e5prit_rua.core.vision.estimator import SceneEstimator

EXTREME_HEADINGS_DEG = (0, 45, 90, 135, 180, 225, 270, 315)
MAX_JAW_HALF_GAP_M: float = 0.044
PALM_START_M: float = 0.00
PALM_END_M: float = 0.072
FINGER_START_M: float = 0.068
FINGER_END_M: float = 0.160

_PROXIMAL_PARTS = frozenset({"base", "upper_arm", "forearm", "wrist", "palm"})


def _fmt_xyz(xy: Sequence[float] | np.ndarray, z_val: float) -> list[float]:
    return [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(z_val), 4)]


def _luma_gray(rgb: np.ndarray) -> np.ndarray:
    buf = np.asarray(rgb, dtype=np.float32)
    return buf[..., 0] * 0.299 + buf[..., 1] * 0.587 + buf[..., 2] * 0.114


def arm_body_capsules(
    model: Any,
    obs: Observation,
    arm: str,
) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Construct approximate link and finger capsules in world space from forward kinematics."""
    if arm not in obs.arms:
        return []
    arm_st = obs.arms[arm]
    _, joint_pts, _ = model.fk_frames(arm, arm_st.joints)
    root_xyz = model.base_transforms[arm][:3, 3]
    ee_origin = arm_st.ee_pose.position
    ee_axes = arm_st.ee_pose.rotation()
    fwd, lat = ee_axes[:, 0], ee_axes[:, 1]

    meas_open = float(np.clip(arm_st.gripper_opening, 0.0, 1.0))
    cmd_open = float(np.clip(arm_st.gripper_command, 0.0, 1.0))
    padded_open = max(meas_open, min(1.0, meas_open + 0.08)) if cmd_open < 0.25 else max(meas_open, cmd_open)
    jaw_offset = lat * (MAX_JAW_HALF_GAP_M * padded_open)
    jaw_base = ee_origin + fwd * FINGER_START_M
    jaw_tip = ee_origin + fwd * FINGER_END_M

    return [
        ("base", root_xyz, joint_pts[1], 0.048),
        ("upper_arm", joint_pts[1], joint_pts[2], 0.040),
        ("forearm", joint_pts[2], joint_pts[3], 0.036),
        ("wrist", joint_pts[3], ee_origin, 0.036),
        ("palm", ee_origin + fwd * PALM_START_M, ee_origin + fwd * PALM_END_M, 0.040),
        ("finger_pos", jaw_base + jaw_offset, jaw_tip + jaw_offset, 0.017),
        ("finger_neg", jaw_base - jaw_offset, jaw_tip - jaw_offset, 0.017),
    ]


def _gather_capsule_samples(
    model: Any,
    obs: Observation,
    frame_name: str,
    samples_per_cap: int,
) -> tuple[list[np.ndarray], list[tuple[int, int, float, float]]]:
    is_wrist_cam = frame_name.endswith("_wrist")
    carrier = frame_name.split("_", 1)[0] if is_wrist_cam else None
    interp_t = np.linspace(0.0, 1.0, samples_per_cap, dtype=np.float64)[:, None]
    chunks: list[np.ndarray] = []
    spans: list[tuple[int, int, float, float]] = []
    cursor = 0
    for side in ("left", "right"):
        if side not in obs.arms:
            continue
        for label, start_p, end_p, rad_m in arm_body_capsules(model, obs, side):
            if carrier == side and label in _PROXIMAL_PARTS:
                continue
            near_clip = 0.042 if carrier == side else 0.025
            line_pts = start_p[None, :] + interp_t * (end_p - start_p)[None, :]
            chunks.append(line_pts)
            spans.append((cursor, samples_per_cap, float(rad_m), near_clip))
            cursor += samples_per_cap
    return chunks, spans


def _rasterize_chain(
    painter: ImageDraw.ImageDraw,
    seg_uv: np.ndarray,
    seg_z: np.ndarray,
    rad_m: float,
    near_clip: float,
    focal_px: float,
    pad_px: float,
    img_w: int,
    img_h: int,
) -> None:
    max_rad = float(max(img_w, img_h))
    prior: tuple[float, float, float] | None = None
    for idx in range(seg_uv.shape[0]):
        depth_val = float(seg_z[idx])
        px_u, px_v = float(seg_uv[idx, 0]), float(seg_uv[idx, 1])
        finite_ok = math.isfinite(depth_val) and math.isfinite(px_u) and math.isfinite(px_v)
        if not finite_ok or depth_val < near_clip:
            prior = None
            continue
        rad_px = min(max_rad, (rad_m * focal_px) / depth_val + pad_px)
        if px_u + rad_px >= 0.0 and px_u - rad_px < img_w and px_v + rad_px >= 0.0 and px_v - rad_px < img_h:
            painter.ellipse((px_u - rad_px, px_v - rad_px, px_u + rad_px, px_v + rad_px), fill=255)
        if prior is not None:
            prev_u, prev_v, prev_r = prior
            env_r = max(rad_px, prev_r)
            in_view = (
                max(px_u, prev_u) + env_r >= 0.0
                and min(px_u, prev_u) - env_r < img_w
                and max(px_v, prev_v) + env_r >= 0.0
                and min(px_v, prev_v) - env_r < img_h
            )
            if in_view:
                dx, dy = px_u - prev_u, px_v - prev_v
                seg_len = math.hypot(dx, dy)
                if seg_len > 1e-3:
                    nx, ny = -dy / seg_len, dx / seg_len
                    corners = (
                        (prev_u + nx * prev_r, prev_v + ny * prev_r),
                        (px_u + nx * rad_px, px_v + ny * rad_px),
                        (px_u - nx * rad_px, px_v - ny * rad_px),
                        (prev_u - nx * prev_r, prev_v - ny * prev_r),
                    )
                    painter.polygon(corners, fill=255)
        prior = (px_u, px_v, rad_px)


def render_robot_mask(
    model: Any,
    obs: Observation,
    frame: CameraFrame,
    *,
    margin_px: int | None = None,
    samples_per_capsule: int = 7,
) -> np.ndarray:
    """Project manipulator capsules onto ``frame`` and rasterize an exclusion bitmap."""
    img_h, img_w = frame.shape
    blank = np.zeros((img_h, img_w), dtype=bool)
    if frame.intrinsics is None or frame.extrinsics is None:
        return blank
    chunks, spans = _gather_capsule_samples(model, obs, frame.name, max(3, int(samples_per_capsule)))
    if not chunks:
        return blank
    is_wrist = frame.name.endswith("_wrist")
    pad = float(int(margin_px) if margin_px is not None else (6 if is_wrist else 4))
    intr = np.asarray(frame.intrinsics, dtype=np.float64)
    focal_px = (float(intr[0, 0]) + float(intr[1, 1])) * 0.5
    uv_all, z_all = multiview.project_world_points(frame.intrinsics, frame.extrinsics, np.vstack(chunks))
    bitmap = Image.new("L", (img_w, img_h), 0)
    painter = ImageDraw.Draw(bitmap)
    for start, count, rad_m, near_clip in spans:
        stop = start + count
        _rasterize_chain(
            painter,
            uv_all[start:stop],
            z_all[start:stop],
            rad_m,
            near_clip,
            focal_px,
            pad,
            img_w,
            img_h,
        )
    return np.asarray(bitmap, dtype=np.uint8) > 0


def pixel_on_robot(
    model: Any,
    obs: Observation,
    frame: CameraFrame,
    u: float,
    v: float,
    *,
    radius_px: int = 2,
) -> bool:
    """Test whether pixel ``(u, v)`` or its local window lands on the projected robot."""
    occ = render_robot_mask(model, obs, frame, margin_px=2)
    img_h, img_w = occ.shape
    col = int(np.clip(round(float(u)), 0, img_w - 1))
    row = int(np.clip(round(float(v)), 0, img_h - 1))
    if occ[row, col]:
        return True
    patch = occ[max(0, row - radius_px) : min(img_h, row + radius_px + 1), max(0, col - radius_px) : min(img_w, col + radius_px + 1)]
    return float(patch.mean()) >= 0.4


def _cavity_via_depth(
    filled: np.ndarray,
    eroded: np.ndarray,
    z_grid: np.ndarray,
    rim_z: float,
) -> tuple[np.ndarray, float | None]:
    rim_pixels = filled & np.isfinite(z_grid) & (z_grid >= rim_z - 0.012)
    if int(np.count_nonzero(rim_pixels)) < 12:
        return np.zeros(filled.shape, dtype=bool), None
    ry, rx = np.nonzero(rim_pixels)
    rim_poly = multiview.convex_hull_2d(np.column_stack((rx.astype(np.float64), ry.astype(np.float64))))
    ey, ex = np.nonzero(eroded)
    inside = multiview.points_in_convex_hull(
        rim_poly,
        np.column_stack((ex.astype(np.float64), ey.astype(np.float64))),
        margin=-1.5,
    )
    cavity = np.zeros(filled.shape, dtype=bool)
    cavity[ey[inside], ex[inside]] = True
    sunken = cavity & np.isfinite(z_grid) & (z_grid <= rim_z - 0.008)
    if int(np.count_nonzero(sunken)) < 16:
        return np.zeros(filled.shape, dtype=bool), None
    return sunken, float(np.percentile(z_grid[sunken], 15))


def _cavity_via_shading(rgb: np.ndarray, eroded: np.ndarray) -> np.ndarray | None:
    luma = _luma_gray(rgb)
    samples = luma[eroded]
    if samples.size < 24:
        return None
    q25 = float(np.percentile(samples, 25))
    mid = float(np.median(samples))
    shaded = eroded & (luma <= q25) & (luma < mid - 12.0)
    if int(np.count_nonzero(shaded)) < 12:
        return None
    return multiview.largest_component(shaded)


def _classify_opening(has_hole: bool, inner_box: multiview.OrientedBox2D) -> str:
    if has_hole:
        return "through_aperture"
    denom = max(inner_box.width, 1e-4)
    if inner_box.length / denom >= 2.2:
        return "elongated_slot"
    if abs(inner_box.length - inner_box.width) <= 0.25 * max(inner_box.length, 1e-4):
        return "circular_recess"
    return "rectangular_recess"


def analyze_recess(
    estimator: SceneEstimator,
    obs: Observation,
    query: str,
    *,
    camera: str = "head",
    pixel: Sequence[float] | None = None,
    support_z: float | None = None,
    min_score: float = 0.35,
) -> dict[str, Any]:
    """Measure outer footprint, rim height, wall thickness, and opening geometry of a recess."""
    prepared, det_mask = estimator.prepare_mask(
        obs,
        camera,
        query,
        pixel=pixel,
        support_z=support_z,
        min_score=min_score,
    )
    frame = prepared.frame
    assert frame.intrinsics is not None and frame.extrinsics is not None

    main_blob = multiview.largest_component(det_mask.binary)
    solid = multiview.fill_mask_holes(main_blob)
    holes = solid & ~main_blob
    inner_core = multiview.binary_erode(solid, 3)
    if not np.any(inner_core):
        inner_core = solid

    rows, cols = np.nonzero(solid)
    if rows.size < 12:
        raise VisionError("recess mask too small for geometric analysis")
    raw_d = prepared.depth[rows, cols]
    good_d = np.isfinite(raw_d) & (raw_d > 0.04) & (raw_d < 2.2)
    if int(good_d.sum()) < 12:
        raise VisionError("insufficient valid depth inside recess mask")

    cloud = multiview.unproject_depth_pixels(
        frame.intrinsics,
        frame.extrinsics,
        rows[good_d],
        cols[good_d],
        raw_d[good_d],
    )
    z_grid = np.full(frame.shape, np.nan, dtype=np.float64)
    z_grid[rows[good_d], cols[good_d]] = cloud[:, 2]
    rim_z = float(np.percentile(cloud[:, 2], 90))
    outer_box = multiview.min_area_rect_2d(cloud[:, :2])

    base_z = float(prepared.support_z)
    cavity_mask, depth_floor = _cavity_via_depth(solid, inner_core, z_grid, rim_z)
    floor_seen = depth_floor is not None
    floor_z = depth_floor if depth_floor is not None else base_z

    has_big_hole = int(np.count_nonzero(holes)) >= 12
    if int(np.count_nonzero(cavity_mask)) < 16 and has_big_hole:
        cavity_mask = holes
        hole_z = z_grid[holes]
        hole_z = hole_z[np.isfinite(hole_z)]
        if hole_z.size >= 8:
            floor_z = float(np.percentile(hole_z, 25))
            floor_seen = True

    if int(np.count_nonzero(cavity_mask)) < 16:
        shaded = _cavity_via_shading(frame.rgb, inner_core)
        if shaded is not None:
            cavity_mask = shaded
            floor_seen = False

    inner_box = outer_box
    if int(np.count_nonzero(cavity_mask)) >= 12:
        cy, cx = np.nonzero(cavity_mask)
        src, dirs = multiview.world_rays(frame.intrinsics, frame.extrinsics, cx.astype(np.float64), cy.astype(np.float64))
        hits, ok = multiview.ray_plane_intersect(src, dirs, (0.0, 0.0, rim_z), (0.0, 0.0, 1.0))
        if int(ok.sum()) >= 6:
            inner_box = multiview.min_area_rect_2d(hits[ok, :2])

    wall_m = max(0.0, 0.25 * ((outer_box.length - inner_box.length) + (outer_box.width - inner_box.width)))
    depth_m = max(0.0, rim_z - (floor_z if floor_seen else base_z))
    avg_inner_r = 0.25 * (inner_box.length + inner_box.width)
    return {
        "status": "measured",
        "kind": _classify_opening(has_big_hole, inner_box),
        "camera": frame.name,
        "obs_id": obs.obs_id,
        "center_xyz": _fmt_xyz(inner_box.center, rim_z),
        "outer_center_xyz": _fmt_xyz(outer_box.center, rim_z),
        "rim_z": round(rim_z, 4),
        "floor_z": round(floor_z, 4),
        "floor_observable": bool(floor_seen),
        "depth_m": round(depth_m, 4),
        "wall_thickness_m": round(wall_m, 4),
        "outer_length_m": round(float(outer_box.length), 4),
        "outer_width_m": round(float(outer_box.width), 4),
        "inner_length_m": round(float(inner_box.length), 4),
        "inner_width_m": round(float(inner_box.width), 4),
        "inner_radius_m": round(float(avg_inner_r), 4),
        "long_axis_deg": round(float(inner_box.angle_deg), 2),
        "slot_length_m": round(float(inner_box.length), 4),
        "slot_width_m": round(float(inner_box.width), 4),
    }


def _triangle_area(left_p: np.ndarray, mid_p: np.ndarray, right_p: np.ndarray) -> float:
    det = (mid_p[0] - left_p[0]) * (right_p[1] - left_p[1]) - (right_p[0] - left_p[0]) * (mid_p[1] - left_p[1])
    return abs(float(det)) * 0.5


def dominant_vertices(polygon: np.ndarray, keep: int) -> np.ndarray:
    """Prune a closed 2D loop down to ``keep`` vertices by removing smallest-area corners."""
    ring = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    target = max(3, int(keep))
    remaining = list(range(ring.shape[0]))
    while len(remaining) > target:
        count = len(remaining)
        costs = [
            _triangle_area(ring[remaining[idx - 1]], ring[remaining[idx]], ring[remaining[(idx + 1) % count]])
            for idx in range(count)
        ]
        remaining.pop(int(np.argmin(costs)))
    return np.asarray(remaining, dtype=np.intp)


def _vertex_bend_deg(left_p: np.ndarray, mid_p: np.ndarray, right_p: np.ndarray) -> float:
    v1 = left_p - mid_p
    v2 = right_p - mid_p
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    cosine = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _bisector_inward(
    left_p: np.ndarray,
    mid_p: np.ndarray,
    right_p: np.ndarray,
    center_xy: np.ndarray,
) -> np.ndarray:
    e1 = left_p - mid_p
    e2 = right_p - mid_p
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-9)
    e2 = e2 / max(float(np.linalg.norm(e2)), 1e-9)
    to_center = center_xy - mid_p
    inward = e1 + e2
    if float(np.linalg.norm(inward)) < 1e-6:
        inward = to_center
    inward = inward / max(float(np.linalg.norm(inward)), 1e-9)
    return -inward if float(np.dot(inward, to_center)) < 0.0 else inward


def _grid_footprint_area(samples_xy: np.ndarray, hull: np.ndarray) -> float:
    if samples_xy.shape[0] < 3:
        return 0.0
    origin = hull.min(axis=0)
    span = float(np.max(hull.max(axis=0) - origin))
    step = max(span / 60.0, 1e-4)
    cells = np.floor((samples_xy - origin) / step).astype(np.int64)
    unique_bins = len({(int(r), int(c)) for r, c in cells})
    return unique_bins * step * step


def _project_xy_pixel(
    intr: np.ndarray,
    ext: np.ndarray,
    xy: np.ndarray,
    plane_z: float,
) -> list[float]:
    uv, depth = multiview.project_world_points(intr, ext, np.array([[xy[0], xy[1], plane_z]], dtype=np.float64))
    if float(depth[0]) <= 0.0:
        return [float("nan"), float("nan")]
    return [round(float(uv[0, 0]), 1), round(float(uv[0, 1]), 1)]


def _pixel_in_mask(px_xy: list[float], mask: np.ndarray) -> bool:
    if not (math.isfinite(px_xy[0]) and math.isfinite(px_xy[1])):
        return False
    col, row = int(round(px_xy[0])), int(round(px_xy[1]))
    h_m, w_m = mask.shape
    return 0 <= row < h_m and 0 <= col < w_m and bool(mask[row, col])


def _outline_corners(
    verts: np.ndarray,
    edge_xy: np.ndarray,
    edge_px: np.ndarray,
    center_xy: np.ndarray,
    solid_mask: np.ndarray,
    intr: np.ndarray,
    ext: np.ndarray,
    plane_z: float,
    inset_m: float,
) -> list[dict[str, Any]]:
    total = verts.shape[0]
    entries: list[dict[str, Any]] = []
    for idx in range(total):
        prev_v, cur_v, next_v = verts[idx - 1], verts[idx], verts[(idx + 1) % total]
        nearest = int(np.argmin(np.sum((edge_xy - cur_v) ** 2, axis=1)))
        inner_pt = cur_v + _bisector_inward(prev_v, cur_v, next_v, center_xy) * inset_m
        inner_px = _project_xy_pixel(intr, ext, inner_pt, plane_z)
        delta = cur_v - center_xy
        entries.append({
            "index": idx,
            "xyz": _fmt_xyz(cur_v, plane_z),
            "pixel": [float(edge_px[nearest, 0]), float(edge_px[nearest, 1])],
            "heading_from_centroid_deg": round(math.degrees(math.atan2(delta[1], delta[0])), 1),
            "interior_angle_deg": round(_vertex_bend_deg(prev_v, cur_v, next_v), 1),
            "inset_xyz": _fmt_xyz(inner_pt, plane_z),
            "inset_pixel": inner_px,
            "inset_in_mask": _pixel_in_mask(inner_px, solid_mask),
        })
    return entries


def _heading_extrema(edge_xy: np.ndarray, edge_px: np.ndarray, plane_z: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for deg in EXTREME_HEADINGS_DEG:
        rad = math.radians(deg)
        axis = np.array((math.cos(rad), math.sin(rad)), dtype=np.float64)
        best = int(np.argmax(edge_xy @ axis))
        out[str(deg)] = {
            "xyz": _fmt_xyz(edge_xy[best], plane_z),
            "pixel": [float(edge_px[best, 0]), float(edge_px[best, 1])],
        }
    return out


def _box_summary(rect: multiview.OrientedBox2D, plane_z: float) -> dict[str, Any]:
    rad = math.radians(rect.angle_deg)
    ux = np.array((math.cos(rad), math.sin(rad)), dtype=np.float64)
    uy = np.array((-ux[1], ux[0]), dtype=np.float64)
    half_l, half_w = 0.5 * rect.length, 0.5 * rect.width
    quad = [rect.center + sx * half_l * ux + sy * half_w * uy for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    return {
        "center_xyz": _fmt_xyz(rect.center, plane_z),
        "length_m": round(float(rect.length), 4),
        "width_m": round(float(rect.width), 4),
        "long_axis_deg": round(float(rect.angle_deg), 2),
        "corners_xyz": [_fmt_xyz(pt, plane_z) for pt in quad],
    }


def extract_planar_outline(
    mask: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    plane_z: float,
    *,
    max_corners: int = 8,
    inset_m: float = 0.02,
) -> dict[str, Any]:
    """Intersect a 2D mask silhouette with ``z = plane_z`` and describe corners, extrema, and box."""
    clean = multiview.largest_component(multiview.fill_mask_holes(np.asarray(mask, dtype=bool)))
    if int(clean.sum()) < 30:
        raise ValueError("mask too small for an outline")

    rim_rows, rim_cols = np.nonzero(clean & ~multiview.binary_erode(clean, 1))
    rim_src, rim_dirs = multiview.world_rays(intrinsics, extrinsics, rim_cols.astype(np.float64), rim_rows.astype(np.float64))
    plane_anchor = (0.0, 0.0, float(plane_z))
    rim_hits, rim_ok = multiview.ray_plane_intersect(rim_src, rim_dirs, plane_anchor)
    if int(rim_ok.sum()) < 10:
        raise ValueError("outline does not intersect the plane in front of the camera")
    edge_xy = rim_hits[rim_ok, :2]
    edge_px = np.column_stack((rim_cols, rim_rows))[rim_ok]

    in_rows, in_cols = np.nonzero(clean)
    stride = max(1, int(math.sqrt(in_rows.size / 4000.0)))
    in_src, in_dirs = multiview.world_rays(
        intrinsics,
        extrinsics,
        in_cols[::stride].astype(np.float64),
        in_rows[::stride].astype(np.float64),
    )
    in_hits, in_ok = multiview.ray_plane_intersect(in_src, in_dirs, plane_anchor)
    samples_xy = in_hits[in_ok, :2]
    center_xy = samples_xy.mean(axis=0) if samples_xy.size else edge_xy.mean(axis=0)

    hull = multiview.convex_hull_2d(edge_xy)
    picked = dominant_vertices(hull, max_corners) if hull.shape[0] > max_corners else np.arange(hull.shape[0])
    box = multiview.min_area_rect_2d(hull)
    shifted = np.roll(hull, -1, axis=0)
    area_m2 = 0.5 * abs(float(np.sum(hull[:, 0] * shifted[:, 1] - shifted[:, 0] * hull[:, 1])))
    fill_ratio = float(np.clip(_grid_footprint_area(samples_xy, hull) / max(area_m2, 1e-9), 0.0, 1.0))

    return {
        "plane_z": round(float(plane_z), 4),
        "centroid_xyz": _fmt_xyz(center_xy, plane_z),
        "hull_area_m2": round(area_m2, 5),
        "solidity": round(fill_ratio, 3),
        "oriented_box": _box_summary(box, plane_z),
        "corners": _outline_corners(
            hull[picked], edge_xy, edge_px, center_xy, clean, intrinsics, extrinsics, float(plane_z), float(inset_m)
        ),
        "extremes": _heading_extrema(edge_xy, edge_px, plane_z),
        "boundary_points": int(edge_xy.shape[0]),
    }
