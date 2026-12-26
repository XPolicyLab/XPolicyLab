"""Multi-view camera projection, planar geometry, morphology, and epipolar matching."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence

import numpy as np

from e5prit_rua.core.robot.schema import CameraFrame

_NEIGHBORS_4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_MIN_Z_VALID = 0.05
_PATCH_RADIUS = 4
_MIN_PATCH_NORM = 12.0


@dataclass(frozen=True)
class OrientedBox2D:
    """Minimum-area 2D enclosing box specified by centroid, spans, and heading."""

    center: np.ndarray
    length: float
    width: float
    angle_deg: float


def _require_vec(seq: Sequence[float] | np.ndarray, dim: int, label: str) -> np.ndarray:
    vec = np.asarray(seq, dtype=np.float64).reshape(-1)
    if vec.size != dim or not np.all(np.isfinite(vec)):
        raise ValueError(f"{label} must be a finite {dim}-vector")
    return vec


def _fold_axis_90(deg: float) -> float:
    wrapped = (float(deg) + 180.0) % 360.0 - 180.0
    if wrapped == -180.0:
        wrapped = 180.0
    if wrapped <= -90.0:
        return wrapped + 180.0
    if wrapped > 90.0:
        return wrapped - 180.0
    return wrapped


def _pair_cross_2d(origin: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    dx1 = first[0] - origin[0]
    dy1 = first[1] - origin[1]
    dx2 = second[0] - origin[0]
    dy2 = second[1] - origin[1]
    return float(dx1 * dy2 - dy1 * dx2)


def _crop_active_bounds(binary: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(binary)
    if ys.size == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _flood_collect(
    grid: np.ndarray,
    visited: np.ndarray,
    seed_r: int,
    seed_c: int,
    *,
    match_value: bool,
    record_coords: bool,
) -> list[tuple[int, int]]:
    rows, cols = grid.shape
    queue: deque[tuple[int, int]] = deque([(seed_r, seed_c)])
    visited[seed_r, seed_c] = True
    collected: list[tuple[int, int]] = []
    while queue:
        cur_r, cur_c = queue.popleft()
        if record_coords:
            collected.append((cur_r, cur_c))
        for dr, dc in _NEIGHBORS_4:
            nr, nc = cur_r + dr, cur_c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                if bool(grid[nr, nc]) == match_value:
                    visited[nr, nc] = True
                    queue.append((nr, nc))
    return collected


def _morph_pass(binary: np.ndarray, passes: int, combiner: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    grid = np.asarray(binary, dtype=bool)
    steps = int(passes)
    if steps <= 0 or grid.size == 0:
        return grid.copy()
    cur = grid.copy()
    for _ in range(steps):
        canvas = np.pad(cur, 1, mode="constant", constant_values=False)
        acc = canvas[1:-1, 1:-1].copy()
        for row_off in (0, 1, 2):
            r_end = canvas.shape[0] - 2 + row_off
            for col_off in (0, 1, 2):
                if row_off == 1 and col_off == 1:
                    continue
                c_end = canvas.shape[1] - 2 + col_off
                acc = combiner(acc, canvas[row_off:r_end, col_off:c_end])
        cur = acc
    return cur


def binary_dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Expand foreground pixels with ``radius`` square 3x3 dilation passes."""
    return _morph_pass(mask, radius, np.logical_or)


def binary_erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Shrink foreground pixels with ``radius`` square 3x3 erosion passes."""
    return _morph_pass(mask, radius, np.logical_and)


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Close enclosed background pockets via exterior flood traversal."""
    binary = np.asarray(mask, dtype=bool)
    if binary.shape[0] == 0 or binary.shape[1] == 0:
        return binary.copy()
    bounds = _crop_active_bounds(binary)
    if bounds is None:
        return binary.copy()
    r0, r1, c0, c1 = bounds
    framed = np.pad(binary[r0:r1, c0:c1], 1, mode="constant", constant_values=False)
    seen = np.zeros(framed.shape, dtype=bool)
    _flood_collect(framed, seen, 0, 0, match_value=False, record_coords=False)
    result = binary.copy()
    result[r0:r1, c0:c1] = ~seen[1:-1, 1:-1]
    return result


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep solely the largest 4-connected foreground region in ``mask``."""
    binary = np.asarray(mask, dtype=bool)
    bounds = _crop_active_bounds(binary)
    if bounds is None:
        return binary.copy()
    r0, r1, c0, c1 = bounds
    patch = binary[r0:r1, c0:c1]
    seen = np.zeros(patch.shape, dtype=bool)
    winner: list[tuple[int, int]] = []
    for row in range(patch.shape[0]):
        for col in range(patch.shape[1]):
            if patch[row, col] and not seen[row, col]:
                island = _flood_collect(patch, seen, row, col, match_value=True, record_coords=True)
                if len(island) > len(winner):
                    winner = island
    kept = np.zeros(binary.shape, dtype=bool)
    if winner:
        coords = np.asarray(winner, dtype=np.intp)
        kept[coords[:, 0] + r0, coords[:, 1] + c0] = True
    return kept


def _trace_chain(ordered: Sequence[np.ndarray]) -> list[np.ndarray]:
    chain: list[np.ndarray] = []
    for pt in ordered:
        while len(chain) >= 2 and _pair_cross_2d(chain[-2], chain[-1], pt) <= 0.0:
            chain.pop()
        chain.append(pt)
    return chain


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Return CCW boundary vertices of the 2D convex hull via monotone chains."""
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if xy.shape[0] <= 2:
        return xy.copy()
    indices = np.lexsort((xy[:, 1], xy[:, 0]))
    sorted_xy = xy[indices]
    bottom = _trace_chain(sorted_xy)
    top = _trace_chain(sorted_xy[::-1])
    return np.asarray(bottom[:-1] + top[:-1], dtype=np.float64)


def _ccw_unit_edges(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if poly.shape[0] < 3:
        return None
    shifted = np.roll(poly, -1, axis=0)
    signed_area2 = float(np.sum(poly[:, 0] * shifted[:, 1] - shifted[:, 0] * poly[:, 1]))
    if signed_area2 < 0.0:
        poly = poly[::-1]
        shifted = np.roll(poly, -1, axis=0)
    vectors = shifted - poly
    lengths = np.linalg.norm(vectors, axis=1)
    active = lengths > 1e-12
    if int(active.sum()) < 3:
        return None
    return poly[active], vectors[active], lengths[active]


def points_in_convex_hull(
    hull: np.ndarray,
    points: np.ndarray,
    *,
    margin: float = 0.0,
) -> np.ndarray:
    """Evaluate membership of 2D query points against a convex polygon with tolerance."""
    queries = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if queries.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    prepared = _ccw_unit_edges(np.asarray(hull, dtype=np.float64).reshape(-1, 2))
    if prepared is None:
        return np.zeros(queries.shape[0], dtype=bool)
    verts, edge_vecs, edge_lens = prepared
    inv_len = 1.0 / edge_lens
    normals = np.column_stack((-edge_vecs[:, 1] * inv_len, edge_vecs[:, 0] * inv_len))
    rhs = np.einsum("ij,ij->i", normals, verts)
    clearance = queries @ normals.T - rhs[None, :]
    threshold = -float(margin) - 1e-12
    return np.all(clearance >= threshold, axis=1)


def point_in_convex_hull(hull: np.ndarray, point: Sequence[float], *, margin: float = 0.0) -> bool:
    """Check whether one 2D point falls inside (or within ``margin`` of) ``hull``."""
    single = np.asarray(point, dtype=np.float64).reshape(1, 2)
    return bool(points_in_convex_hull(hull, single, margin=margin)[0])


def min_area_rect_2d(points: np.ndarray) -> OrientedBox2D:
    """Find the minimum-area enclosing rectangle aligned with convex hull edges."""
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    count = xy.shape[0]
    if count == 0:
        raise ValueError("min_area_rect_2d requires non-empty points")
    if count == 1:
        return OrientedBox2D(center=xy[0].copy(), length=0.0, width=0.0, angle_deg=0.0)
    boundary = convex_hull_2d(xy)
    if boundary.shape[0] < 2:
        return OrientedBox2D(center=xy.mean(axis=0), length=0.0, width=0.0, angle_deg=0.0)

    edge_deltas = np.roll(boundary, -1, axis=0) - boundary
    min_area = math.inf
    chosen = OrientedBox2D(center=xy.mean(axis=0), length=0.0, width=0.0, angle_deg=0.0)
    for delta in edge_deltas:
        span = float(np.linalg.norm(delta))
        if span < 1e-12:
            continue
        axis_a = delta / span
        axis_b = np.array([-axis_a[1], axis_a[0]], dtype=np.float64)
        proj_a = boundary @ axis_a
        proj_b = boundary @ axis_b
        lo_a, hi_a = float(proj_a.min()), float(proj_a.max())
        lo_b, hi_b = float(proj_b.min()), float(proj_b.max())
        ext_a, ext_b = hi_a - lo_a, hi_b - lo_b
        cand_area = ext_a * ext_b
        if cand_area >= min_area:
            continue
        min_area = cand_area
        mid = 0.5 * (lo_a + hi_a) * axis_a + 0.5 * (lo_b + hi_b) * axis_b
        major, minor, heading_vec = (ext_a, ext_b, axis_a) if ext_a >= ext_b else (ext_b, ext_a, axis_b)
        heading_deg = _fold_axis_90(math.degrees(math.atan2(heading_vec[1], heading_vec[0])))
        chosen = OrientedBox2D(center=mid, length=float(major), width=float(minor), angle_deg=float(heading_deg))
    return chosen


def camera_rays(k: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Construct unnormalized optical rays for column indices ``u`` and row indices ``v``."""
    cols = np.asarray(u, dtype=np.float64).reshape(-1)
    rows = np.asarray(v, dtype=np.float64).reshape(-1)
    inv_fx, inv_fy = 1.0 / float(k[0, 0]), 1.0 / float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    return np.column_stack(((cols - cx) * inv_fx, (rows - cy) * inv_fy, np.ones(cols.size, dtype=np.float64)))


def unproject_depth_pixels(
    k: np.ndarray,
    t_cam_to_world: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    depths_z: np.ndarray,
) -> np.ndarray:
    """Back-project pixel indices and optical depths into 3D world coordinates."""
    local_rays = camera_rays(k, cols, rows)
    z_col = np.asarray(depths_z, dtype=np.float64).reshape(-1, 1)
    local_xyz = local_rays * z_col
    return local_xyz @ t_cam_to_world[:3, :3].T + t_cam_to_world[:3, 3]


def world_rays(
    k: np.ndarray,
    t_cam_to_world: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform pixel coordinates into world camera origin and unit ray directions."""
    local_rays = camera_rays(k, u, v)
    rot_cw = t_cam_to_world[:3, :3]
    world_dirs = local_rays @ rot_cw.T
    lengths = np.maximum(np.linalg.norm(world_dirs, axis=1, keepdims=True), 1e-12)
    return t_cam_to_world[:3, 3].copy(), world_dirs / lengths


def project_world_points(
    k: np.ndarray,
    t_cam_to_world: np.ndarray,
    pts_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D world points into pixel coordinates and optical-axis depths."""
    world_arr = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    shifted = world_arr - t_cam_to_world[:3, 3]
    cam_xyz = np.linalg.solve(t_cam_to_world[:3, :3], shifted.T).T
    depth_z = cam_xyz[:, 2]
    denom = np.where(np.abs(depth_z) > 1e-9, depth_z, np.nan)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    px_u = fx * (cam_xyz[:, 0] / denom) + cx
    px_v = fy * (cam_xyz[:, 1] / denom) + cy
    return np.column_stack((px_u, px_v)), depth_z


def ray_plane_intersect(
    origin: np.ndarray,
    rays: np.ndarray,
    plane_point: Sequence[float] | np.ndarray,
    plane_normal: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect world-frame rays against a plane, flagging forward non-grazing hits."""
    orig = _require_vec(origin, 3, "origin")
    dirs = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    anchor = _require_vec(plane_point, 3, "plane_point")
    raw_n = _require_vec(plane_normal, 3, "plane_normal")
    n_len = float(np.linalg.norm(raw_n))
    if n_len < 1e-12:
        raise ValueError("plane_normal must be non-zero")
    unit_n = raw_n / n_len
    slope = dirs @ unit_n
    offset = float(np.dot(anchor - orig, unit_n))
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = offset / slope
    hits_ok = np.isfinite(dist) & (np.abs(slope) > 1e-6) & (dist > 1e-4)
    world_hits = np.full((dirs.shape[0], 3), np.nan, dtype=np.float64)
    world_hits[hits_ok] = orig + dist[hits_ok, None] * dirs[hits_ok]
    return world_hits, hits_ok


def _skew_gap(
    point_xyz: np.ndarray,
    anchors: list[np.ndarray],
    unit_dirs: list[np.ndarray],
) -> float:
    if len(anchors) == 2:
        base_sep = anchors[1] - anchors[0]
        cross_d = np.cross(unit_dirs[0], unit_dirs[1])
        cross_norm = float(np.linalg.norm(cross_d))
        if cross_norm > 1e-9:
            return abs(float(np.dot(base_sep, cross_d))) / cross_norm
        return float(np.linalg.norm(np.cross(base_sep, unit_dirs[0])))
    residuals = [
        float(np.linalg.norm((point_xyz - src) - np.dot(point_xyz - src, vec) * vec))
        for src, vec in zip(anchors, unit_dirs)
    ]
    return 2.0 * max(residuals)


def _max_pair_angle_deg(unit_dirs: list[np.ndarray]) -> float:
    widest = 0.0
    total = len(unit_dirs)
    for first in range(total):
        for second in range(first + 1, total):
            dot_abs = float(np.clip(abs(np.dot(unit_dirs[first], unit_dirs[second])), 0.0, 1.0))
            deg = math.degrees(math.acos(dot_abs))
            if deg > widest:
                widest = deg
    return widest


def triangulate_rays(
    origins: Sequence[np.ndarray],
    directions: Sequence[np.ndarray],
) -> tuple[np.ndarray, float, float]:
    """Estimate least-squares 3D intersection of 2+ unit world rays with residual gap and angle."""
    if len(origins) < 2 or len(origins) != len(directions):
        raise ValueError("triangulation requires at least 2 rays")
    anchors = [_require_vec(src, 3, "origin") for src in origins]
    unit_dirs: list[np.ndarray] = []
    for raw_d in directions:
        vec = _require_vec(raw_d, 3, "direction")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            raise ValueError("ray direction has zero norm")
        unit_dirs.append(vec / norm)

    lhs = np.zeros((3, 3), dtype=np.float64)
    rhs = np.zeros(3, dtype=np.float64)
    ident = np.eye(3, dtype=np.float64)
    for src, vec in zip(anchors, unit_dirs):
        perp = ident - np.outer(vec, vec)
        lhs += perp
        rhs += perp @ src
    if np.linalg.cond(lhs) > 1e8:
        raise ValueError("rays are nearly parallel; triangulation is ill-conditioned")
    est_xyz = np.linalg.solve(lhs, rhs)
    if any(float(np.dot(est_xyz - src, vec)) <= 0.0 for src, vec in zip(anchors, unit_dirs)):
        raise ValueError("triangulated point lies behind a camera")
    return est_xyz, float(_skew_gap(est_xyz, anchors, unit_dirs)), float(_max_pair_angle_deg(unit_dirs))


def _ransac_plane_mask(pts: np.ndarray, iterations: int, tol_m: float) -> np.ndarray:
    gen = np.random.default_rng(0)
    count = pts.shape[0]
    best_mask = np.zeros(count, dtype=bool)
    best_hits = 0
    for _ in range(iterations):
        pick = gen.choice(count, size=3, replace=False)
        a, b, c = pts[pick]
        cand_n = np.cross(b - a, c - a)
        cand_len = float(np.linalg.norm(cand_n))
        if cand_len < 1e-9:
            continue
        unit_n = cand_n / cand_len
        support = np.abs((pts - a) @ unit_n) <= tol_m
        hits = int(support.sum())
        if hits > best_hits:
            best_hits = hits
            best_mask = support
    return best_mask


def fit_plane(
    points: np.ndarray,
    *,
    max_iters: int = 80,
    inlier_tol_m: float = 0.008,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a plane via deterministic RANSAC followed by SVD orthogonal regression."""
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    finite_mask = np.all(np.isfinite(cloud), axis=1)
    clean_pts = cloud[finite_mask]
    if clean_pts.shape[0] < 3:
        raise ValueError("fit_plane requires at least 3 finite 3D points")

    seed_inliers = _ransac_plane_mask(clean_pts, max_iters, inlier_tol_m)
    subset = clean_pts[seed_inliers] if int(seed_inliers.sum()) >= 3 else clean_pts
    origin = subset.mean(axis=0)
    _, _, vh = np.linalg.svd(subset - origin, full_matrices=False)
    plane_n = vh[-1]
    if plane_n[2] < 0.0:
        plane_n = -plane_n
    plane_n = plane_n / max(float(np.linalg.norm(plane_n)), 1e-12)
    mask_out = np.zeros(cloud.shape[0], dtype=bool)
    mask_out[finite_mask] = np.abs((clean_pts - origin) @ plane_n) <= inlier_tol_m
    return origin, plane_n, mask_out


def _luma_plane(rgb: np.ndarray) -> np.ndarray:
    img = np.asarray(rgb, dtype=np.float32)
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def _edge_strength(luma: np.ndarray) -> np.ndarray:
    dx = np.zeros_like(luma)
    dy = np.zeros_like(luma)
    dx[:, 1:-1] = (luma[:, 2:] - luma[:, :-2]) * 0.5
    dy[1:-1, :] = (luma[2:, :] - luma[:-2, :]) * 0.5
    return np.hypot(dx, dy)


def _interp_bilinear(plane: np.ndarray, cols: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = plane.shape
    inside = (cols >= 0.0) & (cols <= width - 1.001) & (rows >= 0.0) & (rows <= height - 1.001)
    x0 = np.clip(np.floor(cols).astype(np.intp), 0, width - 2)
    y0 = np.clip(np.floor(rows).astype(np.intp), 0, height - 2)
    fx = np.clip(cols - x0, 0.0, 1.0)
    fy = np.clip(rows - y0, 0.0, 1.0)
    top = plane[y0, x0] * (1.0 - fx) + plane[y0, x0 + 1] * fx
    bot = plane[y0 + 1, x0] * (1.0 - fx) + plane[y0 + 1, x0 + 1] * fx
    return top * (1.0 - fy) + bot * fy, inside


def _unit_patch(luma: np.ndarray, u: float, v: float, radius: int = _PATCH_RADIUS) -> np.ndarray | None:
    height, width = luma.shape
    row_c, col_c = int(round(v)), int(round(u))
    if row_c < radius or row_c + radius >= height or col_c < radius or col_c + radius >= width:
        return None
    window = luma[row_c - radius : row_c + radius + 1, col_c - radius : col_c + radius + 1].ravel()
    zero_mean = window - float(window.mean())
    mag = float(np.linalg.norm(zero_mean))
    if mag < _MIN_PATCH_NORM:
        return None
    return zero_mean / mag


def _score_warped_zncc(
    template_unit: np.ndarray,
    target_luma: np.ndarray,
    uv_pts: np.ndarray,
    *,
    jac_u: np.ndarray | None = None,
    jac_v: np.ndarray | None = None,
    radius: int = _PATCH_RADIUS,
) -> np.ndarray:
    count = uv_pts.shape[0]
    corr = np.full(count, -1.0, dtype=np.float32)
    height, width = target_luma.shape
    span = np.arange(-radius, radius + 1, dtype=np.float64)
    gx, gy = np.meshgrid(span, span)
    ox, oy = gx.ravel()[None, :], gy.ravel()[None, :]

    if jac_u is not None and jac_v is not None:
        sample_u = uv_pts[:, 0:1] + jac_u[:, 0:1] * ox + jac_v[:, 0:1] * oy
        sample_v = uv_pts[:, 1:2] + jac_u[:, 1:2] * ox + jac_v[:, 1:2] * oy
        norm_u = np.linalg.norm(jac_u, axis=1)
        norm_v = np.linalg.norm(jac_v, axis=1)
        usable = (
            (norm_u >= 0.20) & (norm_u <= 4.5)
            & (norm_v >= 0.20) & (norm_v <= 4.5)
            & (sample_u.min(axis=1) >= 1.0) & (sample_u.max(axis=1) <= width - 2.0)
            & (sample_v.min(axis=1) >= 1.0) & (sample_v.max(axis=1) <= height - 2.0)
        )
    else:
        sample_u = uv_pts[:, 0:1] + ox
        sample_v = uv_pts[:, 1:2] + oy
        usable = (
            (uv_pts[:, 0] >= radius + 1) & (uv_pts[:, 0] <= width - radius - 2)
            & (uv_pts[:, 1] >= radius + 1) & (uv_pts[:, 1] <= height - radius - 2)
        )

    keep_idx = np.nonzero(usable)[0]
    if keep_idx.size == 0:
        return corr
    sampled, _ = _interp_bilinear(target_luma, sample_u[keep_idx], sample_v[keep_idx])
    centered = sampled - sampled.mean(axis=1, keepdims=True)
    mags = np.linalg.norm(centered, axis=1)
    textured = mags >= _MIN_PATCH_NORM
    if np.any(textured):
        corr[keep_idx[textured]] = (centered[textured] @ template_unit) / mags[textured]
    return corr


def _project_ray_triplet(
    src: CameraFrame,
    dst: CameraFrame,
    u: float,
    v: float,
    depths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    triplet = camera_rays(
        src.intrinsics,
        np.array([u, u + 1.0, u], dtype=np.float64),
        np.array([v, v, v + 1.0], dtype=np.float64),
    )
    rot_s = src.extrinsics[:3, :3]
    trans_s = src.extrinsics[:3, 3]
    d_col = depths[:, None]
    pts_c = (d_col * triplet[0][None, :]) @ rot_s.T + trans_s
    pts_du = (d_col * triplet[1][None, :]) @ rot_s.T + trans_s
    pts_dv = (d_col * triplet[2][None, :]) @ rot_s.T + trans_s
    uv_c, z_dst = project_world_points(dst.intrinsics, dst.extrinsics, pts_c)
    uv_du, _ = project_world_points(dst.intrinsics, dst.extrinsics, pts_du)
    uv_dv, _ = project_world_points(dst.intrinsics, dst.extrinsics, pts_dv)
    return uv_c, z_dst, uv_du - uv_c, uv_dv - uv_c


def _compose_depth_sweep(lo: float, hi: float, hint: float | None) -> np.ndarray:
    if hint is not None and math.isfinite(hint) and lo <= hint <= hi:
        narrow = np.linspace(max(lo, 0.72 * hint), min(hi, 1.32 * hint), 65)
        wide = np.linspace(lo, hi, 49)
        return np.unique(np.concatenate((narrow, wide)))
    return np.linspace(lo, hi, 96)


def _apply_exclude_mask(uv: np.ndarray, mask: np.ndarray | None, keep: np.ndarray) -> np.ndarray:
    if mask is None or not np.any(keep):
        return keep
    h_m, w_m = mask.shape
    cx = np.clip(np.round(uv[:, 0]).astype(np.intp), 0, w_m - 1)
    ry = np.clip(np.round(uv[:, 1]).astype(np.intp), 0, h_m - 1)
    return keep & ~mask[ry, cx]


def _peak_with_parabola(depths: np.ndarray, scores: np.ndarray) -> tuple[int, float, float]:
    idx = int(np.argmax(scores))
    peak = float(scores[idx])
    est_z = float(depths[idx])
    if 0 < idx < depths.size - 1 and scores[idx - 1] > 0.0 and scores[idx + 1] > 0.0:
        left_s, right_s = float(scores[idx - 1]), float(scores[idx + 1])
        curv = left_s - 2.0 * peak + right_s
        if abs(curv) > 1e-6:
            shift = float(np.clip(0.5 * (left_s - right_s) / curv, -0.5, 0.5))
            est_z = float(depths[idx] + shift * float(depths[1] - depths[0]))
    return idx, peak, est_z


def _score_epipolar_grid(
    patch_unit: np.ndarray,
    src: CameraFrame,
    dst: CameraFrame,
    dst_luma: np.ndarray,
    u: float,
    v: float,
    depths: np.ndarray,
    exclude: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    uv_proj, z_proj, jac_u, jac_v = _project_ray_triplet(src, dst, u, v, depths)
    keep = _apply_exclude_mask(uv_proj, exclude, np.isfinite(z_proj) & (z_proj > _MIN_Z_VALID))
    scores = np.full(depths.size, -1.0, dtype=np.float32)
    if np.any(keep):
        scores[keep] = _score_warped_zncc(
            patch_unit,
            dst_luma,
            uv_proj[keep],
            jac_u=jac_u[keep],
            jac_v=jac_v[keep],
        )
    return scores, uv_proj, keep


def _reverse_epipolar_check(
    src: CameraFrame,
    dst: CameraFrame,
    src_luma: np.ndarray,
    dst_luma: np.ndarray,
    pt_world: np.ndarray,
    cutoff_zncc: float,
    max_gap_m: float,
) -> tuple[float, float] | None:
    uv_dst, z_dst = project_world_points(dst.intrinsics, dst.extrinsics, pt_world[None, :])
    if not np.isfinite(z_dst[0]) or float(z_dst[0]) <= _MIN_Z_VALID:
        return None
    u_dst, v_dst = float(uv_dst[0, 0]), float(uv_dst[0, 1])
    rev_patch = _unit_patch(dst_luma, u_dst, v_dst)
    if rev_patch is None:
        return None
    back_depths = np.linspace(max(_MIN_Z_VALID, float(z_dst[0]) * 0.88), min(1.50, float(z_dst[0]) * 1.12), 49)
    rev_scores, _, rev_keep = _score_epipolar_grid(
        rev_patch, dst, src, src_luma, u_dst, v_dst, back_depths, None
    )
    if int(rev_keep.sum()) < 3:
        return None
    _, rev_best, rev_z = _peak_with_parabola(back_depths, rev_scores)
    if rev_best < cutoff_zncc:
        return None
    rev_ray = camera_rays(dst.intrinsics, np.array([u_dst]), np.array([v_dst]))[0]
    pt_back = (rev_z * rev_ray) @ dst.extrinsics[:3, :3].T + dst.extrinsics[:3, 3]
    if float(np.linalg.norm(pt_world - pt_back)) > max_gap_m:
        return None
    return u_dst, v_dst


def match_epipolar_pixel(
    ref_frame: CameraFrame,
    other_frame: CameraFrame,
    u: float,
    v: float,
    *,
    ref_gray: np.ndarray | None = None,
    other_gray: np.ndarray | None = None,
    other_exclude_mask: np.ndarray | None = None,
    depth_range: tuple[float, float] = (0.08, 1.30),
    prior_depth: float | None = None,
    min_zncc: float = 0.78,
    min_margin: float = 0.06,
    max_reproj_err_m: float = 0.004,
) -> tuple[float, np.ndarray, float] | None:
    """Match a textured pixel across two calibrated views with reverse triangulation verification."""
    if any(
        val is None
        for val in (
            ref_frame.intrinsics,
            ref_frame.extrinsics,
            other_frame.intrinsics,
            other_frame.extrinsics,
        )
    ):
        return None
    src_luma = _luma_plane(ref_frame.rgb) if ref_gray is None else ref_gray
    dst_luma = _luma_plane(other_frame.rgb) if other_gray is None else other_gray
    patch_ref = _unit_patch(src_luma, u, v)
    if patch_ref is None:
        return None

    z_min, z_max = float(depth_range[0]), float(depth_range[1])
    coarse_z = _compose_depth_sweep(z_min, z_max, prior_depth)
    coarse_s, coarse_uv, coarse_ok = _score_epipolar_grid(
        patch_ref, ref_frame, other_frame, dst_luma, u, v, coarse_z, other_exclude_mask
    )
    if int(coarse_ok.sum()) < 4:
        return None
    c_idx = int(np.argmax(coarse_s))
    top_score = float(coarse_s[c_idx])
    if top_score < min_zncc - 0.12:
        return None

    span_step = max(
        0.012,
        float(coarse_z[min(c_idx + 1, coarse_z.size - 1)] - coarse_z[max(c_idx - 1, 0)]) * 0.75,
    )
    fine_z = np.linspace(max(z_min, float(coarse_z[c_idx]) - span_step), min(z_max, float(coarse_z[c_idx]) + span_step), 33)
    fine_s, fine_uv, fine_ok = _score_epipolar_grid(
        patch_ref, ref_frame, other_frame, dst_luma, u, v, fine_z, other_exclude_mask
    )
    uv_chosen = coarse_uv[c_idx]
    z_chosen = float(coarse_z[c_idx])
    if int(fine_ok.sum()) >= 3:
        f_idx, f_score, f_z = _peak_with_parabola(fine_z, fine_s)
        if f_score >= top_score:
            top_score = f_score
            uv_chosen = fine_uv[f_idx]
            z_chosen = f_z
    if top_score < min_zncc:
        return None

    distant = np.linalg.norm(coarse_uv - uv_chosen[None, :], axis=1) > 8.0
    runner_up = float(np.max(coarse_s[distant])) if np.any(distant) else -1.0
    if top_score - runner_up < min_margin:
        return None

    ray_ref = camera_rays(ref_frame.intrinsics, np.array([u]), np.array([v]))[0]
    world_est = (z_chosen * ray_ref) @ ref_frame.extrinsics[:3, :3].T + ref_frame.extrinsics[:3, 3]
    rev_uv = _reverse_epipolar_check(
        ref_frame, other_frame, src_luma, dst_luma, world_est, min_zncc - 0.05, max_reproj_err_m
    )
    if rev_uv is None:
        return None

    orig_a, dir_a = world_rays(ref_frame.intrinsics, ref_frame.extrinsics, np.array([u]), np.array([v]))
    orig_b, dir_b = world_rays(other_frame.intrinsics, other_frame.extrinsics, np.array([rev_uv[0]]), np.array([rev_uv[1]]))
    try:
        xyz_tri, gap_m, angle_deg = triangulate_rays([orig_a, orig_b], [dir_a[0], dir_b[0]])
    except ValueError:
        return None
    if gap_m > max_reproj_err_m or angle_deg < 6.0:
        return None
    cam_pt = np.linalg.solve(ref_frame.extrinsics[:3, :3], xyz_tri - ref_frame.extrinsics[:3, 3])
    if float(cam_pt[2]) <= _MIN_Z_VALID:
        return None
    return float(cam_pt[2]), xyz_tri, top_score


def _empty_tie_tuple() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    blank = np.zeros(0, dtype=np.float64)
    return blank, blank, blank, np.zeros((0, 3), dtype=np.float64)


def _select_grid_seeds(
    edge_map: np.ndarray,
    active_roi: np.ndarray,
    rows_n: int,
    cols_n: int,
    cap: int,
) -> list[tuple[int, int]]:
    h_img, w_img = edge_map.shape
    quota = max(1, int(math.ceil(cap / max(1, rows_n * cols_n))))
    y_splits = np.linspace(10, h_img - 10, rows_n + 1, dtype=int)
    x_splits = np.linspace(10, w_img - 10, cols_n + 1, dtype=int)
    seeds: list[tuple[int, int]] = []
    for ri in range(rows_n):
        y0, y1 = int(y_splits[ri]), int(y_splits[ri + 1])
        for ci in range(cols_n):
            x0, x1 = int(x_splits[ci]), int(x_splits[ci + 1])
            loc_y, loc_x = np.nonzero(active_roi[y0:y1, x0:x1])
            if loc_y.size == 0:
                continue
            strengths = edge_map[y0 + loc_y, x0 + loc_x]
            top_ids = np.argsort(strengths)[::-1][:quota]
            seeds.extend((int(y0 + loc_y[idx]), int(x0 + loc_x[idx])) for idx in top_ids)
    if not seeds:
        return []
    take = min(len(seeds), cap)
    step = max(1, len(seeds) // take)
    return seeds[::step][:cap]


def stereo_tie_points(
    ref_frame: CameraFrame,
    companions: Sequence[CameraFrame],
    *,
    prior_depth: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    ref_exclude_mask: np.ndarray | None = None,
    other_exclude_masks: Mapping[str, np.ndarray] | None = None,
    target_count: int = 24,
    max_candidates: int = 96,
    grid_rows: int = 6,
    grid_cols: int = 8,
    batch_size: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect spatially stratified, bidirectionally checked 3D stereo tie points."""
    if ref_frame.intrinsics is None or ref_frame.extrinsics is None or not companions:
        return _empty_tie_tuple()

    ref_luma = _luma_plane(ref_frame.rgb)
    edges = _edge_strength(ref_luma)
    h_img, w_img = ref_luma.shape
    roi = np.zeros((h_img, w_img), dtype=bool)
    roi[10 : h_img - 10, 10 : w_img - 10] = True
    cutoff = max(10.0, float(np.percentile(edges[10 : h_img - 10, 10 : w_img - 10], 55)))
    roi &= edges >= cutoff
    if mask is not None:
        roi &= np.asarray(mask, dtype=bool)
    if ref_exclude_mask is not None:
        roi &= ~np.asarray(ref_exclude_mask, dtype=bool)
    if prior_depth is not None:
        hint_arr = np.asarray(prior_depth, dtype=np.float64)
        roi &= np.isfinite(hint_arr) & (hint_arr > 0.06) & (hint_arr < 1.50)

    ordered_seeds = _select_grid_seeds(edges, roi, grid_rows, grid_cols, max_candidates)
    if not ordered_seeds:
        return _empty_tie_tuple()

    peer_lumas = [_luma_plane(peer.rgb) for peer in companions]
    out_r: list[float] = []
    out_c: list[float] = []
    out_z: list[float] = []
    out_xyz: list[np.ndarray] = []
    chunk = max(1, batch_size)

    for offset in range(0, len(ordered_seeds), chunk):
        for r_idx, c_idx in ordered_seeds[offset : offset + chunk]:
            z_hint = None
            if prior_depth is not None and np.isfinite(prior_depth[r_idx, c_idx]):
                z_hint = float(prior_depth[r_idx, c_idx])
            best_hit: tuple[float, np.ndarray, float] | None = None
            for peer, peer_g in zip(companions, peer_lumas):
                excl = other_exclude_masks.get(peer.name) if other_exclude_masks else None
                cand = match_epipolar_pixel(
                    ref_frame,
                    peer,
                    float(c_idx),
                    float(r_idx),
                    ref_gray=ref_luma,
                    other_gray=peer_g,
                    other_exclude_mask=excl,
                    prior_depth=z_hint,
                )
                if cand is not None and (best_hit is None or cand[2] > best_hit[2]):
                    best_hit = cand
            if best_hit is not None:
                out_r.append(float(r_idx))
                out_c.append(float(c_idx))
                out_z.append(float(best_hit[0]))
                out_xyz.append(best_hit[1])
                if len(out_z) >= target_count:
                    return (
                        np.asarray(out_r, dtype=np.float64),
                        np.asarray(out_c, dtype=np.float64),
                        np.asarray(out_z, dtype=np.float64),
                        np.vstack(out_xyz),
                    )

    if not out_z:
        return _empty_tie_tuple()
    return (
        np.asarray(out_r, dtype=np.float64),
        np.asarray(out_c, dtype=np.float64),
        np.asarray(out_z, dtype=np.float64),
        np.vstack(out_xyz),
    )
