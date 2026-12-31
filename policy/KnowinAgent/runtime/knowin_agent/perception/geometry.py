"""Projective camera geometry, plane fitting, exact Euclidean convex-hull margins, and 2D mask ops."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np

from knowin_agent.core.se3 import finite_vector, wrap180


@dataclass(frozen=True)
class Rect2D:
    center: np.ndarray
    length: float
    width: float
    angle_deg: float


def camera_rays(k: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return optical-frame rays ``[(u - cx)/fx, (v - cy)/fy, 1]`` of shape ``(N, 3)``."""
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    return np.column_stack([(u_arr - cx) / fx, (v_arr - cy) / fy, np.ones_like(u_arr)])


def world_rays(k: np.ndarray, t_cam_to_world: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(camera_origin_world, unit_world_rays)`` for pixels ``(u, v)``."""
    rays_c = camera_rays(k, u, v)
    rays_w = rays_c @ t_cam_to_world[:3, :3].T
    norms = np.linalg.norm(rays_w, axis=1, keepdims=True)
    rays_w = rays_w / np.maximum(norms, 1e-12)
    return t_cam_to_world[:3, 3].copy(), rays_w


def project_world_points(k: np.ndarray, t_cam_to_world: np.ndarray, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world 3D points ``(N, 3)`` -> ``(uv (N, 2), depth_cam_z (N,))``."""
    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    t_wc = np.linalg.inv(t_cam_to_world)
    pts_c = pts @ t_wc[:3, :3].T + t_wc[:3, 3]
    z = pts_c[:, 2]
    safe_z = np.where(np.abs(z) > 1e-9, z, np.nan)
    u = float(k[0, 0]) * (pts_c[:, 0] / safe_z) + float(k[0, 2])
    v = float(k[1, 1]) * (pts_c[:, 1] / safe_z) + float(k[1, 2])
    return np.column_stack([u, v]), z


def unproject_depth_pixels(
    k: np.ndarray,
    t_cam_to_world: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    depths_z: np.ndarray,
) -> np.ndarray:
    """Back-project pixel coordinates ``(rows=v, cols=u)`` with optical ``camera_z`` depth to world XYZ."""
    rays_c = camera_rays(k, cols, rows)
    pts_c = rays_c * np.asarray(depths_z, dtype=np.float64).reshape(-1, 1)
    return pts_c @ t_cam_to_world[:3, :3].T + t_cam_to_world[:3, 3]


def ray_plane_intersect(
    origin: np.ndarray,
    rays: np.ndarray,
    plane_point: Sequence[float] | np.ndarray,
    plane_normal: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect world rays ``(N, 3)`` with plane ``(plane_point, plane_normal)``.

    Returns ``(points_xyz (N, 3), valid_mask (N,))`` where ``valid_mask`` marks rays intersecting
    strictly in front of the camera (not parallel and positive depth).
    """
    orig = finite_vector(origin, 3, "origin")
    dirs = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    p0 = finite_vector(plane_point, 3, "plane_point")
    n = finite_vector(plane_normal, 3, "plane_normal")
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        raise ValueError("plane_normal must be non-zero")
    n = n / nn
    denom = dirs @ n
    numer = float(np.dot(p0 - orig, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = numer / denom
    valid = np.isfinite(t) & (np.abs(denom) > 1e-6) & (t > 1e-4)
    pts = np.full((len(dirs), 3), np.nan, dtype=np.float64)
    pts[valid] = orig + t[valid, None] * dirs[valid]
    return pts, valid


def triangulate_rays(
    origins: Sequence[np.ndarray],
    directions: Sequence[np.ndarray],
) -> tuple[np.ndarray, float, float]:
    """Least-squares 3D intersection of ``N >= 2`` unit world rays.

    Returns ``(point_xyz, max_ray_gap_m, max_pair_angle_deg)``.
    """
    if len(origins) < 2 or len(origins) != len(directions):
        raise ValueError("triangulation requires at least 2 rays")
    origs = [finite_vector(o, 3, "origin") for o in origins]
    dirs = []
    for d in directions:
        v = finite_vector(d, 3, "direction")
        vn = float(np.linalg.norm(v))
        if vn < 1e-12:
            raise ValueError("ray direction has zero norm")
        dirs.append(v / vn)

    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for o, d in zip(origs, dirs):
        proj = eye - np.outer(d, d)
        a_mat += proj
        b_vec += proj @ o

    if np.linalg.cond(a_mat) > 1e8:
        raise ValueError("rays are nearly parallel; triangulation is ill-conditioned")
    pt = np.linalg.solve(a_mat, b_vec)

    # Check every ray intersects in front of its camera origin.
    for o, d in zip(origs, dirs):
        if float(np.dot(pt - o, d)) <= 0.0:
            raise ValueError("triangulated point lies behind a camera")

    # Exact closest-approach gap for 2 rays (and max ray-to-point distance * 2 for N >= 3).
    if len(origs) == 2:
        o1, d1 = origs[0], dirs[0]
        o2, d2 = origs[1], dirs[1]
        c = np.cross(d1, d2)
        cn = float(np.linalg.norm(c))
        gap = abs(float(np.dot(o2 - o1, c))) / cn if cn > 1e-9 else float(np.linalg.norm(np.cross(o2 - o1, d1)))
    else:
        dists = [float(np.linalg.norm((pt - o) - np.dot(pt - o, d) * d)) for o, d in zip(origs, dirs)]
        gap = 2.0 * max(dists)

    max_ang = 0.0
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            cos_a = float(np.clip(abs(np.dot(dirs[i], dirs[j])), 0.0, 1.0))
            ang = math.degrees(math.acos(cos_a))
            if ang > max_ang:
                max_ang = ang
    return pt, float(gap), float(max_ang)


def fit_plane(points: np.ndarray, *, max_iters: int = 80, inlier_tol_m: float = 0.008) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic RANSAC + SVD plane fit.

    Returns ``(point_on_plane, unit_normal_with_positive_z, inlier_mask)``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    valid = np.all(np.isfinite(pts), axis=1)
    pts_v = pts[valid]
    if len(pts_v) < 3:
        raise ValueError("fit_plane requires at least 3 finite 3D points")

    rng = np.random.default_rng(0)
    best_inliers = np.zeros(len(pts_v), dtype=bool)
    n_pts = len(pts_v)
    for _ in range(max_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts_v[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(normal))
        if nn < 1e-9:
            continue
        normal /= nn
        dist = np.abs((pts_v - p0) @ normal)
        inliers = dist <= inlier_tol_m
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers

    sel = pts_v[best_inliers] if int(best_inliers.sum()) >= 3 else pts_v
    centroid = sel.mean(axis=0)
    _, _, vt = np.linalg.svd(sel - centroid, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0.0:
        normal = -normal
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    full_inliers = np.zeros(len(pts), dtype=bool)
    full_inliers[valid] = np.abs((pts_v - centroid) @ normal) <= inlier_tol_m
    return centroid, normal, full_inliers


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise 2D convex hull via Andrew's monotone chain."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) <= 2:
        return pts.copy()
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in sorted_pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in reversed(sorted_pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1], dtype=np.float64)
    return hull


def points_in_convex_hull(hull: np.ndarray, points: np.ndarray, *, margin: float = 0.0) -> np.ndarray:
    """Exact vectorized signed Euclidean half-plane test for a CCW 2D convex hull.

    ``margin < 0`` shrinks the polygon INWARD by ``|margin|`` in true Euclidean units
    (every accepted point has perpendicular distance ``>= |margin|`` inside every hull edge).
    ``margin > 0`` expands outward by ``margin`` units.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    if len(h) < 3:
        return np.zeros(len(pts), dtype=bool)
    # Ensure CCW winding via signed shoelace area.
    nxt = np.roll(h, -1, axis=0)
    area2 = float(np.sum(h[:, 0] * nxt[:, 1] - nxt[:, 0] * h[:, 1]))
    if area2 < 0.0:
        h = h[::-1]
        nxt = np.roll(h, -1, axis=0)
    edges = nxt - h
    lens = np.linalg.norm(edges, axis=1)
    keep = lens > 1e-12
    if int(keep.sum()) < 3:
        return np.zeros(len(pts), dtype=bool)
    h = h[keep]
    edges = edges[keep]
    lens = lens[keep]
    # Unit inward normal for CCW edge (dx, dy) is (-dy, dx) / len.
    inward_normals = np.column_stack([-edges[:, 1] / lens, edges[:, 0] / lens])
    # Signed inward distance for point p to edge i: n_i . (p - h_i) = n_i . p - n_i . h_i
    offsets = np.sum(inward_normals * h, axis=1)
    signed_dist = pts @ inward_normals.T - offsets[None, :]
    # Point is inside with margin iff min_i signed_dist >= -margin.
    return np.all(signed_dist >= -float(margin) - 1e-12, axis=1)


def point_in_convex_hull(hull: np.ndarray, point: Sequence[float], *, margin: float = 0.0) -> bool:
    return bool(points_in_convex_hull(hull, np.asarray(point, dtype=np.float64).reshape(1, 2), margin=margin)[0])


def min_area_rect_2d(points: np.ndarray) -> Rect2D:
    """Minimum-area enclosing rectangle of a 2D point cloud (via convex hull edges)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("min_area_rect_2d requires non-empty points")
    if len(pts) == 1:
        return Rect2D(center=pts[0].copy(), length=0.0, width=0.0, angle_deg=0.0)
    hull = convex_hull_2d(pts)
    if len(hull) < 2:
        return Rect2D(center=pts.mean(axis=0), length=0.0, width=0.0, angle_deg=0.0)
    nxt = np.roll(hull, -1, axis=0)
    edges = nxt - hull
    best_area = float("inf")
    best_rect = Rect2D(center=pts.mean(axis=0), length=0.0, width=0.0, angle_deg=0.0)
    for e in edges:
        en = float(np.linalg.norm(e))
        if en < 1e-12:
            continue
        ux = e / en
        uy = np.array([-ux[1], ux[0]], dtype=np.float64)
        px = hull @ ux
        py = hull @ uy
        x0, x1 = float(px.min()), float(px.max())
        y0, y1 = float(py.min()), float(py.max())
        sx, sy = x1 - x0, y1 - y0
        area = sx * sy
        if area < best_area:
            best_area = area
            c = 0.5 * (x0 + x1) * ux + 0.5 * (y0 + y1) * uy
            if sx >= sy:
                length, width = sx, sy
                ang = math.degrees(math.atan2(ux[1], ux[0]))
            else:
                length, width = sy, sx
                ang = math.degrees(math.atan2(uy[1], uy[0]))
            # Normalize undirected long-axis angle to (-90, 90].
            ang = wrap180(ang)
            if ang <= -90.0:
                ang += 180.0
            elif ang > 90.0:
                ang -= 180.0
            best_rect = Rect2D(center=c, length=float(length), width=float(width), angle_deg=float(ang))
    return best_rect


def binary_erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fast pure-NumPy square structuring-element erosion (no OpenCV/SciPy required)."""
    m = np.asarray(mask, dtype=bool)
    r = int(radius)
    if r <= 0 or m.size == 0:
        return m.copy()
    out = m.copy()
    for _ in range(r):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[:-2, :-2] & padded[:-2, 1:-1] & padded[:-2, 2:]
            & padded[1:-1, :-2] & padded[1:-1, 1:-1] & padded[1:-1, 2:]
            & padded[2:, :-2] & padded[2:, 1:-1] & padded[2:, 2:]
        )
    return out


def binary_dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    r = int(radius)
    if r <= 0 or m.size == 0:
        return m.copy()
    out = m.copy()
    for _ in range(r):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
            | padded[1:-1, :-2] | padded[1:-1, 1:-1] | padded[1:-1, 2:]
            | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
        )
    return out


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill topological interior holes inside a 2D boolean mask via border flood-fill."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    if h == 0 or w == 0:
        return m.copy()
    # Work on bounding box with 1-px false border for speed.
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return m.copy()
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = np.pad(m[y0:y1, x0:x1], 1, mode="constant", constant_values=False)
    sh, sw = sub.shape
    visited = np.zeros_like(sub, dtype=bool)
    q: deque[tuple[int, int]] = deque([(0, 0)])
    visited[0, 0] = True
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx] and not sub[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))
    filled_sub = ~visited[1:-1, 1:-1]
    out = m.copy()
    out[y0:y1, x0:x1] = filled_sub
    return out


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected foreground component of a boolean mask."""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return m.copy()
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = m[y0:y1, x0:x1]
    sh, sw = sub.shape
    visited = np.zeros_like(sub, dtype=bool)
    best_pixels: list[tuple[int, int]] = []
    for r in range(sh):
        for c in range(sw):
            if sub[r, c] and not visited[r, c]:
                comp: list[tuple[int, int]] = []
                q: deque[tuple[int, int]] = deque([(r, c)])
                visited[r, c] = True
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < sh and 0 <= nx < sw and sub[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                if len(comp) > len(best_pixels):
                    best_pixels = comp
    out = np.zeros_like(m, dtype=bool)
    if best_pixels:
        rr = np.array([p[0] + y0 for p in best_pixels], dtype=np.intp)
        cc = np.array([p[1] + x0 for p in best_pixels], dtype=np.intp)
        out[rr, cc] = True
    return out
