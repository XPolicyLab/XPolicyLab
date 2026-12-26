"""Calibrated multi-view ZNCC epipolar stereo matching and triangulation.

Design properties:
1. Pre-filters high-gradient textured pixels BEFORE spatial stratification so sample
   budgets are never wasted on textureless regions or depth discontinuities.
2. Evaluates all stratified batches without prematurely terminating if batch 0 yields no
   verified matches.
3. Combines narrow-band depth-prior epipolar sweeps (when monocular prior exists) with
   sparse global sweeps, sub-pixel parabolic ZNCC refinement, non-neighbor uniqueness
   verification, and bidirectional reprojection consistency (<= 4 mm).
"""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

import numpy as np

from knowin_agent.backends.base import CameraFrame
from knowin_agent.perception.geometry import camera_rays, project_world_points, triangulate_rays, world_rays


def _grayscale(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def _gradient_mag(gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = 0.5 * (gray[2:, :] - gray[:-2, :])
    return np.hypot(gx, gy)


def _bilinear_sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample 2D float image ``img`` at floating-point ``(u=col, v=row)``."""
    h, w = img.shape
    valid = (u >= 0.0) & (u <= w - 1.0) & (v >= 0.0) & (v <= h - 1.0)
    u0 = np.clip(np.floor(u).astype(np.intp), 0, w - 2)
    v0 = np.clip(np.floor(v).astype(np.intp), 0, h - 2)
    du = np.clip(u - u0, 0.0, 1.0)
    dv = np.clip(v - v0, 0.0, 1.0)
    val = (
        (1.0 - dv) * (1.0 - du) * img[v0, u0]
        + (1.0 - dv) * du * img[v0, u0 + 1]
        + dv * (1.0 - du) * img[v0 + 1, u0]
        + dv * du * img[v0 + 1, u0 + 1]
    )
    return val, valid


def _extract_patch(gray: np.ndarray, u: float, v: float, half: int = 4) -> Optional[np.ndarray]:
    h, w = gray.shape
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    if v - half < 0.0 or v + half > h - 1.0 or u - half < 0.0 or u + half > w - 1.0:
        return None
    r, c = int(v), int(u)
    if u == c and v == r:
        patch = gray[r - half : r + half + 1, c - half : c + half + 1].reshape(-1)
    else:
        if h < 2 or w < 2:
            return None
        offsets = np.arange(-half, half + 1, dtype=np.float64)
        uu, vv = np.meshgrid(u + offsets, v + offsets)
        sampled, valid = _bilinear_sample(gray, uu, vv)
        if not np.all(valid):
            return None
        patch = sampled.reshape(-1)
    mean = float(patch.mean())
    centered = patch - mean
    std = float(np.linalg.norm(centered))
    if not math.isfinite(std) or std < 12.0:
        return None
    return centered / std


def _zncc_along_epipolar(
    ref_patch_norm: np.ndarray,
    other_gray: np.ndarray,
    uv_samples: np.ndarray,
    *,
    ju: Optional[np.ndarray] = None,
    jv: Optional[np.ndarray] = None,
    half: int = 4,
) -> np.ndarray:
    """Evaluate ZNCC between ``ref_patch_norm`` and calibrated Jacobian-warped patches in ``other_gray``.

    When ``ju, jv`` (local 2D pixel Jacobians from ref ``(du, dv)`` to other ``(du', dv')``) are
    provided, this automatically compensates for arbitrary camera scale differences and wrist
    in-plane roll/pitch/yaw rotations between the reference and companion views.
    """
    m = len(uv_samples)
    scores = np.full(m, -1.0, dtype=np.float32)
    h, w = other_gray.shape
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    du_grid, dv_grid = np.meshgrid(offsets, offsets)
    du_flat = du_grid.ravel()
    dv_flat = dv_grid.ravel()

    if ju is not None and jv is not None:
        u_all = uv_samples[:, 0:1] + ju[:, 0:1] * du_flat[None, :] + jv[:, 0:1] * dv_flat[None, :]
        v_all = uv_samples[:, 1:2] + ju[:, 1:2] * du_flat[None, :] + jv[:, 1:2] * dv_flat[None, :]
        # Reject extreme magnification/minification Jacobians or out-of-frame warped corners.
        ju_n = np.linalg.norm(ju, axis=1)
        jv_n = np.linalg.norm(jv, axis=1)
        in_bounds = (
            (ju_n >= 0.20) & (ju_n <= 4.5)
            & (jv_n >= 0.20) & (jv_n <= 4.5)
            & (u_all.min(axis=1) >= 1.0) & (u_all.max(axis=1) <= w - 2.0)
            & (v_all.min(axis=1) >= 1.0) & (v_all.max(axis=1) <= h - 2.0)
        )
    else:
        u_all = uv_samples[:, 0:1] + du_flat[None, :]
        v_all = uv_samples[:, 1:2] + dv_flat[None, :]
        in_bounds = (
            (uv_samples[:, 0] >= half + 1)
            & (uv_samples[:, 0] <= w - half - 2)
            & (uv_samples[:, 1] >= half + 1)
            & (uv_samples[:, 1] <= h - half - 2)
        )

    idx = np.nonzero(in_bounds)[0]
    if len(idx) == 0:
        return scores
    patches, _ = _bilinear_sample(other_gray, u_all[idx], v_all[idx])
    patches = patches - patches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(patches, axis=1)
    good = norms >= 12.0
    if np.any(good):
        good_idx = idx[good]
        scores[good_idx] = (patches[good] @ ref_patch_norm) / norms[good]
    return scores


def _project_with_jacobians(
    ref_frame: CameraFrame,
    other_frame: CameraFrame,
    u: float,
    v: float,
    z_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project depth samples ``z_grid`` along ``(u, v)`` plus local ``(+1, 0)/(0, +1)`` tangent rays."""
    rays = camera_rays(
        ref_frame.intrinsics,
        np.array([u, u + 1.0, u], dtype=np.float64),
        np.array([v, v, v + 1.0], dtype=np.float64),
    )
    r_ref = ref_frame.extrinsics[:3, :3]
    t_ref = ref_frame.extrinsics[:3, 3]
    pts_w = (z_grid[:, None] * rays[0][None, :]) @ r_ref.T + t_ref
    pts_u = (z_grid[:, None] * rays[1][None, :]) @ r_ref.T + t_ref
    pts_v = (z_grid[:, None] * rays[2][None, :]) @ r_ref.T + t_ref

    uv2, z2 = project_world_points(other_frame.intrinsics, other_frame.extrinsics, pts_w)
    uv2_u, _ = project_world_points(other_frame.intrinsics, other_frame.extrinsics, pts_u)
    uv2_v, _ = project_world_points(other_frame.intrinsics, other_frame.extrinsics, pts_v)
    return uv2, z2, uv2_u - uv2, uv2_v - uv2


def match_epipolar_pixel(
    ref_frame: CameraFrame,
    other_frame: CameraFrame,
    u: float,
    v: float,
    *,
    ref_gray: Optional[np.ndarray] = None,
    other_gray: Optional[np.ndarray] = None,
    other_exclude_mask: Optional[np.ndarray] = None,
    depth_range: tuple[float, float] = (0.08, 1.30),
    prior_depth: Optional[float] = None,
    min_zncc: float = 0.78,
    min_margin: float = 0.06,
    max_reproj_err_m: float = 0.004,
) -> Optional[tuple[float, np.ndarray, float]]:
    """Match pixel ``(u, v)`` in ``ref_frame`` along its calibrated epipolar line in ``other_frame``.

    Returns ``(depth_ref_z, world_xyz, zncc_score)`` or ``None`` if ambiguous or inconsistent.
    """
    if (
        ref_frame.intrinsics is None
        or ref_frame.extrinsics is None
        or other_frame.intrinsics is None
        or other_frame.extrinsics is None
    ):
        return None
    g1 = _grayscale(ref_frame.rgb) if ref_gray is None else ref_gray
    g2 = _grayscale(other_frame.rgb) if other_gray is None else other_gray
    patch1 = _extract_patch(g1, u, v, half=4)
    if patch1 is None:
        return None

    z_lo, z_hi = float(depth_range[0]), float(depth_range[1])
    # Construct dense epipolar depth candidates (narrow band around prior if available + global sweep).
    if prior_depth is not None and math.isfinite(prior_depth) and z_lo <= prior_depth <= z_hi:
        band_lo = max(z_lo, 0.72 * prior_depth)
        band_hi = min(z_hi, 1.32 * prior_depth)
        z_grid = np.unique(
            np.concatenate([
                np.linspace(band_lo, band_hi, 65),
                np.linspace(z_lo, z_hi, 49),
            ])
        )
    else:
        z_grid = np.linspace(z_lo, z_hi, 96)

    ray_c = camera_rays(ref_frame.intrinsics, np.array([u]), np.array([v]))[0]
    uv2, z2, ju2, jv2 = _project_with_jacobians(ref_frame, other_frame, u, v, z_grid)
    valid_z = np.isfinite(z2) & (z2 > 0.05)
    if other_exclude_mask is not None and np.any(valid_z):
        oh, ow = other_exclude_mask.shape
        u2_i = np.clip(np.round(uv2[:, 0]).astype(np.intp), 0, ow - 1)
        v2_i = np.clip(np.round(uv2[:, 1]).astype(np.intp), 0, oh - 1)
        valid_z &= ~other_exclude_mask[v2_i, u2_i]
    if int(valid_z.sum()) < 4:
        return None

    scores = np.full(len(z_grid), -1.0, dtype=np.float32)
    scores[valid_z] = _zncc_along_epipolar(patch1, g2, uv2[valid_z], ju=ju2[valid_z], jv=jv2[valid_z], half=4)

    best_i = int(np.argmax(scores))
    best_s = float(scores[best_i])
    if best_s < min_zncc - 0.12:
        return None

    # Fine-stage epipolar sweep around the coarse peak so narrow texture peaks are never missed.
    coarse_step = max(0.012, (z_grid[min(best_i + 1, len(z_grid) - 1)] - z_grid[max(best_i - 1, 0)]) * 0.75)
    fine_lo = max(z_lo, float(z_grid[best_i]) - coarse_step)
    fine_hi = min(z_hi, float(z_grid[best_i]) + coarse_step)
    z_fine = np.linspace(fine_lo, fine_hi, 33)
    uv2_fine, z2_fine, ju2_f, jv2_f = _project_with_jacobians(ref_frame, other_frame, u, v, z_fine)
    valid_fine = np.isfinite(z2_fine) & (z2_fine > 0.05)
    if other_exclude_mask is not None and np.any(valid_fine):
        oh, ow = other_exclude_mask.shape
        u2f_i = np.clip(np.round(uv2_fine[:, 0]).astype(np.intp), 0, ow - 1)
        v2f_i = np.clip(np.round(uv2_fine[:, 1]).astype(np.intp), 0, oh - 1)
        valid_fine &= ~other_exclude_mask[v2f_i, u2f_i]
    if int(valid_fine.sum()) >= 3:
        fine_scores = np.full(len(z_fine), -1.0, dtype=np.float32)
        fine_scores[valid_fine] = _zncc_along_epipolar(
            patch1, g2, uv2_fine[valid_fine], ju=ju2_f[valid_fine], jv=jv2_f[valid_fine], half=4
        )
        fi = int(np.argmax(fine_scores))
        if float(fine_scores[fi]) >= best_s:
            best_s = float(fine_scores[fi])
            uv_best = uv2_fine[fi]
            z_est = float(z_fine[fi])
            if 0 < fi < len(z_fine) - 1 and fine_scores[fi - 1] > 0.0 and fine_scores[fi + 1] > 0.0:
                s_m, s_0, s_p = float(fine_scores[fi - 1]), best_s, float(fine_scores[fi + 1])
                denom = s_m - 2.0 * s_0 + s_p
                if abs(denom) > 1e-6:
                    delta = float(np.clip(0.5 * (s_m - s_p) / denom, -0.5, 0.5))
                    step_f = float(z_fine[1] - z_fine[0])
                    z_est = float(z_fine[fi] + delta * step_f)
        else:
            uv_best = uv2[best_i]
            z_est = float(z_grid[best_i])
    else:
        uv_best = uv2[best_i]
        z_est = float(z_grid[best_i])

    if best_s < min_zncc:
        return None

    # Non-neighbor uniqueness test: reject repetitive textures with competing peaks.
    far_mask = np.linalg.norm(uv2 - uv_best[None, :], axis=1) > 8.0
    second_s = float(np.max(scores[far_mask])) if np.any(far_mask) else -1.0
    if best_s - second_s < min_margin:
        return None

    pt_w = (z_est * ray_c) @ ref_frame.extrinsics[:3, :3].T + ref_frame.extrinsics[:3, 3]
    uv2_ref, z2_ref = project_world_points(other_frame.intrinsics, other_frame.extrinsics, pt_w[None, :])
    if not np.isfinite(z2_ref[0]) or float(z2_ref[0]) <= 0.05:
        return None

    # Reverse consistency check: match uv2_ref back to ref_frame with calibrated Jacobian + parabolic refinement.
    u2_est, v2_est = float(uv2_ref[0, 0]), float(uv2_ref[0, 1])
    patch2 = _extract_patch(g2, u2_est, v2_est, half=4)
    if patch2 is None:
        return None
    z2_lo = max(0.05, float(z2_ref[0]) * 0.88)
    z2_hi = min(1.50, float(z2_ref[0]) * 1.12)
    z2_grid = np.linspace(z2_lo, z2_hi, 49)
    ray2_c = camera_rays(other_frame.intrinsics, np.array([u2_est]), np.array([v2_est]))[0]
    uv1_back, z1_back, ju1_b, jv1_b = _project_with_jacobians(other_frame, ref_frame, u2_est, v2_est, z2_grid)
    valid_back = np.isfinite(z1_back) & (z1_back > 0.05)
    if int(valid_back.sum()) < 3:
        return None
    back_scores = np.full(len(z2_grid), -1.0, dtype=np.float32)
    back_scores[valid_back] = _zncc_along_epipolar(
        patch2, g1, uv1_back[valid_back], ju=ju1_b[valid_back], jv=jv1_b[valid_back], half=4
    )
    rev_i = int(np.argmax(back_scores))
    rev_s = float(back_scores[rev_i])
    if rev_s < min_zncc - 0.05:
        return None
    z2_est = float(z2_grid[rev_i])
    if 0 < rev_i < len(z2_grid) - 1 and back_scores[rev_i - 1] > 0.0 and back_scores[rev_i + 1] > 0.0:
        s_m, s_0, s_p = float(back_scores[rev_i - 1]), rev_s, float(back_scores[rev_i + 1])
        denom = s_m - 2.0 * s_0 + s_p
        if abs(denom) > 1e-6:
            delta = float(np.clip(0.5 * (s_m - s_p) / denom, -0.5, 0.5))
            z2_est = float(z2_grid[rev_i] + delta * float(z2_grid[1] - z2_grid[0]))
    pt_rev = (z2_est * ray2_c) @ other_frame.extrinsics[:3, :3].T + other_frame.extrinsics[:3, 3]
    if float(np.linalg.norm(pt_w - pt_rev)) > max_reproj_err_m:
        return None

    # Final exact two-ray triangulation midpoint for maximum geometric accuracy.
    o1, d1 = world_rays(ref_frame.intrinsics, ref_frame.extrinsics, np.array([u]), np.array([v]))
    o2, d2 = world_rays(other_frame.intrinsics, other_frame.extrinsics, np.array([u2_est]), np.array([v2_est]))
    try:
        tri_xyz, ray_gap, ray_ang = triangulate_rays([o1, o2], [d1[0], d2[0]])
    except ValueError:
        return None
    if ray_gap > max_reproj_err_m or ray_ang < 6.0:
        return None
    t_inv = np.linalg.inv(ref_frame.extrinsics)
    tri_c = t_inv[:3, :3] @ tri_xyz + t_inv[:3, 3]
    if float(tri_c[2]) <= 0.05:
        return None
    return float(tri_c[2]), tri_xyz, best_s


def stereo_tie_points(
    ref_frame: CameraFrame,
    companions: Sequence[CameraFrame],
    *,
    prior_depth: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    ref_exclude_mask: Optional[np.ndarray] = None,
    other_exclude_masks: Optional[Mapping[str, np.ndarray]] = None,
    target_count: int = 24,
    max_candidates: int = 96,
    grid_rows: int = 6,
    grid_cols: int = 8,
    batch_size: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find bidirectionally verified stereo tie points across calibrated companion cameras.

    Returns ``(rows, cols, depths_z, world_xyz)`` in ``ref_frame``.
    Iterates through all stratified batches without prematurely aborting on empty batch 0.
    """
    if ref_frame.intrinsics is None or ref_frame.extrinsics is None or not companions:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, np.zeros((0, 3), dtype=np.float64)

    g_ref = _grayscale(ref_frame.rgb)
    grad = _gradient_mag(g_ref)
    h, w = g_ref.shape

    # Pre-filter textured interior pixels BEFORE spatial grid stratification.
    valid_map = np.zeros((h, w), dtype=bool)
    valid_map[10 : h - 10, 10 : w - 10] = True
    valid_map &= grad >= max(10.0, float(np.percentile(grad[10 : h - 10, 10 : w - 10], 55)))
    if mask is not None:
        valid_map &= np.asarray(mask, dtype=bool)
    if ref_exclude_mask is not None:
        valid_map &= ~np.asarray(ref_exclude_mask, dtype=bool)
    if prior_depth is not None:
        p_z = np.asarray(prior_depth, dtype=np.float64)
        valid_map &= np.isfinite(p_z) & (p_z > 0.06) & (p_z < 1.50)

    # Spatially stratified selection: pick highest-gradient points per grid cell.
    candidates: list[tuple[int, int]] = []
    per_cell = max(1, int(math.ceil(max_candidates / max(1, grid_rows * grid_cols))))
    row_edges = np.linspace(10, h - 10, grid_rows + 1, dtype=int)
    col_edges = np.linspace(10, w - 10, grid_cols + 1, dtype=int)
    for ri in range(grid_rows):
        for ci in range(grid_cols):
            r0, r1 = int(row_edges[ri]), int(row_edges[ri + 1])
            c0, c1 = int(col_edges[ci]), int(col_edges[ci + 1])
            cell_valid = valid_map[r0:r1, c0:c1]
            ys, xs = np.nonzero(cell_valid)
            if len(ys) == 0:
                continue
            gvals = grad[r0 + ys, c0 + xs]
            top_k = np.argsort(gvals)[::-1][:per_cell]
            for idx in top_k:
                candidates.append((int(r0 + ys[idx]), int(c0 + xs[idx])))

    if not candidates:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, np.zeros((0, 3), dtype=np.float64)

    # Interleave candidates so every batch spans the whole image uniformly.
    n_cand = min(len(candidates), max_candidates)
    stride = max(1, len(candidates) // n_cand)
    ordered = candidates[::stride][:max_candidates]

    comp_grays = [_grayscale(c.rgb) for c in companions]
    matched_r: list[float] = []
    matched_c: list[float] = []
    matched_z: list[float] = []
    matched_w: list[np.ndarray] = []

    for start in range(0, len(ordered), max(1, batch_size)):
        batch = ordered[start : start + batch_size]
        for r_px, c_px in batch:
            z_prior = None
            if prior_depth is not None and np.isfinite(prior_depth[r_px, c_px]):
                z_prior = float(prior_depth[r_px, c_px])
            best_match: Optional[tuple[float, np.ndarray, float]] = None
            for comp, comp_g in zip(companions, comp_grays):
                m = match_epipolar_pixel(
                    ref_frame,
                    comp,
                    float(c_px),
                    float(r_px),
                    ref_gray=g_ref,
                    other_gray=comp_g,
                    other_exclude_mask=(other_exclude_masks.get(comp.name) if other_exclude_masks else None),
                    prior_depth=z_prior,
                )
                if m is not None and (best_match is None or m[2] > best_match[2]):
                    best_match = m
            if best_match is not None:
                matched_r.append(float(r_px))
                matched_c.append(float(c_px))
                matched_z.append(float(best_match[0]))
                matched_w.append(best_match[1])
                if len(matched_z) >= target_count:
                    break
        if len(matched_z) >= target_count:
            break

    if not matched_z:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, np.zeros((0, 3), dtype=np.float64)
    return (
        np.array(matched_r, dtype=np.float64),
        np.array(matched_c, dtype=np.float64),
        np.array(matched_z, dtype=np.float64),
        np.vstack(matched_w),
    )
