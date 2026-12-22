"""Closed-loop final-centimeter wrist RGB visual alignment (task-agnostic, calibrated RGB only).

Projects the clean, non-robot, non-border outline of the largest connected target component in an
arm's wrist camera onto a horizontal plane, fits a robust circle / PCA footprint strictly on usable
component pixels, optionally refines height via two-view camera parallax, and computes a bounded
lateral-first proportional TCP correction (never descending axially while height is unverified).
"""
from __future__ import annotations

from io import BytesIO
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from twin_rua.tools.gripper.pose import quaternion_to_rpy

MODES = ("over_point", "grasp_point")
BORDER_PX = 3
FINGER_PX = 4
MIN_OUTLINE = 25
ROUND_RMS = 0.08
ELONGATED = 1.15
MIN_GAIN_H = 0.05
MIN_BASELINE_M = 0.005
H_SPREAD_M = 0.006
MAX_TWO_VIEW_AGE_STEPS = 20
MAX_TWO_VIEW_KEPT_HOPS = 4
MAX_TWO_VIEW_DRIFT_M = 0.12
TOL_M = 0.002
TOL_DEG = 2.0
MAX_LATERAL_STEP_M = 0.015
MAX_AXIAL_STEP_M = 0.040
MAX_YAW_STEP_DEG = 60.0
GAIN = 0.8
LATERAL_GATE_M = 0.005
PROBE_STEP_M = 0.0075
MIN_QUALITY = 0.3


def validate_camera_calibration(camera: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate pinhole intrinsic_K (3x3) and rigid T_world_from_optical (4x4)."""
    if not isinstance(camera, dict):
        return None
    if camera.get("intrinsic_K") is None or camera.get("T_world_from_optical") is None:
        return None
    try:
        K = np.asarray(camera["intrinsic_K"], dtype=float)
        T = np.asarray(camera["T_world_from_optical"], dtype=float)
    except Exception:
        return None
    if K.shape != (3, 3) or T.shape != (4, 4):
        return None
    if not (np.all(np.isfinite(K)) and np.all(np.isfinite(T))):
        return None
    if float(K[0, 0]) <= 1e-6 or float(K[1, 1]) <= 1e-6:
        return None
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=0.05):
        return None
    if abs(float(np.linalg.det(R)) - 1.0) > 0.05:
        return None
    return K, T


def _cam_center_and_rays(K: np.ndarray, T: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return camera optical center (3,) and unit world ray directions (N, 3) for pixel coords (u=col, v=row)."""
    R = T[:3, :3]
    origin = T[:3, 3]
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    dirs_cam = np.column_stack(((uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(uv), dtype=float)))
    dirs_world = dirs_cam @ R.T
    norms = np.linalg.norm(dirs_world, axis=1, keepdims=True)
    dirs_world = dirs_world / np.maximum(norms, 1e-12)
    return origin, dirs_world


def _project_points(camera: dict[str, Any], pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project Nx3 world points to (uv [N,2] as (col,row), depth_z [N])."""
    K = np.asarray(camera["intrinsic_K"], dtype=float)
    T = np.asarray(camera["T_world_from_optical"], dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    pts = np.asarray(pts_world, dtype=float).reshape(-1, 3)
    p_cam = (pts - t) @ R
    depth = p_cam[:, 2]
    z_safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    u = K[0, 0] * (p_cam[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (p_cam[:, 1] / z_safe) + K[1, 2]
    return np.column_stack((u, v)), depth


def _in_view_uv(camera: dict[str, Any], point: np.ndarray, shape: tuple[int, int]) -> list[float] | None:
    uv, depth = _project_points(camera, point[None, :])
    u, v = uv[0]
    h, w = shape
    if not (depth[0] > 0 and 0 <= u < w and 0 <= v < h):
        return None
    # Keep one-decimal reporting inside the image even at the last subpixel.
    return [min(round(float(u), 1), w - 0.1), min(round(float(v), 1), h - 0.1)]


def _ray_plane_z(origin: np.ndarray, dirs: np.ndarray, plane_z: float) -> tuple[np.ndarray, np.ndarray]:
    """Intersect rays (origin + t*dir) with horizontal plane z = plane_z."""
    dz = dirs[:, 2]
    valid_dir = np.abs(dz) > 1e-6
    t = np.where(valid_dir, (plane_z - float(origin[2])) / np.where(valid_dir, dz, 1.0), -1.0)
    ok = valid_dir & (t > 0.01) & (t < 4.0)
    pts = origin[None, :] + t[:, None] * dirs
    return pts, ok


def _fit_circle(xy: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Robust 2-pass algebraic circle fit with MAD outlier rejection."""
    def _solve(p: np.ndarray):
        A = np.column_stack((p, np.ones(len(p), dtype=float)))
        b = -(p ** 2).sum(axis=1)
        D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
        c = -0.5 * np.array([D, E], dtype=float)
        r = math.sqrt(max(float(c @ c - F), 1e-12))
        res = np.linalg.norm(p - c, axis=1) - r
        return c, r, res

    c, r, res = _solve(xy)
    keep = np.abs(res) <= max(3.0 * float(np.median(np.abs(res))), 1e-4)
    if int(keep.sum()) >= max(MIN_OUTLINE, len(xy) // 2):
        c, r, res = _solve(xy[keep])
    return c, r, float(np.sqrt(np.mean(res ** 2)))


def _select_primary_component(clean_mask: np.ndarray, usable: np.ndarray, seed_uv=None) -> np.ndarray | None:
    """Prefer the component nearest a projected reference, breaking ties by usable area."""
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return None
    best_cid = -1
    best_key = None
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < MIN_OUTLINE:
            continue
        comp = labels == cid
        usable_area = int(np.count_nonzero(comp & usable))
        if usable_area < 3:
            continue
        distance = 0.
        if seed_uv is not None:
            y, x = np.nonzero(comp)
            distance = float(np.min((x - seed_uv[0]) ** 2 + (y - seed_uv[1]) ** 2))
        key = (-distance, usable_area, area)
        if best_key is None or key > best_key:
            best_key = key
            best_cid = cid
    if best_cid < 1:
        return None
    return labels == best_cid


def _outline(comp_mask: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    contours, _ = cv2.findContours(comp_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), dtype=float), np.zeros(0, dtype=bool)
    c = max(contours, key=cv2.contourArea)[:, 0].astype(float)
    iu = np.clip(c[:, 0].astype(int), 0, usable.shape[1] - 1)
    iv = np.clip(c[:, 1].astype(int), 0, usable.shape[0] - 1)
    return c, usable[iv, iu]


def _footprint(
    K: np.ndarray,
    T: np.ndarray,
    usable_comp_mask: np.ndarray,
    outline_uv: np.ndarray,
    ok_px: np.ndarray,
    plane_z: float,
) -> dict[str, Any] | None:
    origin, dirs = _cam_center_and_rays(K, T, outline_uv[ok_px])
    pts, ok = _ray_plane_z(origin, dirs, plane_z)
    p2 = pts[ok][:, :2]
    if len(p2) < MIN_OUTLINE:
        return None
    centre_c, radius, rms = _fit_circle(p2)
    # Sample PCA & centroid strictly from usable pixels of the selected connected component.
    ys, xs = np.nonzero(usable_comp_mask)
    if len(xs) < 3:
        return None
    idx = np.linspace(0, len(xs) - 1, min(len(xs), 3000)).astype(int)
    _, dirs_q = _cam_center_and_rays(K, T, np.column_stack((xs[idx], ys[idx])))
    q_pts, okq = _ray_plane_z(origin, dirs_q, plane_z)
    q2 = q_pts[okq][:, :2]
    if len(q2) < 3:
        return None
    cov = np.cov(q2.T)
    if not np.all(np.isfinite(cov)):
        return None
    w, V = np.linalg.eigh(cov)
    ratio = math.sqrt(max(float(w[1]), 1e-12) / max(float(w[0]), 1e-12))
    is_round = bool(ratio < 1.5 and rms < ROUND_RMS * radius and float(ok_px.mean()) > 0.3)
    if is_round:
        # Reject extrapolated centers before they can also seed two-view height.
        camera = {"intrinsic_K": K, "T_world_from_optical": T}
        is_round = _in_view_uv(camera, np.r_[centre_c, plane_z], usable_comp_mask.shape) is not None
    centre = centre_c if is_round else q2.mean(axis=0)
    # Distance to the nearest edge of an oriented rectangle in the footprint plane.
    local = p2 @ V
    edge_gap = np.minimum(local - local.min(axis=0), local.max(axis=0) - local).min(axis=1)
    box_rms = float(np.sqrt(np.mean(edge_gap ** 2)))
    if not (np.all(np.isfinite(centre)) and math.isfinite(radius) and math.isfinite(rms)):
        return None
    return {
        "centre": centre,
        "radius": float(radius),
        "round": is_round,
        "rms": float(rms),
        "box_rms": box_rms,
        "minor": V[:, 0],
        "ratio": float(ratio),
    }


def _two_view_height(view: dict[str, Any], prev: dict[str, Any]) -> tuple[float, float] | None:
    """Estimate horizontal plane height from apparent center & radius parallax between two wrist viewpoints."""
    try:
        cam0 = np.asarray(view["cam"], dtype=float).reshape(3)
        cam1 = np.asarray(prev["cam"], dtype=float).reshape(3)
    except Exception:
        return None
    if not (np.all(np.isfinite(cam0)) and np.all(np.isfinite(cam1))):
        return None
    baseline = float(np.linalg.norm(cam0 - cam1))
    if baseline < MIN_BASELINE_M or baseline > MAX_TWO_VIEW_DRIFT_M:
        return None
    a, b, c, z = [], [], [], []
    for v in (view, prev):
        try:
            cam = np.asarray(v["cam"], dtype=float).reshape(3)
            centre = np.asarray(v["centre"], dtype=float).reshape(2)
            h0_v = float(v["h0"])
            rad_v = float(v["radius"])
        except Exception:
            return None
        if not (np.all(np.isfinite(centre)) and math.isfinite(h0_v) and math.isfinite(rad_v) and rad_v > 0.0):
            return None
        s = h0_v - float(cam[2])
        if abs(s) < 1e-4:
            return None
        a.append((centre - cam[:2]) / s)
        b.append(rad_v / abs(s))
        c.append(cam[:2])
        z.append(float(cam[2]))
    A = np.r_[a[0] - a[1], b[1] - b[0]]
    y = np.r_[c[1] - c[0] - z[1] * a[1] + z[0] * a[0], z[1] * b[1] - z[0] * b[0]]
    norm_a = float(np.linalg.norm(A))
    if not math.isfinite(norm_a) or norm_a < MIN_GAIN_H:
        return None
    h = float((A @ y) / (A @ A))
    spread = float(np.sqrt(np.mean((A * h - y) ** 2)) / norm_a * math.sqrt(3.0))
    if not (math.isfinite(h) and math.isfinite(spread)):
        return None
    return h, spread


def _turn_deg(finger_xy: np.ndarray, axis_xy: np.ndarray) -> float:
    ang = math.degrees(math.atan2(
        float(finger_xy[0] * axis_xy[1] - finger_xy[1] * axis_xy[0]),
        float(finger_xy @ axis_xy),
    ))
    return ((ang + 90.0) % 180.0) - 90.0


def _wrap_rad(rad: float) -> float:
    return ((rad + math.pi) % (2.0 * math.pi)) - math.pi


def _valid_step(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _horizontal_lateral_probe(
    T: np.ndarray,
    approach: np.ndarray,
    lateral_vec: np.ndarray,
    *,
    away_from_vec: np.ndarray | None = None,
    step_m: float = PROBE_STEP_M,
) -> np.ndarray | None:
    """Return a pure horizontal probe step orthogonal to approach (zero axial advance AND zero world-Z descent).

    When ``away_from_vec`` (current camera minus anchor camera) is supplied from a prior unverified probe,
    steps monotonically away from the anchor so baseline accumulates without oscillating back toward zero.
    """
    z_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    horiz_ortho = np.cross(approach, z_hat)
    h_norm = float(np.linalg.norm(horiz_ortho))
    if h_norm > 1e-6:
        u_h = horiz_ortho / h_norm  # Guaranteed u_h @ approach == 0 AND u_h[2] == 0.0!
        if away_from_vec is not None:
            away_proj = float(away_from_vec @ u_h)
            if abs(away_proj) > 1e-4:
                return math.copysign(step_m, away_proj) * u_h
        proj = float(lateral_vec @ u_h)
        if abs(proj) * GAIN >= MIN_BASELINE_M:
            return math.copysign(step_m, proj) * u_h
        sgn = 1.0 if float(T[:3, 0] @ u_h) >= 0.0 else -1.0
        return (sgn * step_m) * u_h
    # Approach is strictly vertical (|approach[2]| == 1 within 1e-6): any horizontal XY vector has step[2]==0 and step@approach==0.
    if away_from_vec is not None:
        away_h = np.array([float(away_from_vec[0]), float(away_from_vec[1]), 0.0], dtype=float)
        an = float(np.linalg.norm(away_h))
        if an > 1e-4:
            return step_m * (away_h / an)
    lat_h = np.array([float(lateral_vec[0]), float(lateral_vec[1]), 0.0], dtype=float)
    side = GAIN * lat_h
    sn = float(np.linalg.norm(side))
    if sn >= MIN_BASELINE_M:
        return side * (step_m / sn)
    for cand in (T[:3, 0], np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
        v = np.array([float(cand[0]), float(cand[1]), 0.0], dtype=float)
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            return step_m * (v / n)
    return None


def measure_wrist_alignment(
    camera: dict[str, Any],
    tcp_pos: np.ndarray | list[float],
    tcp_quat_wxyz: np.ndarray | list[float],
    mask: np.ndarray,
    *,
    mode: str = "over_point",
    z_m: float | None = None,
    ref_xyz: np.ndarray | list[float] | None = None,
    expected_radius_m: float | None = None,
    pin_ref_z: bool = True,
    above_m: float = 0.0,
    robot_mask: np.ndarray | None = None,
    prev_measurement: dict[str, Any] | None = None,
    table_z_m: float | None = None,
    seg_score: float | None = None,
    snapshot_step: int | None = None,
) -> dict[str, Any]:
    """Compute a bounded lateral-first pose only for an in-view target with sufficient fit quality."""
    if mode not in MODES:
        return {"ok": False, "error": f"mode must be one of {MODES}"}

    cal = validate_camera_calibration(camera)
    if cal is None:
        return {"ok": False, "error": "invalid_camera_calibration"}
    K, T = cal
    # Optical +Z is the forward ray. Grazing views stretch silhouettes across the support plane.
    if T[2, 2] > -math.sin(math.radians(25.0)):
        return {"ok": False, "error": "oblique_view_unsupported", "next_pose": None}

    try:
        tcp = np.asarray(tcp_pos, dtype=float).reshape(3)
        qwxyz = np.asarray(tcp_quat_wxyz, dtype=float).reshape(4)
        q_norm = float(np.linalg.norm(qwxyz))
        if not (np.all(np.isfinite(tcp)) and np.all(np.isfinite(qwxyz)) and q_norm > 1e-6):
            return {"ok": False, "error": "invalid_tcp_pose"}
        qwxyz = qwxyz / q_norm
        R_tcp = Rotation.from_quat([qwxyz[1], qwxyz[2], qwxyz[3], qwxyz[0]]).as_matrix()
    except Exception:
        return {"ok": False, "error": "invalid_tcp_pose"}

    try:
        above_val = float(above_m)
        if not math.isfinite(above_val):
            return {"ok": False, "error": "invalid_numeric_input"}
        if z_m is not None:
            z_m = float(z_m)
            if not math.isfinite(z_m):
                return {"ok": False, "error": "invalid_numeric_input"}
        if table_z_m is not None:
            table_z_m = float(table_z_m)
            if not math.isfinite(table_z_m):
                return {"ok": False, "error": "invalid_numeric_input"}
        r3_arr = None
        if ref_xyz is not None:
            r3_arr = np.asarray(ref_xyz, dtype=float).reshape(3)
            if not np.all(np.isfinite(r3_arr)):
                return {"ok": False, "error": "invalid_numeric_input"}
    except Exception:
        return {"ok": False, "error": "invalid_numeric_input"}

    mask_b = np.asarray(mask, dtype=bool)
    if mask_b.ndim != 2 or not mask_b.any():
        return {"ok": False, "error": "empty_target_mask"}
    h_img, w_img = mask_b.shape
    if robot_mask is not None:
        rmask = np.asarray(robot_mask, dtype=bool)
        if rmask.shape == mask_b.shape:
            clean_mask = mask_b & ~rmask
        else:
            rmask = np.zeros((h_img, w_img), dtype=bool)
            clean_mask = mask_b
    else:
        rmask = np.zeros((h_img, w_img), dtype=bool)
        clean_mask = mask_b
    if not clean_mask.any():
        return {"ok": False, "error": "mask_fully_occluded_by_robot"}

    usable = np.zeros((h_img, w_img), dtype=bool)
    if h_img > 2 * BORDER_PX and w_img > 2 * BORDER_PX:
        usable[BORDER_PX : h_img - BORDER_PX, BORDER_PX : w_img - BORDER_PX] = True
    else:
        usable[:, :] = True
    k = 2 * FINGER_PX + 1
    usable &= ~cv2.dilate(rmask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)

    seed_uv = _in_view_uv(camera, r3_arr, mask_b.shape) if r3_arr is not None else None
    comp_mask = _select_primary_component(clean_mask, usable, seed_uv)
    if comp_mask is None:
        return {
            "ok": False,
            "error": "insufficient_clean_outline",
            "message": "No connected target component has enough pixels clear of image borders or fingers.",
        }
    usable_comp = comp_mask & usable

    outline_uv, ok_px = _outline(comp_mask, usable)
    if int(ok_px.sum()) < MIN_OUTLINE:
        return {
            "ok": False,
            "error": "insufficient_clean_outline",
            "message": "Too little of the target outline is clear of image borders or fingers; back off slightly or re-center.",
        }

    cam_origin = T[:3, 3]
    tcp_uv_arr, _ = _project_points(camera, tcp[None, :])
    tcp_uv = tcp_uv_arr[0]

    ref_uv = None
    if r3_arr is not None:
        ruv, rdep = _project_points(camera, r3_arr[None, :])
        if float(rdep[0]) > 0.01:
            ref_uv = ruv[0]
        if z_m is None and pin_ref_z:
            z_m = float(r3_arr[2])

    depth_pinned = z_m is not None
    h0 = float(z_m) if depth_pinned else (float(table_z_m) if table_z_m is not None else float(tcp[2]) - 0.10)
    fp0 = _footprint(K, T, usable_comp, outline_uv, ok_px, h0)
    if fp0 is None:
        return {"ok": False, "error": "outline_plane_intersection_failed"}

    view = {"cam": cam_origin.tolist(), "h0": h0, "centre": fp0["centre"].tolist(), "radius": fp0["radius"]}
    depth_info: dict[str, Any] = {
        "source": "pinned_z" if depth_pinned else ("table" if table_z_m is not None else "approx"),
        "z_m": round(h0, 5),
        "two_view_height_m": None,
        "spread_mm": None,
        "two_view_origin_step": None,
        "kept_hops": 0,
    }
    floor_guard = (float(table_z_m) - 0.01) if table_z_m is not None else -1.0

    # Only pair with a compatible previous observation that has affirmative bounded step age and target proximity.
    cur_step = int(snapshot_step) if _valid_step(snapshot_step) else None
    prev_step = (
        int(prev_measurement["snapshot_step"])
        if isinstance(prev_measurement, dict) and _valid_step(prev_measurement.get("snapshot_step"))
        else None
    )
    prev_ok = (
        isinstance(prev_measurement, dict)
        and bool(prev_measurement.get("ok"))
        and prev_measurement.get("mode") == mode
        and isinstance(prev_measurement.get("view"), dict)
        and cur_step is not None
        and prev_step is not None
        and (0 <= cur_step - prev_step <= MAX_TWO_VIEW_AGE_STEPS)
    )
    if prev_ok:
        try:
            prev_centre = np.asarray(prev_measurement["view"]["centre"], dtype=float).reshape(2)
            if not np.all(np.isfinite(prev_centre)) or float(np.linalg.norm(fp0["centre"] - prev_centre)) > 0.04:
                prev_ok = False
        except Exception:
            prev_ok = False

    if prev_ok:
        hv = _two_view_height(view, prev_measurement["view"])
        hv_valid = (
            hv is not None
            and hv[1] < H_SPREAD_M
            and floor_guard < hv[0] < float(cam_origin[2]) - 0.02
        )
        if hv_valid:
            depth_info["two_view_height_m"] = round(hv[0], 5)
            depth_info["spread_mm"] = round(hv[1] * 1e3, 2)
            if not depth_pinned:
                depth_info["source"] = "two_view"
                depth_info["z_m"] = round(hv[0], 5)
                depth_info["two_view_origin_step"] = cur_step
                depth_info["kept_hops"] = 0
        elif not depth_pinned:
            # Invalidate prior two_view depth if ANY fresh two-view triangulation attempt returned an invalid/inconsistent fit!
            contradictory = hv is not None
            prev_depth = prev_measurement.get("depth") if isinstance(prev_measurement.get("depth"), dict) else {}
            prev_src = str(prev_depth.get("source", ""))
            prev_z = prev_depth.get("z_m")
            prev_hops = int(prev_depth.get("kept_hops") or 0)
            prev_origin = prev_depth.get("two_view_origin_step")
            try:
                prev_cam = np.asarray(prev_measurement["view"]["cam"], dtype=float).reshape(3)
                cam_drift = float(np.linalg.norm(cam_origin - prev_cam))
            except Exception:
                cam_drift = math.inf
            origin_fresh = (
                cur_step is not None
                and _valid_step(prev_origin)
                and (0 <= cur_step - int(prev_origin) <= MAX_TWO_VIEW_AGE_STEPS)
            )
            if (
                not contradictory
                and prev_src in ("two_view", "two_view_kept")
                and isinstance(prev_z, (int, float))
                and not isinstance(prev_z, bool)
                and math.isfinite(float(prev_z))
                and prev_hops < MAX_TWO_VIEW_KEPT_HOPS
                and cam_drift <= MAX_TWO_VIEW_DRIFT_M
                and origin_fresh
                and floor_guard < float(prev_z) < float(cam_origin[2]) - 0.02
            ):
                depth_info["source"] = "two_view_kept"
                depth_info["z_m"] = round(float(prev_z), 5)
                depth_info["two_view_origin_step"] = int(prev_origin)
                depth_info["kept_hops"] = prev_hops + 1

    h = float(depth_info["z_m"])
    fp = fp0 if abs(h - h0) < 1e-9 else _footprint(K, T, usable_comp, outline_uv, ok_px, h)
    if fp is None:
        return {"ok": False, "error": "outline_plane_intersection_failed"}

    point = np.array([float(fp["centre"][0]), float(fp["centre"][1]), h], dtype=float)
    approach = R_tcp[:, 0]
    pointing_down = bool(float(approach[2]) < -0.9)
    finger_xy_norm = float(np.linalg.norm(R_tcp[:2, 1]))
    finger_xy = R_tcp[:2, 1] / max(finger_xy_norm, 1e-9)
    dyaw_deg: float | None = None

    if mode == "grasp_point" and ref_uv is not None:
        orig, rdir = _cam_center_and_rays(K, T, ref_uv[None, :])
        ref_pts, ok_ref = _ray_plane_z(orig, rdir, h)
        if fp["round"] and bool(ok_ref[0]):
            u = ref_pts[0, :2] - fp["centre"]
            u_norm = float(np.linalg.norm(u))
            if u_norm > 1e-6:
                u = u / u_norm
                point = np.array([
                    float(fp["centre"][0] + fp["radius"] * u[0]),
                    float(fp["centre"][1] + fp["radius"] * u[1]),
                    h,
                ], dtype=float)
                if pointing_down:
                    dyaw_deg = _turn_deg(finger_xy, u)
        else:
            pts_ok = outline_uv[ok_px]
            j = int(np.argmin(np.linalg.norm(pts_ok - ref_uv, axis=1)))
            orig2, dir2 = _cam_center_and_rays(K, T, pts_ok[j : j + 1])
            p2_hit, ok_p2 = _ray_plane_z(orig2, dir2, h)
            if bool(ok_p2[0]):
                point = p2_hit[0]

    # Only align finger jaw yaw with minor PCA axis in grasp_point mode (never unsolicited yaw in over_point).
    if mode == "grasp_point" and dyaw_deg is None and fp["ratio"] >= ELONGATED and pointing_down:
        dyaw_deg = _turn_deg(finger_xy, fp["minor"])

    # A requested grasp rim can still project outside the image even with a visible center.
    tgt_uv = _in_view_uv(camera, point, mask_b.shape)
    if tgt_uv is None:
        return {"ok": False, "error": "target_center_out_of_view", "next_pose": None}

    goal = point + (np.array([0.0, 0.0, above_val], dtype=float) if mode == "over_point" else np.zeros(3))
    offset_world = goal - tcp
    error_m = float(np.linalg.norm(offset_world))
    along = float(offset_world @ approach)
    lateral_vec = offset_world - along * approach
    lateral_err_m = float(np.linalg.norm(lateral_vec))

    depth_unverified = depth_info["source"] in ("table", "approx")
    outline_used = float(ok_px.mean())
    if fp["round"]:
        fit_q = 1.0 - min(1.0, fp["rms"] / max(fp["radius"], 1e-6) / (2.0 * ROUND_RMS))
    else:
        excess_radius = max(0.0, fp["radius"] - max(.080, expected_radius_m or 0.0))
        fit_q = 1.0 / (1.0 + (fp["box_rms"] / .008) ** 2 + (excess_radius / .035) ** 2)
        # A border sliver cannot establish both ends of the long axis.
        if outline_used < .6 and fp["ratio"] > 4 and np.any(comp_mask & ~usable):
            fit_q = min(fit_q, .25)
    if r3_arr is not None:
        jump = float(np.linalg.norm(point[:2] - r3_arr[:2]))
        fit_q /= 1.0 + (jump / .040) ** 2
    quality_score = min(1.0, outline_used / 0.5) * fit_q
    if depth_unverified:
        quality_score = min(quality_score, 0.35)

    # Compute lateral-first bounded proportional next_pose (pure lateral probe when depth is unverified).
    cur_rpy = quaternion_to_rpy(qwxyz)
    quality_ok = quality_score >= MIN_QUALITY
    aligned = bool(quality_ok and not depth_unverified and error_m < TOL_M and (dyaw_deg is None or abs(dyaw_deg) < TOL_DEG))
    next_pose: list[float] | None = None
    step_reason: str
    if aligned:
        step_reason = f"within_tolerance ({error_m * 1e3:.1f} mm)"
    elif not quality_ok:
        step_reason = f"low_quality ({quality_score:.2f} < {MIN_QUALITY}; depth={depth_info['source']})"
    else:
        if depth_unverified:
            # Never descend in world Z or advance along the approach axis when target height is unverified;
            # take a strictly horizontal, approach-orthogonal probe step (>= 5 mm baseline) accumulating away from anchor.
            step_m = min(.025, max(PROBE_STEP_M, 1.5 * MIN_GAIN_H * abs(cam_origin[2] - h0)))
            away_vec = None
            if (prev_ok and isinstance(prev_measurement, dict)
                    and (prev_measurement.get("depth") or {}).get("source") in ("table", "approx")):
                try:
                    prev_cam = np.asarray(prev_measurement["view"]["cam"], dtype=float).reshape(3)
                    if np.all(np.isfinite(prev_cam)):
                        dv = cam_origin - prev_cam
                        if float(np.linalg.norm(dv)) + step_m <= MAX_TWO_VIEW_DRIFT_M:
                            away_vec = dv
                except Exception:
                    away_vec = None
            step = _horizontal_lateral_probe(T, approach, lateral_vec, away_from_vec=away_vec, step_m=step_m)
            if step is None:
                step_reason = "probe_unavailable (height unverified and no horizontal approach-orthogonal probe found)"
                next_pose = None
            else:
                step_reason = "lateral_probe_step (height unverified)"
                next_xyz = tcp + step
                next_rpy = [
                    _wrap_rad(float(cur_rpy[0])),
                    _wrap_rad(float(cur_rpy[1])),
                    _wrap_rad(float(cur_rpy[2])),
                ]
                next_pose = [round(float(v), 5) for v in (*next_xyz.tolist(), *next_rpy)]
        else:
            along_cmd = along
            step_reason = "proportional_step"
            if lateral_err_m > LATERAL_GATE_M and along > 0.0:
                along_cmd = 0.0
                step_reason = "sideways_first (suppressing forward advance until lateral error <= 5 mm)"
            side = GAIN * lateral_vec
            side_n = float(np.linalg.norm(side))
            if side_n > MAX_LATERAL_STEP_M:
                side = side * (MAX_LATERAL_STEP_M / side_n)
            step = side + float(np.clip(GAIN * along_cmd, -MAX_AXIAL_STEP_M, MAX_AXIAL_STEP_M)) * approach
            yaw_delta_rad = 0.0
            if dyaw_deg is not None and abs(dyaw_deg) >= TOL_DEG:
                yaw_delta_rad = math.radians(float(np.clip(GAIN * dyaw_deg, -MAX_YAW_STEP_DEG, MAX_YAW_STEP_DEG)))
            next_xyz = tcp + step
            next_rpy = [
                _wrap_rad(float(cur_rpy[0])),
                _wrap_rad(float(cur_rpy[1])),
                _wrap_rad(float(cur_rpy[2]) + yaw_delta_rad),
            ]
            next_pose = [round(float(v), 5) for v in (*next_xyz.tolist(), *next_rpy)]

    if depth_unverified:
        step_reason += " target_xyz_m is a temporary table-plane placeholder. "
        if next_pose is not None:
            step_reason += "Execute the one-step horizontal next_pose parallax probe and remeasure, or pass explicit z_m."
        else:
            step_reason += "Obtain a clearer view and pass explicit z_m."

    return {
        "ok": quality_ok,
        **({} if quality_ok else {"error": "low_quality"}),
        "mode": mode,
        "aligned": aligned,
        "step_reason": step_reason,
        "error_m": round(error_m, 5),
        "lateral_error_m": round(lateral_err_m, 5),
        "axial_error_m": round(along, 5),
        "dyaw_deg": None if dyaw_deg is None else round(float(dyaw_deg), 2),
        "offset_world_m": [round(float(v), 5) for v in offset_world.tolist()],
        "target_xyz_m": [round(float(v), 5) for v in point.tolist()],
        "goal_xyz_m": [round(float(v), 5) for v in goal.tolist()],
        "tcp_xyz_m": [round(float(v), 5) for v in tcp.tolist()],
        "next_pose": next_pose,
        "depth": depth_info,
        "quality": {
            "q": round(float(quality_score), 3),
            "outline_used": round(outline_used, 3),
            "round": fp["round"],
            "fit_rms_mm": round(fp["rms"] * 1e3, 2),
            "ratio": round(fp["ratio"], 3),
            "radius_m": round(fp["radius"], 4),
            **({"seg_score": round(float(seg_score), 3)} if seg_score is not None else {}),
        },
        "uv": {
            "target": tgt_uv,
            "tcp": [round(float(v), 1) for v in tcp_uv.tolist()],
        },
        "view": view,
        "snapshot_step": cur_step,
    }


def render_alignment_overlay(
    rgb_bytes: bytes,
    mask: np.ndarray,
    camera: dict[str, Any],
    tcp_pos: np.ndarray | list[float],
    target_xyz: np.ndarray | list[float],
    goal_xyz: np.ndarray | list[float] | None = None,
) -> bytes:
    """Render an annotated wrist RGB PNG with clean contour, TCP crosshair, and target center/arrow."""
    img = Image.open(BytesIO(rgb_bytes)).convert("RGB")
    arr = np.asarray(img).copy()
    h_img, w_img = arr.shape[:2]
    contours, _ = cv2.findContours(np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(arr, contours, -1, (40, 235, 80), 2)
    pil = Image.fromarray(arr)
    draw = ImageDraw.Draw(pil)

    def _cross(uv, color, label, r=7):
        u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
        if 0 <= u < w_img and 0 <= v < h_img:
            draw.line([(u - r, v), (u + r, v)], fill=color, width=2)
            draw.line([(u, v - r), (u, v + r)], fill=color, width=2)
            draw.ellipse([u - 3, v - 3, u + 3, v + 3], outline=color, width=2)
            draw.text((min(w_img - 55, u + 8), max(2, v - 12)), label, fill=color)
            return (u, v)
        return None

    if validate_camera_calibration(camera) is not None:
        pts = [np.asarray(tcp_pos, float), np.asarray(target_xyz, float)]
        if goal_xyz is not None:
            pts.append(np.asarray(goal_xyz, float))
        uvs, depths = _project_points(camera, np.stack(pts))
        p_tcp = _cross(uvs[0], (0, 230, 255), "TCP") if depths[0] > 0.01 else None
        p_tgt = _cross(uvs[1], (255, 225, 0), "TGT") if depths[1] > 0.01 else None
        if p_tcp is not None and p_tgt is not None:
            draw.line([p_tcp, p_tgt], fill=(255, 140, 0), width=2)
    buf = BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()
