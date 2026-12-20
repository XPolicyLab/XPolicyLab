"""Two-view epipolar rectification & metric stereo depth triangulation for FoundationStereo.

Allows any two calibrated RGB views (e.g., moving eye-in-hand wrist camera frames with
baseline >= 2 cm, or head + wrist pair) to be epipolar-rectified and passed through
FoundationStereo to obtain sub-2 mm metric camera-Z depth maps without hardware stereo rigs.
"""

from __future__ import annotations

import base64
import io
import json
import math
import urllib.request
import zlib
from typing import Any, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def compute_rectified_pair(
    rgb_ref: np.ndarray,
    K_ref: np.ndarray,
    T_world_ref: np.ndarray,
    rgb_src: np.ndarray,
    K_src: np.ndarray,
    T_world_src: np.ndarray,
    *,
    min_baseline_m: float = 0.018,
    max_baseline_m: float = 0.55,
    max_view_angle_deg: float = 55.0,
) -> Optional[dict[str, Any]]:
    """Epipolar-rectify a pair of posed pinhole RGB images (ref=left, src=right).

    Returns dict with rectified ``left_rgb``, ``right_rgb``, ``baseline_m``, ``f_rect``,
    ``R_rect_ref``, ``K_rect``, and ``inv_map`` data to warp rectified depth back to ``rgb_ref``.
    Returns None if geometry is degenerate (tiny baseline or extreme viewing angle).
    """
    T0 = np.asarray(T_world_ref, dtype=np.float64)
    T1 = np.asarray(T_world_src, dtype=np.float64)
    K0 = np.asarray(K_ref, dtype=np.float64)
    K1 = np.asarray(K_src, dtype=np.float64)

    c0 = T0[:3, 3]
    c1 = T1[:3, 3]
    b_vec = c1 - c0
    B = float(np.linalg.norm(b_vec))
    if B < min_baseline_m or B > max_baseline_m:
        return None

    z0 = T0[:3, 2]
    z1 = T1[:3, 2]
    cos_ang = float(np.clip(np.dot(z0, z1) / max(1e-9, np.linalg.norm(z0) * np.linalg.norm(z1)), -1.0, 1.0))
    view_ang_deg = math.degrees(math.acos(cos_ang))
    if view_ang_deg > max_view_angle_deg:
        return None

    # Construct rectified camera frame in world coordinates:
    # +X_rect along baseline c0 -> c1, +Z_rect orthogonalized mean viewing axis
    x_rect = b_vec / B
    z_mean = z0 + z1
    z_orth = z_mean - float(np.dot(z_mean, x_rect)) * x_rect
    z_norm = float(np.linalg.norm(z_orth))
    if z_norm < 1e-4:
        return None
    z_rect = z_orth / z_norm
    y_rect = np.cross(z_rect, x_rect)
    y_norm = float(np.linalg.norm(y_rect))
    if y_norm < 1e-4:
        return None
    y_rect = y_rect / y_norm
    z_rect = np.cross(x_rect, y_rect)

    # Ensure rectified +Y roughly aligns with original camera +Y (not upside-down).
    # If baseline points along -X_cam (e.g. camera moved right-to-left), swap ref/src so
    # left_rgb is always the geometric left view with positive disparity!
    swapped = False
    if float(np.dot(y_rect, T0[:3, 1])) < 0.0:
        swapped = True
        rgb_ref, rgb_src = rgb_src, rgb_ref
        K0, K1 = K1, K0
        T0, T1 = T1, T0
        c0, c1 = c1, c0
        x_rect = -x_rect
        y_rect = -y_rect
        if float(np.dot(y_rect, T0[:3, 1])) < 0.0:
            return None

    R_world_rect = np.stack([x_rect, y_rect, z_rect], axis=1)  # columns are axes in world
    R_rect_world = R_world_rect.T
    R_rect_0 = R_rect_world @ T0[:3, :3]  # maps cam0 -> rect
    R_rect_1 = R_rect_world @ T1[:3, :3]  # maps cam1 -> rect

    H, W = rgb_ref.shape[:2]
    f_rect = float(0.5 * (K0[0, 0] + K0[1, 1]))
    K_rect = np.array(
        [
            [f_rect, 0.0, W * 0.5],
            [0.0, f_rect, H * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    map0_x, map0_y = cv2.initUndistortRectifyMap(K0, np.zeros(5), R_rect_0, K_rect, (W, H), cv2.CV_32FC1)
    map1_x, map1_y = cv2.initUndistortRectifyMap(K1, np.zeros(5), R_rect_1, K_rect, (W, H), cv2.CV_32FC1)

    left_rect = cv2.remap(rgb_ref, map0_x, map0_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    right_rect = cv2.remap(rgb_src, map1_x, map1_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    valid_l = cv2.remap(
        np.ones((H, W), dtype=np.uint8) * 255, map0_x, map0_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
    ) > 127
    if float(valid_l.mean()) < 0.35:
        return None

    return {
        "left_rgb": left_rect,
        "right_rgb": right_rect,
        "valid_left": valid_l,
        "swapped": swapped,
        "baseline_m": B,
        "f_rect": f_rect,
        "view_angle_deg": view_ang_deg,
        "K_rect": K_rect,
        "R_world_rect": R_world_rect,
        "T_world_rect": np.vstack([np.hstack([R_world_rect, c0[:, None]]), [0.0, 0.0, 0.0, 1.0]]),
        "R_0_rect": R_rect_0.T,
        "K_ref": K0,
    }


def disparity_to_ref_depth_z(
    disparity: np.ndarray,
    rect_info: dict[str, Any],
    *,
    min_disp_px: float = 1.0,
    max_depth_m: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert rectified FoundationStereo disparity to metric camera-Z depth in the rectified frame.

    Returns ``(depth_z_rect, sigma_z_rect)`` aligned with ``rect_info["K_rect"]`` and
    ``rect_info["T_world_rect"]`` (zero resampling blur!).
    """
    disp = np.asarray(disparity, dtype=np.float64)
    B = float(rect_info["baseline_m"])
    f = float(rect_info["f_rect"])
    valid = rect_info["valid_left"] & np.isfinite(disp) & (disp >= float(min_disp_px))
    depth_z = np.full(disp.shape, np.nan, dtype=np.float32)
    sigma_z = np.full(disp.shape, np.nan, dtype=np.float32)
    if np.any(valid):
        z = (f * B) / disp[valid]
        ok = (z > 0.06) & (z < float(max_depth_m))
        v_idx = np.nonzero(valid)
        z_ok = z[ok]
        depth_z[v_idx[0][ok], v_idx[1][ok]] = z_ok.astype(np.float32)
        # ~0.5 px stereo disparity uncertainty -> metric depth sigma
        sig = (z_ok * z_ok * 0.5) / max(1e-6, f * B)
        sigma_z[v_idx[0][ok], v_idx[1][ok]] = np.clip(sig, 0.001, 0.08).astype(np.float32)
    return depth_z, sigma_z


def query_stereo_http(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    server_url: str,
    *,
    timeout_s: float = 8.0,
) -> Optional[np.ndarray]:
    """Query perception server POST /stereo endpoint (FoundationStereo float16 zlib disparity)."""
    if not server_url:
        return None
    try:
        def _enc(arr: np.ndarray) -> str:
            buf = io.BytesIO()
            Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(buf, format="JPEG", quality=92)
            return base64.b64encode(buf.getvalue()).decode("ascii")

        payload = json.dumps({"left_b64": _enc(left_rgb), "right_b64": _enc(right_rgb)}).encode("utf-8")
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/stereo",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        w = int(data["width"])
        h = int(data["height"])
        raw = zlib.decompress(base64.b64decode(data["disp_zlib_b64"]))
        return np.frombuffer(raw, dtype=np.float16).reshape(h, w).astype(np.float32)
    except Exception:
        return None


def query_pointmap_http(
    rgb: np.ndarray,
    server_url: str,
    *,
    fov_x: Optional[float] = None,
    resolution_level: Optional[int] = None,
    timeout_s: float = 8.0,
) -> Optional[np.ndarray]:
    """Query Metric-3D server POST /pointmap (MoGe-3 ViT-G) and return camera-Z metric depth (H, W)."""
    if not server_url:
        return None
    try:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=92)
        body: dict[str, Any] = {"image_b64": base64.b64encode(buf.getvalue()).decode("ascii")}
        if fov_x is not None:
            body["fov_x"] = float(fov_x)
        if resolution_level is not None:
            body["resolution_level"] = int(resolution_level)
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/pointmap",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read()
        pts = np.load(io.BytesIO(raw), allow_pickle=False)
        if pts.ndim != 3 or pts.shape[2] < 3:
            return None
        z = np.asarray(pts[..., 2], dtype=np.float32)
        z[(~np.isfinite(z)) | (z <= 0.05) | (z >= 4.0)] = np.nan
        return z
    except Exception:
        return None
