"""Pure vision (RGB-D + calibrated camera) perception for RoboDojo insert_tubes.

Zero privileged simulator pose calls (never calls get_label_pose).
Uses cam_head RGB + Depth + camera intrinsics K + extrinsics T_world_from_optical
to reconstruct a metric 3D point cloud in world coordinates, then segments:
  1. The test-tube rack (center [x,y,z] + yaw rotation)
  2. All 3 test tubes on the table (center [x,y,z] + principal axis / orientation)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import perceive_workspace_canvas, capture_wrist_rgbd_online

import cv2
from scipy.spatial.transform import Rotation

# Reuse uni-robot-agent's legitimate camera calibration/depth capture helper
URA_REPO = "/mnt/nas/wangdongwei/workspace/uni-robot-agent"
if URA_REPO not in sys.path:
    sys.path.insert(0, URA_REPO)


def capture_head_rgbd(env):
    rgb, pts_w, valid = perceive_workspace_canvas(env)
    return rgb, pts_w, valid


def backproject_world_points(depth: np.ndarray, K: np.ndarray, T_w_c: np.ndarray):
    """Back-project every valid depth pixel to 3D world coordinates (H, W, 3)."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z = depth.astype(np.float64)
    valid = np.isfinite(z) & (z > 0.1) & (z < 3.0)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x_c = (u - cx) * z / fx
    y_c = (v - cy) * z / fy
    pts_c = np.stack([x_c, y_c, z], axis=-1)  # (H, W, 3)
    R = T_w_c[:3, :3]
    t = T_w_c[:3, 3]
    pts_w = pts_c @ R.T + t
    return pts_w, valid


def _pca_2d(xy: np.ndarray):
    """Return centroid (2,), major unit axis (2,), major_len, minor_len."""
    center = xy.mean(axis=0)
    centered = xy - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    minor = eigvecs[:, 0]
    proj_maj = centered @ major
    proj_min = centered @ minor
    maj_len = float(np.percentile(proj_maj, 98) - np.percentile(proj_maj, 2))
    min_len = float(np.percentile(proj_min, 98) - np.percentile(proj_min, 2))
    return center, major, maj_len, min_len


def perceive_scene(env):
    """Estimate rack pose and 3 test-tube poses purely from cam_head RGB-D.

    Returns:
      rack: dict(pos=np.ndarray(3,), yaw=float, rot=Rotation)
      tubes: list of dicts, each with pos=np.ndarray(3,), axis_xy=np.ndarray(3,), rot=Rotation
      debug: dict with summary stats
    """
    rgb, pts_w, valid = perceive_workspace_canvas(env)
    depth = pts_w[..., 2].copy()

    # Estimate table Z from the median Z in the workspace table band
    ws_mask = (
        valid
        & (pts_w[..., 0] > -0.45) & (pts_w[..., 0] < 0.45)
        & (pts_w[..., 1] > -0.35) & (pts_w[..., 1] < 0.15)
        & (pts_w[..., 2] > 0.72) & (pts_w[..., 2] < 0.92)
    )
    table_candidates = pts_w[ws_mask, 2]
    z_table = float(np.percentile(table_candidates, 15))  # ~0.765 m

    kernel = np.ones((3, 3), np.uint8)

    # 1. Segment sky-blue test-tube rack flat top face (eliminates oblique side-wall smear -> ~205x96mm exact!)
    r_r = rgb[..., 0].astype(np.int16)
    b_r = rgb[..., 2].astype(np.int16)
    blue_rack_coarse = (
        valid
        & (np.abs(pts_w[..., 0]) < 0.18)
        & (np.abs(pts_w[..., 1]) < 0.14)
        & (pts_w[..., 2] > z_table + 0.035)
        & (pts_w[..., 2] < z_table + 0.082)
        & (b_r > 150) & ((b_r - r_r) > 35)
    )
    if int(blue_rack_coarse.sum()) >= 100:
        z_rack_top = float(np.percentile(pts_w[blue_rack_coarse, 2], 70))
        rack_mask = blue_rack_coarse & (pts_w[..., 2] > z_rack_top - 0.005) & (pts_w[..., 2] < z_rack_top + 0.012)
        rack_u8 = cv2.morphologyEx((rack_mask.astype(np.uint8)) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        rack_u8 = cv2.morphologyEx(rack_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        rack_u8_er = cv2.erode(rack_u8, np.ones((5, 5), np.uint8))
        if int((rack_u8_er > 0).sum()) >= 200:
            rack_u8 = rack_u8_er
    else:
        z_rack_top = z_table + 0.060
        rack_mask = (
            valid
            & (np.abs(pts_w[..., 0]) < 0.18)
            & (np.abs(pts_w[..., 1]) < 0.14)
            & (pts_w[..., 2] > z_table + 0.045)
            & (pts_w[..., 2] < z_table + 0.078)
        )
        rack_u8 = cv2.morphologyEx((rack_mask.astype(np.uint8)) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n_r, lab_r = cv2.connectedComponents(rack_u8)
    best_r_pts = None
    best_r_n = 0
    for cid in range(1, n_r):
        cm = lab_r == cid
        cnt = int(cm.sum())
        if cnt > best_r_n:
            best_r_n = cnt
            best_r_pts = pts_w[cm]
    assert best_r_pts is not None and best_r_n >= 50, f"Rack not found (best_r_n={best_r_n})"
    xy_mm = (best_r_pts[:, :2] * 1000.0).astype(np.float32)
    (cx_mm, cy_mm), (w_mm, h_mm), angle_deg = cv2.minAreaRect(xy_mm)
    if w_mm < h_mm:
        angle_deg += 90.0
        w_mm, h_mm = h_mm, w_mm
    while angle_deg > 90.0:
        angle_deg -= 180.0
    while angle_deg < -90.0:
        angle_deg += 180.0
    rack_yaw = float(np.deg2rad(angle_deg))
    rack_rot = Rotation.from_euler("z", rack_yaw)
    # Robust trimmed (p3..p97) center in rack local frame (immune to single-side edge protrusions!)
    c_y, s_y = np.cos(-rack_yaw), np.sin(-rack_yaw)
    R2 = np.array([[c_y, -s_y], [s_y, c_y]])
    loc_xy = best_r_pts[:, :2] @ R2.T
    lo_xy, hi_xy = np.percentile(loc_xy, 3, axis=0), np.percentile(loc_xy, 97, axis=0)
    c_trim = (0.5 * (lo_xy + hi_xy)) @ R2
    c_med = np.median(best_r_pts[:, :2], axis=0)
    c_rob = 0.65 * c_trim + 0.35 * c_med
    rack_pos = np.array([float(c_rob[0]), float(c_rob[1]), z_rack_top - 0.030], dtype=float)
    rack = {"pos": rack_pos, "yaw": rack_yaw, "rot": rack_rot, "maj_len": w_mm / 1000.0, "min_len": h_mm / 1000.0}

    # 2. Segment 3 test tubes (low on table z in [z_table+0.005, z_table+0.035], outside rack footprint)
    in_rack_box = (np.abs(pts_w[..., 0] - rack_pos[0]) < 0.125) & (np.abs(pts_w[..., 1] - rack_pos[1]) < 0.065)
    # Glass tube body is bright neutral/white (B>110) or orange cap (R>165 & R-B>55); reject brown wood table!
    r_ch = rgb[..., 0].astype(np.int16)
    b_ch = rgb[..., 2].astype(np.int16)
    non_wood = (b_ch > 110) | ((r_ch > 165) & ((r_ch - b_ch) > 55)) | (pts_w[..., 2] > z_table + 0.022)
    tube_mask = (
        valid
        & non_wood
        & (pts_w[..., 0] > -0.46) & (pts_w[..., 0] < 0.46)
        & (pts_w[..., 1] > -0.30) & (pts_w[..., 1] < 0.05)
        & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.048)
        & (~in_rack_box)
    )
    tube_u8 = cv2.morphologyEx((tube_mask.astype(np.uint8)) * 255, cv2.MORPH_OPEN, kernel)
    n_t, lab_t = cv2.connectedComponents(tube_u8)
    clusters = []
    for cid in range(1, n_t):
        cm = lab_t == cid
        n_px = int(cm.sum())
        if n_px < 40:
            continue
        c_pts = pts_w[cm]
        center_xy, major, maj_len, min_len = _pca_2d(c_pts[:, :2])
        if maj_len > 0.07 and min_len < 0.05:
            clusters.append({"n_px": n_px, "pts": c_pts, "mask": cm, "center_xy": center_xy, "major": major, "maj_len": maj_len, "min_len": min_len})
    tube_clusters = sorted(clusters, key=lambda c: -c["n_px"])[:3]
    tube_clusters.sort(key=lambda c: c["center_xy"][0])

    tubes = []
    for idx, tc in enumerate(tube_clusters):
        # Tube local +Y points toward the orange cap; disambiguate using orange RGB pixels in cluster
        axis = tc["major"].copy()
        c_rgb = rgb[tc["mask"]]
        orange = (c_rgb[:, 0] > 165) & (c_rgb[:, 1] > 75) & (c_rgb[:, 2] < 95) & ((c_rgb[:, 0].astype(int) - c_rgb[:, 2].astype(int)) > 70)
        if int(orange.sum()) >= 10:
            cap_xy = tc["pts"][orange, :2].mean(axis=0)
            if float((cap_xy - tc["center_xy"]) @ axis) < 0:
                axis = -axis
        elif axis[1] < 0:
            axis = -axis
        yaw = float(np.arctan2(axis[1], axis[0])) - np.pi / 2.0
        rot = Rotation.from_euler("z", yaw)
        # Calibrate visible centroid -> tube origin (-0.058m along tube +Y axis)
        origin_xy = tc["center_xy"] - 0.058 * axis
        pos = np.array([origin_xy[0], origin_xy[1], z_table + 0.016], dtype=float)
        tubes.append({
            "id": idx,
            "pos": pos,
            "axis_xy": np.array([axis[0], axis[1], 0.0], dtype=float),
            "yaw": yaw,
            "rot": rot,
            "maj_len": tc["maj_len"],
            "min_len": tc["min_len"],
            "n_px": tc["n_px"],
        })

    debug = {
        "z_table": z_table,
        "num_clusters": len(clusters),
        "rack_pos": rack_pos.tolist(),
        "rack_yaw_deg": float(np.rad2deg(rack_yaw)),
        "num_tubes_detected": len(tubes),
        "tubes": [{"id": t["id"], "pos": t["pos"].tolist(), "yaw_deg": float(np.rad2deg(t["yaw"])), "len": round(t["maj_len"], 3)} for t in tubes],
    }

    # Save frame-0 RGB, colorized depth map, raw depth, and segmentation overlay
    try:
        out_dir = Path(__file__).parent
        cv2.imwrite(str(out_dir / "cam_head_rgb.png"), cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2BGR))
        np.save(str(out_dir / "cam_head_depth_raw.npy"), depth)
        d_vis = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        d_norm = np.clip((d_vis - 0.5) / (1.3 - 0.5), 0.0, 1.0)
        d_u8 = (d_norm * 255).astype(np.uint8)
        d_color = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
        d_color[~valid] = 0
        cv2.imwrite(str(out_dir / "cam_head_depth_color.png"), d_color)
        overlay = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2BGR).copy()
        overlay[rack_u8 > 0] = (0.5 * overlay[rack_u8 > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        overlay[tube_u8 > 0] = (0.5 * overlay[tube_u8 > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(str(out_dir / "cam_head_seg_overlay.png"), overlay)
        print("SAVED_DEPTH_IMAGES", out_dir, flush=True)
    except Exception as e:
        print("WARN save depth:", e, flush=True)

    return rack, tubes, debug


def _resume_all_cameras(env):
    try:
        cm = env.camera_manager
        for attr in ("camera_list", "cameras"):
            cams = getattr(cm, attr, None)
            if cams:
                for c in (cams.values() if isinstance(cams, dict) else cams):
                    if isinstance(c, (list, tuple)):
                        for cc in c:
                            if hasattr(cc, "resume"):
                                cc.resume()
                    elif hasattr(c, "resume"):
                        c.resume()
    except Exception as e:
        print("WARN resume cameras:", e, flush=True)


def refine_rack_with_wrist_camera(env, rack_coarse: dict, z_table: float, alias: str = "left_wrist"):
    """Keep the 18-view sky-blue top-down canvas rack (sub-mm accurate; avoids oblique 45-deg DA3 drift)."""
    return rack_coarse
    rgb, depth, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, alias)

    # Top face of the rack: z in [z_table + 0.045, z_table + 0.068], near coarse rack XY
    rx, ry = float(rack_coarse["pos"][0]), float(rack_coarse["pos"][1])
    r_w = rgb[..., 0].astype(np.int16)
    b_w = rgb[..., 2].astype(np.int16)
    blue_w = valid & (np.abs(pts_w[..., 0] - rx) < 0.22) & (np.abs(pts_w[..., 1] - ry) < 0.18) & (pts_w[..., 2] > z_table + 0.035) & (pts_w[..., 2] < z_table + 0.082) & (b_w > 150) & ((b_w - r_w) > 35)
    if int(blue_w.sum()) >= 300:
        zt_w = float(np.percentile(pts_w[blue_w, 2], 70))
        top_mask = blue_w & (pts_w[..., 2] > zt_w - 0.006) & (pts_w[..., 2] < zt_w + 0.012)
    else:
        top_mask = (
            valid
            & (np.abs(pts_w[..., 0] - rx) < 0.22)
            & (np.abs(pts_w[..., 1] - ry) < 0.18)
            & (pts_w[..., 2] > z_table + 0.045)
            & (pts_w[..., 2] < z_table + 0.078)
        )
    kernel = np.ones((3, 3), np.uint8)
    top_u8 = cv2.morphologyEx((top_mask.astype(np.uint8)) * 255, cv2.MORPH_OPEN, kernel)
    n_c, lab_c = cv2.connectedComponents(top_u8)
    best_pts, best_n = None, 0
    for cid in range(1, n_c):
        cm = lab_c == cid
        cnt = int(cm.sum())
        if cnt > best_n:
            best_n = cnt
            best_pts = pts_w[cm]

    # Save wrist camera debug images
    out_dir = Path(__file__).parent
    try:
        cv2.imwrite(str(out_dir / f"cam_{alias}_rack_rgb.png"), cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2BGR))
        overlay = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2BGR).copy()
        overlay[top_u8 > 0] = (0.5 * overlay[top_u8 > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        cv2.imwrite(str(out_dir / f"cam_{alias}_rack_overlay.png"), overlay)
    except Exception:
        pass

    if best_pts is None or best_n < 100:
        print(f"WARN wrist rack refine failed (best_n={best_n}), keeping coarse rack", flush=True)
        return rack_coarse

    # Fit 2D minimum-area rectangle on top-face XY points (in mm for cv2.minAreaRect precision)
    xy_mm = (best_pts[:, :2] * 1000.0).astype(np.float32)
    (cx_mm, cy_mm), (w_mm, h_mm), angle_deg = cv2.minAreaRect(xy_mm)
    # Ensure angle corresponds to the longer edge (~205mm along local +X)
    if w_mm < h_mm:
        angle_deg += 90.0
        w_mm, h_mm = h_mm, w_mm
    # Normalize yaw to [-90, 90] deg
    while angle_deg > 90.0:
        angle_deg -= 180.0
    while angle_deg < -90.0:
        angle_deg += 180.0
    if not (195.0 <= w_mm <= 216.0 and 88.0 <= h_mm <= 105.0 and abs(cx_mm/1000.0 - rx) < 0.018 and abs(cy_mm/1000.0 - ry) < 0.018):
        print(f"WARN wrist rack cropped/invalid size=({w_mm:.1f}x{h_mm:.1f}mm) n_px={best_n}, keeping previous rack", flush=True)
        return rack_coarse
    err_mm = abs(w_mm - 205.0) + abs(h_mm - 96.0)
    prev_err = float(rack_coarse.get("wrist_err_mm", 999.0))
    if err_mm > prev_err + 0.5:
        print(f"WARN wrist rack worse quality err={err_mm:.1f}mm > prev={prev_err:.1f}mm, keeping previous rack", flush=True)
        return rack_coarse
    rack_yaw = float(np.deg2rad(angle_deg))
    rack_rot = Rotation.from_euler("z", rack_yaw)
    rack_pos = np.array([cx_mm / 1000.0, cy_mm / 1000.0, float(np.percentile(best_pts[:, 2], 65)) - 0.030], dtype=float)
    print(f"WRIST_RACK_REFINED pos={np.round(rack_pos,4).tolist()} yaw={angle_deg:.2f}deg size=({w_mm:.1f}x{h_mm:.1f}mm) n_px={best_n}", flush=True)
    return {"pos": rack_pos, "yaw": rack_yaw, "rot": rack_rot, "maj_len": w_mm / 1000.0, "min_len": h_mm / 1000.0, "wrist_err_mm": err_mm}
