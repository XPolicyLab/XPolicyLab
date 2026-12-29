import sys
from pathlib import Path
import cv2
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import perceive_workspace_canvas, capture_wrist_rgbd_online
from sr_harness.sam3_seg import segment_sam3

from scipy.spatial.transform import Rotation

if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in sys.path:
    sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")

from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry


def backproject_world_points(depth: np.ndarray, K: np.ndarray, T_w_c: np.ndarray):
    """Backproject every valid depth pixel to world coordinates (H, W, 3)."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z = depth.astype(np.float64)
    valid = np.isfinite(z) & (z > 0.05) & (z < 3.0)
    x_c = (u - K[0, 2]) * z / K[0, 0]
    y_c = (v - K[1, 2]) * z / K[1, 1]
    pts_c = np.stack([x_c, y_c, z], axis=-1)
    R = T_w_c[:3, :3]
    t = T_w_c[:3, 3]
    pts_w = np.einsum("ij,hwj->hwi", R, pts_c) + t
    return pts_w, valid


def _pca_2d(pts_xy: np.ndarray):
    center = pts_xy.mean(axis=0)
    centered = pts_xy - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    minor = eigvecs[:, 0]
    proj_maj = centered @ major
    proj_min = centered @ minor
    maj_len = float(np.percentile(proj_maj, 98) - np.percentile(proj_maj, 2))
    min_len = float(np.percentile(proj_min, 98) - np.percentile(proj_min, 2))
    # Symmetric midpoint along major axis is immune to uneven pixel density between glass & orange cap
    mid_maj = 0.5 * (float(np.percentile(proj_maj, 2)) + float(np.percentile(proj_maj, 98)))
    mid_min = float(np.median(proj_min))
    sym_center = center + mid_maj * major + mid_min * minor
    return sym_center, major, maj_len, min_len


def perceive_scene(env):
    """Estimate rack pose and 3 test-tube poses from Route-A calibrated canvas + SAM3 segmentation."""
    rgb, pts_w, valid = perceive_workspace_canvas(env)
    depth = pts_w[..., 2].copy()

    # Estimate table Z from the median Z in the workspace table band
    ws_mask = (
        valid
        & (pts_w[..., 0] > -0.45) & (pts_w[..., 0] < 0.45)
        & (pts_w[..., 1] > -0.30) & (pts_w[..., 1] < 0.15)
        & (pts_w[..., 2] > 0.65) & (pts_w[..., 2] < 0.85)
    )
    z_table = float(np.percentile(pts_w[ws_mask, 2], 15))
    kernel = np.ones((3, 3), np.uint8)

    # Run SAM3 once on top-down workspace canvas for crisp 2D rack + 3 test tube instance masks
    sam = {}
    try:
        sam = segment_sam3(rgb, ["blue object", "blue tray", "test tube"], score_thresh=0.22)
    except Exception as e:
        print(f"WARN SAM3 insert_tubes failed: {e}", flush=True)

    # 1. Segment sky-blue test-tube rack (SAM3 "blue object"/"blue tray" + top-face height filter)
    r_ch = rgb[..., 0].astype(np.int16)
    b_ch = rgb[..., 2].astype(np.int16)
    rack_box_roi = valid & (np.abs(pts_w[..., 0]) < 0.22) & (np.abs(pts_w[..., 1]) < 0.16)
    rack_src = "fallback"
    rack_u8 = None

    sam_rack_cands = []
    for pname in ("blue object", "blue tray"):
        for d in sam.get(pname, []):
            m_r = d["mask"] & rack_box_roi & (pts_w[..., 2] > z_table + 0.030) & (pts_w[..., 2] < z_table + 0.088)
            cnt = int(m_r.sum())
            if cnt >= 1200:
                sam_rack_cands.append((float(d["score"]), cnt, m_r, pname))
    if sam_rack_cands:
        sam_rack_cands.sort(key=lambda x: (-x[0], -x[1]))
        sc_r, _, m_sam_r, pname = sam_rack_cands[0]
        # Keep crisp flat upper top face ONLY, then close 22mm circular holes (19x19) into ONE solid rectangle
        # BEFORE gentle 3x3 perimeter trim so holes can NEVER split the rack in half!
        blue_top = m_sam_r & (b_ch > 140) & ((b_ch - r_ch) > 25)
        m_use = blue_top if int(blue_top.sum()) >= 800 else m_sam_r
        z_rack_top = float(np.percentile(pts_w[m_use, 2], 70))
        m_flat = m_use & (pts_w[..., 2] > z_rack_top - 0.008) & (pts_w[..., 2] < z_rack_top + 0.012)
        if int(m_flat.sum()) >= 600:
            m_use = m_flat
        m_clean = cv2.morphologyEx((m_use.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        rack_solid = cv2.morphologyEx(m_clean, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        cnts_r, _ = cv2.findContours(rack_solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts_r:
            big_c = max(cnts_r, key=cv2.contourArea)
            filled_r = np.zeros_like(rack_solid)
            cv2.drawContours(filled_r, [big_c], -1, 255, thickness=-1)
            filled_er = cv2.erode(filled_r, np.ones((3, 3), np.uint8))
            if int((filled_er > 0).sum()) >= 1500:
                filled_r = filled_er
            rack_u8 = np.where((filled_r > 0) & (m_clean > 0), 255, 0).astype(np.uint8)
            if int((rack_u8 > 0).sum()) < 800:
                rack_u8 = filled_r & (valid.astype(np.uint8) * 255)
        else:
            rack_u8 = m_clean
        rack_src = f"SAM3({pname}:{sc_r:.2f})"
    else:
        blue_rack = (
            valid
            & (np.abs(pts_w[..., 0]) < 0.20)
            & (np.abs(pts_w[..., 1]) < 0.16)
            & (pts_w[..., 2] > z_table + 0.035)
            & (pts_w[..., 2] < z_table + 0.085)
            & (b_ch > 150) & ((b_ch - r_ch) > 35)
        )
        if int(blue_rack.sum()) >= 400:
            z_rack_top = float(np.percentile(pts_w[blue_rack, 2], 70))
            rack_mask = blue_rack & (pts_w[..., 2] > z_rack_top - 0.006) & (pts_w[..., 2] < z_rack_top + 0.012)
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

    # Group rack_u8 with a 19x19 bridge so all top-face bridges around the 10 holes stay ONE component
    rack_grp = cv2.morphologyEx(rack_u8, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    n_r, lab_r = cv2.connectedComponents(rack_grp)
    best_r_pts = None
    best_r_n = 0
    for cid in range(1, n_r):
        cm = (lab_r == cid) & (rack_u8 > 0) & valid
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
    c_y, s_y = np.cos(-rack_yaw), np.sin(-rack_yaw)
    R2 = np.array([[c_y, -s_y], [s_y, c_y]])
    loc_xy = best_r_pts[:, :2] @ R2.T
    lo_xy, hi_xy = np.percentile(loc_xy, 2, axis=0), np.percentile(loc_xy, 98, axis=0)
    c_trim = (0.5 * (lo_xy + hi_xy)) @ R2
    c_med = np.median(best_r_pts[:, :2], axis=0)
    c_rob = 0.85 * c_trim + 0.15 * c_med
    rack_pos = np.array([float(c_rob[0]), float(c_rob[1]), z_rack_top - 0.030], dtype=float)
    rack = {"pos": rack_pos, "yaw": rack_yaw, "rot": rack_rot, "maj_len": w_mm / 1000.0, "min_len": h_mm / 1000.0}

    # 2. Segment 3 test tubes: SAM3 "test tube" instances first (full glass+cap silhouette!), fallback to height+color
    in_rack_box = (np.abs(pts_w[..., 0] - rack_pos[0]) < 0.125) & (np.abs(pts_w[..., 1] - rack_pos[1]) < 0.065)
    ws_tube = (
        valid
        & (pts_w[..., 0] > -0.46) & (pts_w[..., 0] < 0.46)
        & (pts_w[..., 1] > -0.30) & (pts_w[..., 1] < 0.06)
        & (~in_rack_box)
    )
    clusters = []
    sam_tube_count = 0
    for d in sam.get("test tube", []):
        cm = d["mask"] & ws_tube & (pts_w[..., 2] > z_table + 0.002) & (pts_w[..., 2] < z_table + 0.055)
        n_px = int(cm.sum())
        if n_px < 120:
            continue
        c_pts = pts_w[cm]
        center_xy, major, maj_len, min_len = _pca_2d(c_pts[:, :2])
        if not (0.070 <= maj_len <= 0.165 and min_len < 0.055):
            continue
        if any(np.linalg.norm(center_xy - ex["center_xy"]) < 0.030 for ex in clusters):
            continue
        clusters.append({
            "n_px": n_px, "pts": c_pts, "mask": cm, "center_xy": center_xy,
            "major": major, "maj_len": maj_len, "min_len": min_len, "score": float(d["score"]),
        })
        sam_tube_count += 1
        if len(clusters) >= 3:
            break

    tube_u8 = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for cl in clusters:
        tube_u8[cl["mask"]] = 255

    if len(clusters) < 3:
        non_wood = (b_ch > 110) | ((r_ch > 165) & ((r_ch - b_ch) > 55)) | (pts_w[..., 2] > z_table + 0.022)
        tube_mask = ws_tube & non_wood & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.048)
        fb_u8 = cv2.morphologyEx((tube_mask.astype(np.uint8)) * 255, cv2.MORPH_OPEN, kernel)
        n_t, lab_t = cv2.connectedComponents(fb_u8)
        fb_cands = []
        for cid in range(1, n_t):
            cm = lab_t == cid
            n_px = int(cm.sum())
            if n_px < 40:
                continue
            c_pts = pts_w[cm]
            center_xy, major, maj_len, min_len = _pca_2d(c_pts[:, :2])
            if maj_len > 0.07 and min_len < 0.05:
                if any(np.linalg.norm(center_xy - ex["center_xy"]) < 0.035 for ex in clusters):
                    continue
                fb_cands.append({"n_px": n_px, "pts": c_pts, "mask": cm, "center_xy": center_xy, "major": major, "maj_len": maj_len, "min_len": min_len})
        fb_cands.sort(key=lambda c: -c["n_px"])
        for fc in fb_cands[: max(0, 3 - len(clusters))]:
            clusters.append(fc)
            tube_u8[fc["mask"]] = 255

    tube_clusters = clusters[:3]
    tube_clusters.sort(key=lambda c: c["center_xy"][0])
    print(f"SAM3_TUBES rack_src={rack_src} rack_n={best_r_n} sam_tubes={sam_tube_count} total_tubes={len(tube_clusters)}", flush=True)

    tubes = []
    for idx, tc in enumerate(tube_clusters):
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
        "rack_src": rack_src,
        "sam_tubes": sam_tube_count,
        "num_clusters": len(clusters),
        "rack_pos": rack_pos.tolist(),
        "rack_yaw_deg": float(np.rad2deg(rack_yaw)),
        "num_tubes_detected": len(tubes),
        "tubes": [{"id": t["id"], "pos": t["pos"].tolist(), "yaw_deg": float(np.rad2deg(t["yaw"])), "len": round(t["maj_len"], 3)} for t in tubes],
    }

    try:
        out_dir = Path(__file__).parent
        cv2.imwrite(str(out_dir / "cam_head_rgb.png"), cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2BGR))
        np.save(str(out_dir / "cam_head_depth_raw.npy"), depth)
        overlay = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2BGR).copy()
        overlay[rack_u8 > 0] = (0.5 * overlay[rack_u8 > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        overlay[tube_u8 > 0] = (0.5 * overlay[tube_u8 > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(str(out_dir / "cam_head_seg_overlay.png"), overlay)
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
    """Keep the 18-view symmetric top-down canvas + SAM3 rack (avoids 45-deg oblique DA3 drift)."""
    return rack_coarse
