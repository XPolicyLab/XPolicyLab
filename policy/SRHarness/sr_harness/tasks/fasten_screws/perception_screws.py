import sys
import cv2
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import perceive_workspace_canvas, capture_wrist_rgbd_online
from sr_harness.sam3_seg import segment_sam3

from scipy.optimize import linear_sum_assignment

if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in sys.path:
    sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")

from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry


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
    except Exception:
        pass


def backproject_world_points(depth: np.ndarray, K: np.ndarray, T_w_c: np.ndarray):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z = depth.astype(np.float64)
    valid = np.isfinite(z) & (z > 0.05) & (z < 3.0)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pts_c = np.stack([x, y, z], axis=-1)
    R = T_w_c[:3, :3]
    t = T_w_c[:3, 3]
    pts_w = np.einsum("ij,hwj->hwi", R, pts_c) + t
    return pts_w, valid


def perceive_screws_scene(env, preview_dir=None):
    """Pure RGB-D + SAM3 perception: segment all nuts (short) and bolts (tall) on the table,
    extract median CIE-Lab color for each, and match 3 (nut, bolt) pairs by color."""
    rgb, pts_w, valid = perceive_workspace_canvas(env)

    ws = valid & (pts_w[..., 0] > -0.48) & (pts_w[..., 0] < 0.48) & (pts_w[..., 1] > -0.30) & (pts_w[..., 1] < 0.05) & (pts_w[..., 2] > 0.65) & (pts_w[..., 2] < 0.85)
    z_table = float(np.median(pts_w[ws, 2]))

    # SAM3 union mask rescues dark-colored nuts/bolts and sharpens foreground segmentation
    sam_union = np.zeros(rgb.shape[:2], dtype=bool)
    sam_cnt = 0
    try:
        sam = segment_sam3(rgb, ["nut", "bolt", "screw"], score_thresh=0.20)
        for pname in ("nut", "bolt", "screw"):
            for d in sam.get(pname, []):
                if 20 <= d["area"] <= 3500:
                    sam_union |= d["mask"]
                    sam_cnt += 1
    except Exception as e:
        print(f"WARN SAM3 screws canvas: {e}", flush=True)

    bright = (rgb[..., 0].astype(float) + rgb[..., 1].astype(float) + rgb[..., 2].astype(float)) / 3.0
    obj_mask = (
        valid
        & (pts_w[..., 0] > -0.48) & (pts_w[..., 0] < 0.48)
        & (pts_w[..., 1] > -0.28) & (pts_w[..., 1] < -0.02)
        & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.062)
        & ((bright >= 65.0) | sam_union)
    )
    mask_u8 = obj_mask.astype(np.uint8) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    lab_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float64)

    cands = []
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 45:
            continue
        cm = labels == cid
        c_pts = pts_w[cm]
        z_max = float(np.percentile(c_pts[:, 2], 97))
        h_mm = (z_max - z_table) * 1000.0
        lab_med = np.median(lab_img[cm], axis=0)
        rgb_med = np.median(rgb[cm], axis=0)
        cands.append({"c_pts": c_pts, "z_max": z_max, "h_mm": h_mm, "area": area, "lab": lab_med, "rgb": [int(x) for x in rgb_med]})

    print(f"SAM3_SCREWS_CANVAS sam_dets={sam_cnt} cands={len(cands)} z_table={z_table:.4f}", flush=True)
    cands.sort(key=lambda c: c["area"], reverse=True)
    cands = cands[:6]
    cands.sort(key=lambda c: c["h_mm"], reverse=True)
    n_bolts = min(3, len(cands) // 2)
    bolts, nuts = [], []
    for idx_c, c in enumerate(cands):
        c_pts, z_max, h_mm = c["c_pts"], c["z_max"], c["h_mm"]
        if idx_c < n_bolts:
            top_pts = c_pts[c_pts[:, 2] > z_table + 0.028]
            if len(top_pts) < 10:
                top_pts = c_pts
            cx = float(0.5 * (np.percentile(top_pts[:, 0], 5) + np.percentile(top_pts[:, 0], 95)))
            cy = float(0.5 * (np.percentile(top_pts[:, 1], 5) + np.percentile(top_pts[:, 1], 95)))
            bolts.append({"pos": np.array([cx, cy, z_table], dtype=float), "z_top": z_max, "h_mm": round(h_mm, 1), "area": c["area"], "lab": c["lab"], "rgb": c["rgb"]})
        else:
            top_pts = c_pts[c_pts[:, 2] > z_table + 0.011]
            if len(top_pts) < 10:
                top_pts = c_pts
            cx = float(0.5 * (np.percentile(top_pts[:, 0], 5) + np.percentile(top_pts[:, 0], 95)))
            cy = float(0.5 * (np.percentile(top_pts[:, 1], 5) + np.percentile(top_pts[:, 1], 95)))
            nuts.append({"pos": np.array([cx, cy, z_table + 0.0095], dtype=float), "z_top": z_max, "h_mm": round(h_mm, 1), "area": c["area"], "lab": c["lab"], "rgb": c["rgb"]})

    pairs = []
    if len(nuts) > 0 and len(bolts) > 0:
        cost = np.zeros((len(nuts), len(bolts)), dtype=float)
        for i, n in enumerate(nuts):
            for j, b in enumerate(bolts):
                d_lab = n["lab"] - b["lab"]
                cost[i, j] = float(np.sqrt(0.5 * d_lab[0] ** 2 + 2.0 * d_lab[1] ** 2 + 2.0 * d_lab[2] ** 2))
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            pairs.append({
                "nut": nuts[r],
                "bolt": bolts[c],
                "color_dist": round(float(cost[r, c]), 2),
            })

    debug = {
        "z_table": round(z_table, 5),
        "sam_dets": sam_cnt,
        "n_nuts": len(nuts),
        "n_bolts": len(bolts),
        "pairs": [
            {
                "nut_xy": [round(float(p["nut"]["pos"][0]), 4), round(float(p["nut"]["pos"][1]), 4)],
                "nut_rgb": p["nut"]["rgb"],
                "bolt_xy": [round(float(p["bolt"]["pos"][0]), 4), round(float(p["bolt"]["pos"][1]), 4)],
                "bolt_rgb": p["bolt"]["rgb"],
                "color_dist": p["color_dist"],
            }
            for p in pairs
        ],
    }
    return pairs, z_table, debug


def _fit_hex_angle(pts_xy: np.ndarray) -> float:
    """Fit the dominant flat-to-flat normal angle (in radians, mod pi/3) of a 2D hexagon point cloud."""
    if len(pts_xy) < 20:
        return 0.0
    c = np.mean(pts_xy, axis=0)
    rel = pts_xy - c
    hull_idx = cv2.convexHull(rel.astype(np.float32), returnPoints=False).reshape(-1)
    if len(hull_idx) < 3:
        return 0.0
    hull = rel[hull_idx]
    cos6, sin6 = 0.0, 0.0
    for i in range(len(hull)):
        p0, p1 = hull[i], hull[(i + 1) % len(hull)]
        e = p1 - p0
        L = float(np.linalg.norm(e))
        if L < 0.002:
            continue
        ang = float(np.arctan2(-e[0], e[1]))
        cos6 += L * np.cos(6.0 * ang)
        sin6 += L * np.sin(6.0 * ang)
    if abs(cos6) + abs(sin6) < 1e-6:
        return 0.0
    return float(np.arctan2(sin6, cos6) / 6.0)


def inspect_hex_nut_wrist(env, nut_xy: np.ndarray, z_table: float, alias: str):
    """Top-down wrist RGB-D + SAM3 inspection of a hexagonal nut: returns refined (xy, hex_yaw_rad)."""
    try:
        rgb, _, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, alias)

        dist = np.hypot(pts_w[..., 0] - nut_xy[0], pts_w[..., 1] - nut_xy[1])
        m_base = valid & (dist < 0.032) & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.025)
        m = m_base
        src = "depth"
        try:
            sam = segment_sam3(rgb, ["nut"], score_thresh=0.20)
            best_m, best_n = None, 0
            for d in sam.get("nut", []):
                md = cv2.dilate(d["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                mi = md & m_base
                n = int(mi.sum())
                if n >= 80 and n > best_n:
                    best_n = n
                    best_m = mi
                    src = f"SAM3({d['score']:.2f})"
            if best_m is not None:
                m = best_m
        except Exception:
            pass

        pts = pts_w[m]
        if len(pts) < 40:
            print(f"WRIST_NUT_INSPECT skip: too few pts ({len(pts)})", flush=True)
            return nut_xy.copy(), 0.0
        cx = float(0.5 * (np.percentile(pts[:, 0], 3) + np.percentile(pts[:, 0], 97)))
        cy = float(0.5 * (np.percentile(pts[:, 1], 3) + np.percentile(pts[:, 1], 97)))
        hex_yaw = _fit_hex_angle(pts[:, :2])
        print(f"WRIST_NUT_INSPECT ({alias}) src={src} n={len(pts)} xy={[round(cx,4), round(cy,4)]} hex_yaw_deg={round(np.rad2deg(hex_yaw),1)}", flush=True)
        return np.array([cx, cy], dtype=float), hex_yaw
    except Exception as e:
        print(f"WRIST_NUT_INSPECT err: {e}", flush=True)
        return nut_xy.copy(), 0.0


def inspect_bolt_wrist(env, bolt_xy: np.ndarray, z_table: float, alias: str):
    """Top-down wrist RGB-D + SAM3 inspection of a vertical bolt: returns refined (xy, z_top, bolt_yaw_rad)."""
    try:
        rgb, _, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, alias)

        dist = np.hypot(pts_w[..., 0] - bolt_xy[0], pts_w[..., 1] - bolt_xy[1])
        m_base = valid & (dist < 0.028) & (pts_w[..., 2] > z_table + 0.035) & (pts_w[..., 2] < z_table + 0.065)
        m = m_base
        src = "depth"
        try:
            sam = segment_sam3(rgb, ["bolt", "screw", "nut"], score_thresh=0.20)
            best_m, best_n = None, 0
            for pname in ("bolt", "screw", "nut"):
                for d in sam.get(pname, []):
                    md = cv2.dilate(d["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    mi = md & m_base
                    n = int(mi.sum())
                    if n >= 60 and n > best_n:
                        best_n = n
                        best_m = mi
                        src = f"SAM3({pname}:{d['score']:.2f})"
            if best_m is not None:
                m = best_m
        except Exception:
            pass

        pts = pts_w[m]
        if len(pts) < 30:
            print(f"WRIST_BOLT_INSPECT skip: too few pts ({len(pts)})", flush=True)
            return bolt_xy.copy(), z_table + 0.0525, 0.0
        cx = float(0.5 * (np.percentile(pts[:, 0], 3) + np.percentile(pts[:, 0], 97)))
        cy = float(0.5 * (np.percentile(pts[:, 1], 3) + np.percentile(pts[:, 1], 97)))
        z_top = float(np.clip(np.percentile(pts[:, 2], 97), z_table + 0.051, z_table + 0.056))
        m_base_hex = valid & (dist < 0.032) & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.022)
        bolt_yaw = _fit_hex_angle(pts_w[m_base_hex, :2]) if np.sum(m_base_hex) >= 30 else 0.0
        print(f"WRIST_BOLT_INSPECT ({alias}) src={src} n={len(pts)} xy={[round(cx,4), round(cy,4)]} z_top={round(z_top,4)} bolt_yaw_deg={round(np.rad2deg(bolt_yaw),1)}", flush=True)
        return np.array([cx, cy], dtype=float), z_top, bolt_yaw
    except Exception as e:
        print(f"WRIST_BOLT_INSPECT err: {e}", flush=True)
        return bolt_xy.copy(), z_table + 0.0525, 0.0
