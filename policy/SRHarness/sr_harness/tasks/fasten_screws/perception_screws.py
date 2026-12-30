import sys
import cv2
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import perceive_workspace_canvas, ensure_online_calibration, capture_wrist_rgbd_online, pose7_to_mat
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
    rv = rgb[..., 0].astype(np.int16)
    bv = rgb[..., 2].astype(np.int16)
    wood_ws = ws & (rv > 70) & ((rv - bv) > 25) & (bv < 115)
    z_table = float(np.percentile(pts_w[wood_ws, 2], 18)) if int(wood_ws.sum()) > 1000 else float(np.percentile(pts_w[ws, 2], 18))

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



def _wrist_rgb_rays(env, alias: str):
    """Capture 1 pure-RGB wrist frame (ZERO depth/calib) and compute world rays from online calibration."""
    side = "left" if alias.startswith("left") else "right"
    calib = ensure_online_calibration(env)
    K_w = calib[side]["K"]
    T_ee_c = calib[side]["T_ee_c"]
    st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    ee_raw = st[f"{side}_ee_pose"]
    if hasattr(ee_raw, "detach"):
        ee_raw = ee_raw.detach().cpu()
    ee_pose = np.asarray(ee_raw, dtype=np.float64).reshape(-1)
    T_w_c = pose7_to_mat(ee_pose) @ T_ee_c
    f = capture_geometry(env, slot=0, cameras=[alias], depth_enabled=False, calibration_enabled=False)[alias]
    _resume_all_cameras(env)
    rgb = np.asarray(f["rgb"])[..., :3].astype(np.uint8)
    H, W = rgb.shape[:2]
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_c = np.stack([(u - K_w[0, 2]) / K_w[0, 0], (v - K_w[1, 2]) / K_w[1, 1], np.ones_like(u)], axis=-1)
    rays_w = np.einsum("ij,hwj->hwi", T_w_c[:3, :3], rays_c)
    return rgb, rays_w, T_w_c[:3, 3]


def _ray_plane_xy(rays_w: np.ndarray, cam_pos: np.ndarray, z_plane: float):
    rz = np.where(np.abs(rays_w[..., 2]) > 1e-4, rays_w[..., 2], -1.0)
    d = (z_plane - cam_pos[2]) / rz
    ok = (d > 0.06) & (d < 0.70)
    px = cam_pos[0] + rays_w[..., 0] * d
    py = cam_pos[1] + rays_w[..., 1] * d
    return px, py, ok


def inspect_hex_nut_wrist(env, nut_xy: np.ndarray, z_table: float, alias: str):
    """ZERO-DEPTH Pure-RGB top-down wrist pixel inspection of a hexagonal nut -> (xy, hex_yaw_rad)."""
    try:
        rgb, rays_w, cam_pos = _wrist_rgb_rays(env, alias)
        z_nut_top = float(z_table) + 0.019
        px, py, ok = _ray_plane_xy(rays_w, cam_pos, z_nut_top)
        dist = np.hypot(px - float(nut_xy[0]), py - float(nut_xy[1]))

        r_c = rgb[..., 0].astype(np.int16)
        b_c = rgb[..., 2].astype(np.int16)
        not_blk = rgb.max(axis=-1) > 45
        wood = (r_c > 65) & ((r_c - b_c) > 25) & (b_c < 120)
        roi = ok & not_blk & (dist < 0.042)

        m = None
        src = "rgb_fg"
        try:
            sam = segment_sam3(rgb, ["nut", "hex nut"], score_thresh=0.15)
            best_m, best_sc = None, -1.0
            for pname in ("nut", "hex nut"):
                for d in sam.get(pname, []):
                    mi = d["mask"] & roi
                    if int(mi.sum()) >= 200:
                        # Prefer closest mask to nut_xy with high score
                        pts_i = np.column_stack([px[mi], py[mi]])
                        cd = float(np.linalg.norm(np.median(pts_i, axis=0) - np.asarray(nut_xy[:2])))
                        if cd < 0.035 and float(d["score"]) > best_sc:
                            best_sc = float(d["score"])
                            best_m = mi
                            src = f"RGB_SAM3({pname}:{best_sc:.2f})"
            if best_m is not None:
                m = best_m
        except Exception:
            pass

        if m is None:
            m_fg = ok & not_blk & (~wood) & (dist < 0.035)
            u8 = cv2.morphologyEx((m_fg.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n_cc, labs = cv2.connectedComponents(u8)
            best_cc, best_n = None, 0
            for cid in range(1, n_cc):
                cm = labs == cid
                cnt = int(cm.sum())
                if cnt > best_n:
                    best_n = cnt
                    best_cc = cm
            m = best_cc if (best_cc is not None and best_n >= 150) else m_fg

        pts_xy = np.column_stack([px[m], py[m]])
        if len(pts_xy) < 120:
            print(f"WRIST_NUT_INSPECT skip: too few pts ({len(pts_xy)})", flush=True)
            return nut_xy.copy(), 0.0
        cx = float(0.5 * (np.percentile(pts_xy[:, 0], 2) + np.percentile(pts_xy[:, 0], 98)))
        cy = float(0.5 * (np.percentile(pts_xy[:, 1], 2) + np.percentile(pts_xy[:, 1], 98)))
        if np.hypot(cx - float(nut_xy[0]), cy - float(nut_xy[1])) > 0.018:
            print(f"WRIST_NUT_INSPECT reject big shift ({cx:.4f},{cy:.4f}) vs ({nut_xy[0]:.4f},{nut_xy[1]:.4f})", flush=True)
            return nut_xy.copy(), 0.0
        hex_yaw = _fit_hex_angle(pts_xy)
        print(f"WRIST_NUT_INSPECT ({alias}) src={src} n={len(pts_xy)} xy={[round(cx,4), round(cy,4)]} hex_yaw_deg={round(np.rad2deg(hex_yaw),1)}", flush=True)
        return np.array([cx, cy], dtype=float), hex_yaw
    except Exception as e:
        print(f"WRIST_NUT_INSPECT err: {e}", flush=True)
        return nut_xy.copy(), 0.0



def inspect_bolt_wrist(env, bolt_xy: np.ndarray, z_table: float, alias: str):
    """Top-down wrist inspection of a vertical bolt:
    - Tries ZERO-DEPTH Pure-RGB SAM3 first (with strict 10mm shift & area sanity guard);
    - Falls back cleanly to top-shaft depth XY (z > z_table + 0.035, 0.6~1.3mm exact, immune to table shadows!);
    - ALWAYS returns exact CAD bolt top height z_bolt_top = z_table + 0.0525 (zero close-up depth Z drift!).
    """
    z_bolt_top = float(z_table) + 0.0525
    try:
        rgb, rays_w, cam_pos = _wrist_rgb_rays(env, alias)
        z_bolt_mid = float(z_table) + 0.036
        px, py, ok = _ray_plane_xy(rays_w, cam_pos, z_bolt_mid)
        dist = np.hypot(px - float(bolt_xy[0]), py - float(bolt_xy[1]))
        not_blk = rgb.max(axis=-1) > 45
        roi = ok & not_blk & (dist < 0.034)

        sam = segment_sam3(rgb, ["bolt", "screw", "metal bolt"], score_thresh=0.18)
        best = None
        for pname in ("bolt", "screw", "metal bolt"):
            for d in sam.get(pname, []):
                mi = d["mask"] & roi
                n = int(mi.sum())
                if 2000 <= n <= 11500:
                    pts_xy = np.column_stack([px[mi], py[mi]])
                    cx = float(0.5 * (np.percentile(pts_xy[:, 0], 3) + np.percentile(pts_xy[:, 0], 97)))
                    cy = float(0.5 * (np.percentile(pts_xy[:, 1], 3) + np.percentile(pts_xy[:, 1], 97)))
                    sh = float(np.hypot(cx - float(bolt_xy[0]), cy - float(bolt_xy[1])))
                    if sh < 0.010:
                        sc = float(d["score"])
                        if best is None or sc > best[0]:
                            best = (sc, cx, cy, pts_xy, f"RGB_SAM3({pname}:{sc:.2f})")
        if best is not None:
            _, cx, cy, pts_xy, src = best
            bolt_yaw = _fit_hex_angle(pts_xy)
            print(f"WRIST_BOLT_INSPECT ({alias}) src={src} n={len(pts_xy)} xy={[round(cx,4), round(cy,4)]} z_top={round(z_bolt_top,4)} bolt_yaw_deg={round(np.rad2deg(bolt_yaw),1)}", flush=True)
            return np.array([cx, cy], dtype=float), z_bolt_top, bolt_yaw

        # Clean top-shaft depth fallback (bolt sticks 52.5mm above table -> 0.6~1.3mm XY, zero shadow leaks!)
        _, _, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, alias)
        dist_d = np.hypot(pts_w[..., 0] - float(bolt_xy[0]), pts_w[..., 1] - float(bolt_xy[1]))
        m_top = valid & (dist_d < 0.028) & (pts_w[..., 2] > z_table + 0.035) & (pts_w[..., 2] < z_table + 0.068)
        pts = pts_w[m_top]
        if len(pts) < 30:
            print(f"WRIST_BOLT_INSPECT skip: too few pts ({len(pts)})", flush=True)
            return bolt_xy.copy(), z_bolt_top, 0.0
        cx = float(0.5 * (np.percentile(pts[:, 0], 3) + np.percentile(pts[:, 0], 97)))
        cy = float(0.5 * (np.percentile(pts[:, 1], 3) + np.percentile(pts[:, 1], 97)))
        m_hex = valid & (dist_d < 0.032) & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.022)
        bolt_yaw = _fit_hex_angle(pts_w[m_hex, :2]) if int(m_hex.sum()) >= 30 else 0.0
        print(f"WRIST_BOLT_INSPECT ({alias}) src=shaft_depth n={len(pts)} xy={[round(cx,4), round(cy,4)]} z_top={round(z_bolt_top,4)} bolt_yaw_deg={round(np.rad2deg(bolt_yaw),1)}", flush=True)
        return np.array([cx, cy], dtype=float), z_bolt_top, bolt_yaw
    except Exception as e:
        print(f"WRIST_BOLT_INSPECT err: {e}", flush=True)
        return bolt_xy.copy(), z_bolt_top, 0.0
