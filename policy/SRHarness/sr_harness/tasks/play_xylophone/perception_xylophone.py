import sys
import cv2
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import perceive_workspace_canvas
from sr_harness.sam3_seg import segment_sam3

from scipy.spatial.transform import Rotation

if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in sys.path:
    sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")

from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry

HIT_LOCAL = np.array([
    [ 0.147, -0.020, 0.014],
    [ 0.104, -0.017, 0.014],
    [ 0.062, -0.016, 0.014],
    [ 0.019, -0.015, 0.014],
    [-0.022, -0.014, 0.014],
    [-0.066, -0.013, 0.014],
    [-0.109, -0.011, 0.014],
    [-0.152, -0.006, 0.014],
], dtype=float)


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


def _fit_rect(pts_xy: np.ndarray):
    rect = cv2.minAreaRect(pts_xy.astype(np.float32))
    (cx, cy), (w, h), ang = rect
    if w < h:
        w, h = h, w
        ang += 90.0
    while ang >= 90.0:
        ang -= 180.0
    while ang < -90.0:
        ang += 180.0
    return float(cx), float(cy), float(w * 1000.0), float(h * 1000.0), float(ang)


def _largest_cc_mask(m: np.ndarray):
    num_l, labs = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    best_m, best_n = None, 0
    for lbl in range(1, num_l):
        cm = labs == lbl
        cnt = int(cm.sum())
        if cnt > best_n:
            best_n = cnt
            best_m = cm
    return best_m, best_n


def perceive_xylophone_scene(env):
    rgb, pts_w, valid = perceive_workspace_canvas(env)

    # Run SAM3 once on top-down workspace canvas for crisp xylophone + mallet masks
    sam = {}
    try:
        sam = segment_sam3(rgb, ["xylophone", "mallet", "drumstick"], score_thresh=0.20)
    except Exception as e:
        print(f"WARN SAM3 xylophone failed: {e}", flush=True)

    # Coarse table Z first, then exclude SAM3 xylophone mask so large xylophone never biases z_table up!
    ws_mask = valid & (pts_w[..., 0] > -0.45) & (pts_w[..., 0] < 0.45) & (pts_w[..., 1] > -0.30) & (pts_w[..., 1] < 0.25) & (pts_w[..., 2] > 0.70) & (pts_w[..., 2] < 0.82)
    z_table_rough = float(np.percentile(pts_w[ws_mask, 2], 12))

    # 1. Xylophone via SAM3 (fallback to largest depth cluster)
    c_xyl = None
    xyl_mask_excl = np.zeros(rgb.shape[:2], dtype=bool)
    xyl_src = "fallback"
    for d in sam.get("xylophone", []):
        m0 = d["mask"] & valid & (pts_w[..., 0] > -0.55) & (pts_w[..., 0] < 0.45) & (pts_w[..., 1] > -0.35) & (pts_w[..., 1] < 0.25)
        m_cc, cnt = _largest_cc_mask(m0)
        if m_cc is None or cnt < 2500:
            continue
        p = pts_w[m_cc]
        cx, cy, w_mm, h_mm, ang = _fit_rect(p[:, :2])
        if 300.0 <= w_mm <= 520.0 and 140.0 <= h_mm <= 280.0:
            xyl_mask_excl = cv2.dilate(m_cc.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            # Recompute clean z_table strictly outside xylophone!
            tbl_clean = ws_mask & (~xyl_mask_excl)
            z_table = float(np.percentile(pts_w[tbl_clean, 2], 12)) if int(tbl_clean.sum()) > 500 else z_table_rough
            # Erode 1px to drop boundary depth-flying smear
            m_er = cv2.erode(m_cc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            m_use = m_er & (pts_w[..., 2] > z_table + 0.004) & (pts_w[..., 2] < z_table + 0.070)
            if int(m_use.sum()) < 2000:
                m_use = m_cc
            p = pts_w[m_use]
            cx, cy, w_mm, h_mm, ang = _fit_rect(p[:, :2])
            c_xyl = {"cnt": int(m_use.sum()), "pts": p, "cx": cx, "cy": cy, "w_mm": w_mm, "h_mm": h_mm, "ang": ang}
            xyl_src = f"SAM3({d['score']:.2f})"
            break

    if c_xyl is None:
        z_table = z_table_rough

    # Legacy depth clusters (needed as fallback for xylophone and/or mallet)
    obj_mask = valid & (pts_w[..., 0] > -0.55) & (pts_w[..., 0] < 0.35) & (pts_w[..., 1] > -0.35) & (pts_w[..., 1] < 0.25) & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.060)
    num_labels, labels = cv2.connectedComponents(obj_mask.astype(np.uint8), connectivity=8)
    cands = []
    for lbl in range(1, num_labels):
        m = labels == lbl
        cnt = int(m.sum())
        if cnt < 120:
            continue
        p = pts_w[m]
        cx, cy, w_mm, h_mm, ang = _fit_rect(p[:, :2])
        cands.append({"cnt": cnt, "pts": p, "cx": cx, "cy": cy, "w_mm": w_mm, "h_mm": h_mm, "ang": ang, "mask": m})
    cands.sort(key=lambda c: c["cnt"], reverse=True)

    if c_xyl is None:
        if len(cands) < 1:
            return None, None, {"z_table": z_table, "num_cands": 0}
        c_xyl = cands[0]
        xyl_mask_excl = cv2.dilate(c_xyl["mask"].astype(np.uint8), np.ones((11, 11), np.uint8)) > 0

    # Long axis of xylophone: local +X points LEFT (x_dir[0] < 0) so hit_0 is leftmost, hit_7 is rightmost!
    yaw_x = np.deg2rad(c_xyl["ang"])
    x_dir = np.array([np.cos(yaw_x), np.sin(yaw_x)])
    if x_dir[0] > 0:
        yaw_x += np.pi
    rot_x = Rotation.from_euler("z", yaw_x)
    # Robust trimmed center in xylophone local frame (p2..p98)
    c_y, s_y = np.cos(-yaw_x), np.sin(-yaw_x)
    R2x = np.array([[c_y, -s_y], [s_y, c_y]])
    loc_x = c_xyl["pts"][:, :2] @ R2x.T
    cx_rob, cy_rob = (0.5 * (np.percentile(loc_x, 2, axis=0) + np.percentile(loc_x, 98, axis=0))) @ R2x
    # CAD center is [-0.0011, -0.0133, 0.0115]
    origin_x_xy = np.array([cx_rob, cy_rob]) - rot_x.apply([-0.00111, -0.01332, 0.0])[:2]
    xyl_pos = np.array([origin_x_xy[0], origin_x_xy[1], z_table], dtype=float)
    hits_world = np.array([xyl_pos + rot_x.apply(h) for h in HIT_LOCAL], dtype=float)
    xylophone = {"pos": xyl_pos, "yaw": float(yaw_x), "rot": rot_x, "hits": hits_world, "size": [round(c_xyl["w_mm"], 1), round(c_xyl["h_mm"], 1)]}

    # 2. Mallet via SAM3 ("mallet" / "drumstick"), strictly outside xylophone & inside table front
    c_mal = None
    mal_src = "fallback"
    sam_mal_cands = []
    for pname in ("mallet", "drumstick"):
        for d in sam.get(pname, []):
            m0 = (
                d["mask"] & valid & (~xyl_mask_excl)
                & (pts_w[..., 0] > -0.55) & (pts_w[..., 0] < 0.35)
                & (pts_w[..., 1] > -0.35) & (pts_w[..., 1] < 0.12)
                & (pts_w[..., 2] > z_table + 0.003) & (pts_w[..., 2] < z_table + 0.065)
            )
            m_cc, cnt = _largest_cc_mask(m0)
            if m_cc is None or cnt < 70:
                continue
            p = pts_w[m_cc]
            cx, cy, w_mm, h_mm, ang = _fit_rect(p[:, :2])
            if 155.0 <= w_mm <= 245.0 and h_mm <= 75.0:
                sam_mal_cands.append((float(d["score"]), {"cnt": cnt, "pts": p, "cx": cx, "cy": cy, "w_mm": w_mm, "h_mm": h_mm, "ang": ang}, pname))
    if sam_mal_cands:
        sam_mal_cands.sort(key=lambda x: (-x[0], -x[1]["cnt"]))
        sc_m, c_mal, pname = sam_mal_cands[0]
        mal_src = f"SAM3({pname}:{sc_m:.2f})"
    else:
        rem = [c for c in cands if np.hypot(c["cx"] - c_xyl["cx"], c["cy"] - c_xyl["cy"]) > 0.08]
        if not rem:
            return None, None, {"z_table": z_table, "num_cands": len(cands), "err": "NO_MALLET"}
        mal_cands = [c for c in rem if c["cy"] < 0.05 and 110.0 <= c["w_mm"] <= 230.0 and c["h_mm"] <= 70.0]
        c_mal = max(mal_cands if mal_cands else rem, key=lambda c: c["w_mm"])

    # Exact mallet localization via PCA + combined height & width ball-vs-handle disambiguation!
    m_pts = c_mal["pts"]
    xy_m = m_pts[:, :2]
    mu_m = xy_m.mean(axis=0)
    _, _, vt_m = np.linalg.svd(xy_m - mu_m, full_matrices=False)
    v_ax = vt_m[0]
    v_perp = vt_m[1]
    proj = (xy_m - mu_m) @ v_ax
    perp = (xy_m - mu_m) @ v_perp
    s_lo, s_hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99))
    mask_lo = proj < s_lo + 0.032
    mask_hi = proj > s_hi - 0.032
    end_lo = m_pts[mask_lo]
    end_hi = m_pts[mask_hi]
    z_lo = float(np.percentile(end_lo[:, 2], 90)) if len(end_lo) >= 5 else z_table
    z_hi = float(np.percentile(end_hi[:, 2], 90)) if len(end_hi) >= 5 else z_table
    w_lo = float(np.percentile(perp[mask_lo], 95) - np.percentile(perp[mask_lo], 5)) if len(end_lo) >= 5 else 0.0
    w_hi = float(np.percentile(perp[mask_hi], 95) - np.percentile(perp[mask_hi], 5)) if len(end_hi) >= 5 else 0.0
    # Beater ball is BOTH taller (~22mm vs 10mm) AND wider (~22mm vs 8mm handle)
    score_lo = (z_lo - z_table) * 1000.0 + 0.8 * (w_lo * 1000.0)
    score_hi = (z_hi - z_table) * 1000.0 + 0.8 * (w_hi * 1000.0)
    if score_hi > score_lo:
        v_ax = -v_ax
        proj = -proj
        s_lo, s_hi = -s_hi, -s_lo

    ball_strip = m_pts[proj < s_lo + 0.030]
    if len(ball_strip) >= 10:
        ball_top = ball_strip[ball_strip[:, 2] >= np.percentile(ball_strip[:, 2], 50)]
        ball_xy = np.median(ball_top[:, :2], axis=0)
        s_ball = s_lo + 0.011
        ball_xy = ball_xy + (s_ball - float((ball_xy - mu_m) @ v_ax)) * v_ax
    else:
        ball_xy = mu_m + (s_lo + 0.011) * v_ax
    y_mal = v_ax / (np.linalg.norm(v_ax) + 1e-8)
    length_mm = float((s_hi - s_lo) * 1000.0)
    yaw_m = float(np.arctan2(-y_mal[0], y_mal[1]))
    rot_m = Rotation.from_euler("z", yaw_m)
    mal_z = float(z_table + 0.014)
    mal_pos = np.array([ball_xy[0], ball_xy[1], mal_z], dtype=float)
    mallet = {"pos": mal_pos, "yaw": yaw_m, "rot": rot_m, "size": [round(length_mm, 1), 26.0]}

    print(f"SAM3_XYLOPHONE xyl_src={xyl_src} mal_src={mal_src} z_table={z_table:.4f} (rough={z_table_rough:.4f}) mal_len={length_mm:.1f}mm", flush=True)
    debug = {
        "z_table": z_table,
        "xyl_src": xyl_src,
        "mal_src": mal_src,
        "num_cands": len(cands),
        "xylophone": {"pos": xyl_pos.tolist(), "yaw_deg": float(np.rad2deg(yaw_x)), "size": xylophone["size"]},
        "mallet": {"pos": mal_pos.tolist(), "yaw_deg": float(np.rad2deg(yaw_m)), "size": mallet["size"]},
    }
    return xylophone, mallet, debug
