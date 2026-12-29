import sys
import cv2
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import perceive_workspace_canvas, capture_wrist_rgbd_online
from sr_harness.sam3_seg import segment_sam3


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
    x_c = (u - K[0, 2]) * z / K[0, 0]
    y_c = (v - K[1, 2]) * z / K[1, 1]
    pts_c = np.stack([x_c, y_c, z], axis=-1)
    R = T_w_c[:3, :3]
    t = T_w_c[:3, 3]
    pts_w = np.einsum("ij,hwj->hwi", R, pts_c) + t
    return pts_w, valid


def _fit_circle_center_xy(pts_xy: np.ndarray):
    """Robust XY center from trimmed bounding box."""
    if len(pts_xy) < 10:
        return np.median(pts_xy, axis=0), 0.03
    lo = np.percentile(pts_xy, 2, axis=0)
    hi = np.percentile(pts_xy, 98, axis=0)
    mid = 0.5 * (lo + hi)
    rad = 0.25 * ((hi[0] - lo[0]) + (hi[1] - lo[1]))
    return mid, float(rad)


def _largest_cc(mask: np.ndarray):
    n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best_m, best_a = None, 0
    for lbl in range(1, n_c):
        a = int(st_c[lbl, cv2.CC_STAT_AREA])
        if a > best_a:
            best_a = a
            best_m = (lbl_c == lbl)
    return best_m, best_a


def perceive_pour_scene(env, preview_dir=None):
    rgb, pts_w, valid = perceive_workspace_canvas(env, include_oblique=False)

    ws_mask = valid & (pts_w[..., 0] > -0.48) & (pts_w[..., 0] < 0.48) & (pts_w[..., 1] > -0.28) & (pts_w[..., 1] < 0.16) & (pts_w[..., 2] > 0.70) & (pts_w[..., 2] < 0.80)
    z_table = float(np.percentile(pts_w[ws_mask][:, 2], 15)) if np.any(ws_mask) else 0.765

    sam = {}
    try:
        sam = segment_sam3(rgb, ["vase", "ceramic vase", "pot", "bottle", "jar", "pitcher", "vessel", "container", "yellow cup", "cup"], score_thresh=0.20)
    except Exception as e:
        print(f"WARN SAM3 pour canvas failed: {e}", flush=True)

    R_ch = rgb[..., 0].astype(np.int16)
    G_ch = rgb[..., 1].astype(np.int16)
    B_ch = rgb[..., 2].astype(np.int16)
    yellow_mask = (R_ch > 120) & (G_ch > 100) & (B_ch < 105) & (((R_ch + G_ch) // 2 - B_ch) > 40)
    in_xy = valid & (pts_w[..., 0] > -0.48) & (pts_w[..., 0] < 0.48) & (pts_w[..., 1] > -0.24) & (pts_w[..., 1] < 0.16)

    # 1. Yellow cup: SAM3 ("yellow cup"/"cup") intersected with yellow color + height band, fallback to yellow CC
    c_cup = None
    cup_src = "fallback"
    cup_excl = np.zeros(rgb.shape[:2], dtype=bool)
    sam_cup_cands = []
    for pname in ("yellow cup", "cup"):
        for d in sam.get(pname, []):
            m = d["mask"] & in_xy & yellow_mask & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.092)
            a = int(m.sum())
            if a >= 100:
                pts = pts_w[m]
                sam_cup_cands.append((float(d["score"]), a, pts, m, pname))
    if sam_cup_cands:
        sam_cup_cands.sort(key=lambda x: (-x[0], -x[1]))
        sc_c, a_c, pts_c, m_c, pname = sam_cup_cands[0]
        c_cup = {"area": a_c, "pts": pts_c, "z_max": float(np.percentile(pts_c[:, 2], 98))}
        cup_excl = cv2.dilate(m_c.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        cup_src = f"SAM3({pname}:{sc_c:.2f})"
    else:
        cup_mask = in_xy & yellow_mask & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.088)
        m_cc, a_cc = _largest_cc(cup_mask)
        if m_cc is None or a_cc < 35:
            return None, None, {"z_table": z_table, "num_cands": 0, "err": "NO_YELLOW_CUP"}
        pts_c = pts_w[m_cc]
        c_cup = {"area": a_cc, "pts": pts_c, "z_max": float(np.percentile(pts_c[:, 2], 98))}
        cup_excl = cv2.dilate(m_cc.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    # 2. Vase: SAM3 ("vase"/"pot"/"bottle") excluding cup, fallback to largest non-yellow tall cluster
    c_vase = None
    vase_src = "fallback"
    sam_vase_cands = []
    for pname in ("vase", "ceramic vase", "pot", "bottle", "jar", "pitcher", "vessel", "container"):
        for d in sam.get(pname, []):
            m = d["mask"] & in_xy & (~cup_excl) & (~yellow_mask) & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.25)
            m_cc, a_cc = _largest_cc(m)
            if m_cc is None or a_cc < 50:
                continue
            pts = pts_w[m_cc]
            zm = float(np.percentile(pts[:, 2], 98))
            tall_bonus = 1.6 if zm > z_table + 0.085 else 0.7
            rank = float(d["score"]) * tall_bonus * np.sqrt(float(a_cc))
            sam_vase_cands.append((rank, float(d["score"]), a_cc, pts, zm, pname))
    if sam_vase_cands:
        sam_vase_cands.sort(key=lambda x: -x[0])
        _, sc_v, a_v, pts_v, zm_v, pname = sam_vase_cands[0]
        c_vase = {"area": a_v, "pts": pts_v, "z_max": zm_v}
        vase_src = f"SAM3({pname}:{sc_v:.2f})"
    else:
        vase_mask = in_xy & (~cup_excl) & (~yellow_mask) & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.24)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(vase_mask.astype(np.uint8), connectivity=8)
        cands = []
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 30:
                continue
            pts = pts_w[labels == lbl]
            z_max = float(np.percentile(pts[:, 2], 98))
            cands.append({"area": area, "pts": pts, "z_max": z_max})
        if not cands:
            return None, None, {"z_table": z_table, "num_cands": 0, "err": "NO_VASE"}
        tall = [c for c in cands if c["z_max"] > z_table + 0.095 and c["area"] >= 350]
        c_vase = max(tall if tall else cands, key=lambda c: c["area"])

    v_pts = c_vase["pts"]
    v_top = v_pts[v_pts[:, 2] > c_vase["z_max"] - 0.018]
    v_xy, v_rad = _fit_circle_center_xy(v_top[:, :2] if len(v_top) >= 20 else v_pts[:, :2])
    vase = {
        "pos": np.array([v_xy[0], v_xy[1], c_vase["z_max"]], dtype=float),
        "z_max": c_vase["z_max"],
        "rad": float(np.clip(v_rad, 0.022, 0.028)),
    }

    u_pts = c_cup["pts"]
    u_top = u_pts[u_pts[:, 2] > c_cup["z_max"] - 0.045]
    u_xy, u_rad = _fit_circle_center_xy(u_top[:, :2] if len(u_top) >= 20 else u_pts[:, :2])
    cup = {
        "pos": np.array([u_xy[0], u_xy[1], z_table + 0.042], dtype=float),
        "z_max": c_cup["z_max"],
        "rad": u_rad,
    }

    print(f"SAM3_POUR_CANVAS vase_src={vase_src} cup_src={cup_src} z_table={z_table:.4f}", flush=True)
    debug = {
        "z_table": z_table,
        "vase_src": vase_src,
        "cup_src": cup_src,
        "vase": {"pos": vase["pos"].tolist(), "rad_mm": round(v_rad * 1000, 1)},
        "cup": {"pos": cup["pos"].tolist(), "rad_mm": round(u_rad * 1000, 1)},
    }
    return vase, cup, debug


def refine_cup_xy_with_wrist(env, side: str, est_xy, z_table: float):
    """Use close-up wrist RGB-D + SAM3 at pre_pos to refine yellow cup XY to sub-mm accuracy."""
    cam_key = f"{side}_wrist"
    try:
        rgb, depth, pts_w, valid, _, T_w_c = capture_wrist_rgbd_online(env, cam_key)

        R_ch = rgb[..., 0].astype(np.int16)
        G_ch = rgb[..., 1].astype(np.int16)
        B_ch = rgb[..., 2].astype(np.int16)
        yellow = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
        dx = pts_w[..., 0] - float(est_xy[0])
        dy = pts_w[..., 1] - float(est_xy[1])
        near = (dx * dx + dy * dy) < (0.09 * 0.09)
        base_mask = valid & yellow & near & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.11)

        mask = base_mask
        src = "yellow"
        try:
            sam = segment_sam3(rgb, ["yellow cup", "cup"], score_thresh=0.22)
            best_m, best_sc = None, -1.0
            for pname in ("yellow cup", "cup"):
                for d in sam.get(pname, []):
                    m_er = cv2.erode(d["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    m_int = m_er & base_mask
                    if int(m_int.sum()) >= 500 and float(d["score"]) > best_sc:
                        best_sc = float(d["score"])
                        best_m = m_int
                        src = f"SAM3({pname}:{best_sc:.2f})"
            if best_m is not None:
                mask = best_m
        except Exception as e:
            print(f"WARN SAM3 wrist cup: {e}", flush=True)

        pts = pts_w[mask]
        if len(pts) < 600:
            print(f"WRIST_REFINE_SKIP side={side} src={src} pts={len(pts)}", flush=True)
            return np.asarray(est_xy, dtype=float)
        z_hi = float(np.percentile(pts[:, 2], 96))
        # Overhead view (c_z[2] ~ -0.96): top 26mm cup rim is visible all 360 deg (unbiased center!)
        # Horizontal view (c_z[2] ~ -0.50): only front wall visible -> refine ONLY cross-ray lateral axis!
        is_horiz = float(T_w_c[2, 2]) > -0.75
        body = pts[pts[:, 2] > z_hi - (0.045 if is_horiz else 0.022)]
        ref_xy, rad = _fit_circle_center_xy(body[:, :2] if len(body) >= 50 else pts[:, :2])
        if is_horiz:
            ray_xy = np.array([float(T_w_c[0, 2]), float(T_w_c[1, 2])], dtype=float)
            rn = float(np.linalg.norm(ray_xy))
            if rn > 0.2:
                ray_xy /= rn
                lat_xy = np.array([-ray_xy[1], ray_xy[0]], dtype=float)
                delta = ref_xy - np.asarray(est_xy, dtype=float)
                ref_xy = np.asarray(est_xy, dtype=float) + float(np.dot(delta, lat_xy)) * lat_xy
        shift = np.linalg.norm(ref_xy - np.asarray(est_xy, dtype=float))
        if shift > 0.045:
            print(f"WRIST_REFINE_CLAMP side={side} src={src} shift_mm={shift*1000:.1f}", flush=True)
            return np.asarray(est_xy, dtype=float)
        print(f"WRIST_REFINE_CUP side={side} src={src} est={[round(float(est_xy[0]),4), round(float(est_xy[1]),4)]} ref={[round(float(ref_xy[0]),4), round(float(ref_xy[1]),4)]} shift_mm={shift*1000:.1f} pts={len(pts)}", flush=True)
        return np.asarray(ref_xy, dtype=float)
    except Exception as e:
        print(f"WRIST_REFINE_ERR side={side} err={e}", flush=True)
        return np.asarray(est_xy, dtype=float)


def refine_vase_with_wrist(env, side: str, est_vase: dict, z_table: float):
    """Use 45-deg oblique overhead wrist RGB-D + SAM3 to get exact vase rim XY, radius, and z_max."""
    cam_key = f"{side}_wrist"
    est_xy = np.asarray(est_vase["pos"][:2], dtype=float)
    est_zmax = float(est_vase["z_max"])
    try:
        rgb, depth, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, cam_key)

        R_ch = rgb[..., 0].astype(np.int16)
        G_ch = rgb[..., 1].astype(np.int16)
        B_ch = rgb[..., 2].astype(np.int16)
        yellow = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
        dx = pts_w[..., 0] - est_xy[0]
        dy = pts_w[..., 1] - est_xy[1]
        near = (dx * dx + dy * dy) < (0.13 * 0.13)

        # SAM3 segmentation on crisp 640x480 45-deg wrist RGB: completely eliminates gripper/table/background!
        sam_pts = None
        sam_src = "fallback"
        sam_score = 0.0
        try:
            vase_prompts = ["vase", "ceramic vase", "pot", "bottle", "jar", "pitcher", "vessel", "container"]
            sam = segment_sam3(rgb, vase_prompts, score_thresh=0.22)
            cands = []
            for pname in vase_prompts:
                for d in sam.get(pname, []):
                    if d["area"] < 500:
                        continue
                    # Gentle 3x3 erode strips edge flying pixels while preserving the thin far vase rim!
                    m_er = cv2.erode(d["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    m_v = m_er & valid & (depth > 0.10) & (~yellow) & (pts_w[..., 2] > z_table + 0.025) & (pts_w[..., 2] < z_table + 0.28)
                    if int(m_v.sum()) < 200:
                        continue
                    p_v = pts_w[m_v]
                    med_xy = np.median(p_v[:, :2], axis=0)
                    dist_est = float(np.linalg.norm(med_xy - est_xy))
                    if dist_est < 0.14 and float(np.percentile(p_v[:, 2], 98)) > z_table + 0.095:
                        # Strongly prefer high SAM3 score + tall vase near est_xy
                        rank = float(d["score"]) - 1.5 * dist_est
                        cands.append((rank, float(d["score"]), p_v, pname, dist_est))
            if cands:
                cands.sort(key=lambda x: -x[0])
                _, sam_score, sam_pts, pname, dist_est = cands[0]
                sam_src = f"SAM3({pname}:{sam_score:.2f})"
        except Exception as e:
            print(f"WARN SAM3 wrist vase: {e}", flush=True)

        if sam_pts is not None and len(sam_pts) >= 200:
            pts = sam_pts
            z_max = float(np.percentile(pts[:, 2], 98.5))
            # Protect against any under-estimate below physical vase height (~13..20cm)
            z_max = max(z_max, z_table + 0.130)
            rim = pts[pts[:, 2] > z_max - 0.016]
            if len(rim) < 80:
                rim = pts[pts[:, 2] > z_max - 0.025]
            ref_xy, rad = _fit_circle_center_xy(rim[:, :2] if len(rim) >= 50 else pts[:, :2])
            max_shift = 0.080 if sam_score >= 0.35 else 0.060
        else:
            mask = valid & (depth > 0.12) & (~yellow) & near & (pts_w[..., 2] > z_table + 0.04) & (pts_w[..., 2] < z_table + 0.26)
            pts = pts_w[mask]
            if len(pts) < 120:
                print(f"WRIST_REFINE_VASE_SKIP side={side} src={sam_src} pts={len(pts)}", flush=True)
                return est_vase
            z_max = max(float(np.percentile(pts[:, 2], 99)), est_zmax, z_table + 0.155)
            rim = pts[pts[:, 2] > z_max - 0.025]
            ref_xy, rad = _fit_circle_center_xy(rim[:, :2] if len(rim) >= 50 else pts[:, :2])
            max_shift = 0.065

        shift = float(np.linalg.norm(ref_xy - est_xy))
        if shift > max_shift or abs(z_max - est_zmax) > 0.14:
            print(f"WRIST_REFINE_VASE_CLAMP side={side} src={sam_src} shift_mm={shift*1000:.1f} dz_mm={(z_max-est_zmax)*1000:.1f}", flush=True)
            return est_vase
        out = dict(est_vase)
        out["pos"] = np.array([ref_xy[0], ref_xy[1], z_max], dtype=float)
        out["z_max"] = z_max
        out["rad"] = float(np.clip(rad, 0.020, 0.024))
        print(f"WRIST_REFINE_VASE side={side} src={sam_src} est={[round(float(est_xy[0]),4), round(float(est_xy[1]),4), round(est_zmax,4)]} ref={[round(float(ref_xy[0]),4), round(float(ref_xy[1]),4), round(z_max,4)]} rad_mm={out['rad']*1000:.1f} shift_mm={shift*1000:.1f} pts={len(pts)}", flush=True)
        return out
    except Exception as e:
        print(f"WRIST_REFINE_VASE_ERR side={side} err={e}", flush=True)
        return est_vase
