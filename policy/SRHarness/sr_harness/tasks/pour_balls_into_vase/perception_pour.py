import sys
import cv2
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import (
    perceive_workspace_canvas,
    capture_wrist_rgbd_online,
    ensure_online_calibration,
    backproject_world_points as _oc_backproject,
)
from sr_harness.sam3_seg import segment_sam3


if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in sys.path:
    sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")

from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry

_VASE_PROMPTS = ["vase", "ceramic vase", "pot", "pitcher", "bottle", "jar", "vessel"]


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


def _detect_vase_from_cached_multiview(env, cup_xy: np.ndarray, z_table: float):
    """Run SAM3 directly on already-captured un-stitched 640x480 calibrated views (r_ob1/r_far/t4 & l_ob1/l_far/t4).
    Completely eliminates top-down canvas clipping on 16-20cm tall vases with ZERO extra robot motion!"""
    calib = ensure_online_calibration(env)
    K = calib["K"]
    scan_names = ("r_ob1", "r_ob2", "r_out", "r_far", "t4", "r_in")
    dets = []
    for side in ("left", "right"):
        for v in calib[side]["views"]:
            if v["name"] not in scan_names:
                continue
            rgb_v = v["rgb"]
            d_v = v["depth"].astype(np.float64)
            pts_v, val_v = _oc_backproject(d_v, K, v["T_w_c"])
            t_ee = v["T_we"][:3, 3]
            oth_ee = v["other_ee"]
            dist_self = np.linalg.norm(pts_v - t_ee[None, None, :], axis=-1)
            dist_other = np.linalg.norm(pts_v - oth_ee[None, None, :], axis=-1)
            R_v = rgb_v[..., 0].astype(np.int16)
            G_v = rgb_v[..., 1].astype(np.int16)
            B_v = rgb_v[..., 2].astype(np.int16)
            yel_v = (R_v > 115) & (G_v > 95) & (B_v < 110) & (((R_v + G_v) // 2 - B_v) > 35)
            same_side_x = (pts_v[..., 0] < 0.08) if side == "left" else (pts_v[..., 0] > -0.08)
            ws_v = (
                val_v & (d_v > 0.14) & (d_v < 0.52) & (dist_self > 0.14) & (dist_other > 0.17) & (~yel_v)
                & same_side_x
                & (pts_v[..., 0] > -0.40) & (pts_v[..., 0] < 0.40)
                & (pts_v[..., 1] > -0.165) & (pts_v[..., 1] < 0.12)
                & (pts_v[..., 2] > z_table + 0.025) & (pts_v[..., 2] < z_table + 0.25)
            )
            try:
                sam = segment_sam3(rgb_v, _VASE_PROMPTS, score_thresh=0.25)
            except Exception:
                continue
            best_v = None
            for pname in _VASE_PROMPTS:
                for d in sam.get(pname, []):
                    if d["area"] < 400:
                        continue
                    m_er = cv2.erode(d["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    mv = m_er & ws_v
                    n_pts = int(mv.sum())
                    if n_pts < 250:
                        continue
                    p = pts_v[mv]
                    z_hi = float(np.percentile(p[:, 2], 98))
                    if z_hi < z_table + 0.095:
                        continue
                    # Per-view table Z alignment
                    tbl_m = val_v & (d_v > 0.18) & (pts_v[..., 2] > z_table - 0.04) & (pts_v[..., 2] < z_table + 0.04)
                    if int(tbl_m.sum()) > 1000:
                        dz = z_table - float(np.percentile(pts_v[tbl_m, 2], 15))
                        if abs(dz) < 0.025:
                            p = p.copy()
                            p[:, 2] += dz
                            z_hi += dz
                    rim = p[p[:, 2] > z_hi - 0.018]
                    xy, rad = _fit_circle_center_xy(rim[:, :2] if len(rim) >= 40 else p[:, :2])
                    if np.linalg.norm(xy - cup_xy) < 0.07:
                        continue
                    sc = float(d["score"])
                    if best_v is None or sc > best_v["score"]:
                        best_v = {
                            "score": sc, "pname": pname, "view": f"{side}/{v['name']}",
                            "xy": xy, "z_max": z_hi, "rad": rad, "pts": p, "n": n_pts,
                        }
            if best_v is not None:
                dets.append(best_v)

    if not dets:
        # Pure 3D tall-object fallback on UNCLIPPED high oblique views (r_ob1 + r_far):
        # The vase is the ONLY non-yellow object taller than 9.5cm above table (cup is 7.2cm & yellow)!
        tall_pts_list = []
        for side in ("left", "right"):
            for v in calib[side]["views"]:
                if v["name"] not in ("r_ob1", "r_ob2", "r_out", "r_far", "t4"):
                    continue
                rgb_v = v["rgb"]
                d_v = v["depth"].astype(np.float64)
                pts_v, val_v = _oc_backproject(d_v, K, v["T_w_c"])
                t_ee = v["T_we"][:3, 3]
                oth_ee = v["other_ee"]
                dist_self = np.linalg.norm(pts_v - t_ee[None, None, :], axis=-1)
                dist_other = np.linalg.norm(pts_v - oth_ee[None, None, :], axis=-1)
                R_v, G_v, B_v = rgb_v[..., 0].astype(np.int16), rgb_v[..., 1].astype(np.int16), rgb_v[..., 2].astype(np.int16)
                yel_v = (R_v > 115) & (G_v > 95) & (B_v < 110) & (((R_v + G_v) // 2 - B_v) > 35)
                tbl_m = val_v & (d_v > 0.18) & (pts_v[..., 2] > z_table - 0.04) & (pts_v[..., 2] < z_table + 0.04)
                dz = 0.0
                if int(tbl_m.sum()) > 1000:
                    dz_c = z_table - float(np.percentile(pts_v[tbl_m, 2], 15))
                    if abs(dz_c) < 0.025:
                        dz = dz_c
                z_adj = pts_v[..., 2] + dz
                # Strictly inside table interior, outside cup, tall (>9.5cm), away from both arms!
                d_cup = np.hypot(pts_v[..., 0] - cup_xy[0], pts_v[..., 1] - cup_xy[1])
                same_side_x = (pts_v[..., 0] < 0.08) if side == "left" else (pts_v[..., 0] > -0.08)
                m_tall = (
                    val_v & (d_v > 0.18) & (d_v < 0.52) & (dist_self > 0.16) & (dist_other > 0.19)
                    & (~yel_v) & (d_cup > 0.075) & same_side_x
                    & (pts_v[..., 0] > -0.40) & (pts_v[..., 0] < 0.40)
                    & (pts_v[..., 1] > -0.165) & (pts_v[..., 1] < 0.12)
                    & (z_adj > z_table + 0.095) & (z_adj < z_table + 0.24)
                )
                m_cc, a_cc = _largest_cc(m_tall)
                if m_cc is not None and a_cc >= 250:
                    p = pts_v[m_cc].copy()
                    p[:, 2] += dz
                    tall_pts_list.append((a_cc, p, f"{side}/{v['name']}"))
        if tall_pts_list:
            tall_pts_list.sort(key=lambda x: -x[0])
            a_t, p_t, vname = tall_pts_list[0]
            z_max = float(np.percentile(p_t[:, 2], 98.5))
            rim_t = p_t[p_t[:, 2] > z_max - 0.018]
            v_xy, v_rad = _fit_circle_center_xy(rim_t[:, :2] if len(rim_t) >= 40 else p_t[:, :2])
            print(f"MV_TALL_VASE view={vname} n={a_t} xy={[round(float(v_xy[0]),4), round(float(v_xy[1]),4)]} z_max={z_max:.4f}", flush=True)
            return {
                "pos": np.array([v_xy[0], v_xy[1], z_max], dtype=float),
                "z_max": z_max,
                "rad": float(np.clip(v_rad, 0.020, 0.024)),
                "src": f"MV_TALL({vname})",
                "from_mv_sam3": False,
            }
        return None
    # Group detections within 9cm of each other and pick the highest total-score consensus cluster!
    best_grp = []
    best_gsc = -1.0
    for d0 in dets:
        grp = [d for d in dets if np.linalg.norm(d["xy"] - d0["xy"]) < 0.09]
        gsc = sum(d["score"] for d in grp)
        if gsc > best_gsc:
            best_gsc = gsc
            best_grp = grp

    # Fuse 3D points across all agreeing views (weighted toward nadir t4 if present!)
    all_pts = np.concatenate([d["pts"] for d in best_grp], axis=0)
    z_max = float(np.percentile(all_pts[:, 2], 98.5))
    rim_all = all_pts[all_pts[:, 2] > z_max - 0.016]
    if len(rim_all) < 80:
        rim_all = all_pts[all_pts[:, 2] > z_max - 0.028]
    v_xy, v_rad = _fit_circle_center_xy(rim_all[:, :2] if len(rim_all) >= 40 else all_pts[:, :2])
    top_d = max(best_grp, key=lambda d: d["score"])
    views_str = ",".join(f"{d['view']}:{d['pname']}:{d['score']:.2f}" for d in best_grp)
    print(f"SAM3_MV_VASE n_views={len(best_grp)} ({views_str}) xy={[round(float(v_xy[0]),4), round(float(v_xy[1]),4)]} z_max={z_max:.4f} rad_mm={v_rad*1000:.1f}", flush=True)
    return {
        "pos": np.array([v_xy[0], v_xy[1], z_max], dtype=float),
        "z_max": z_max,
        "rad": float(np.clip(v_rad, 0.020, 0.024)),
        "src": f"MV_SAM3({top_d['pname']}:{top_d['score']:.2f},nv={len(best_grp)})",
        "from_mv_sam3": True,
    }


def perceive_pour_scene(env, preview_dir=None):
    rgb, pts_w, valid = perceive_workspace_canvas(env, include_oblique=False)

    ws_mask = valid & (pts_w[..., 0] > -0.48) & (pts_w[..., 0] < 0.48) & (pts_w[..., 1] > -0.28) & (pts_w[..., 1] < 0.16) & (pts_w[..., 2] > 0.70) & (pts_w[..., 2] < 0.80)
    z_table = float(np.percentile(pts_w[ws_mask][:, 2], 15)) if np.any(ws_mask) else 0.765

    sam = {}
    try:
        sam = segment_sam3(rgb, ["yellow cup", "cup"] + _VASE_PROMPTS, score_thresh=0.20)
    except Exception as e:
        print(f"WARN SAM3 pour canvas failed: {e}", flush=True)

    R_ch = rgb[..., 0].astype(np.int16)
    G_ch = rgb[..., 1].astype(np.int16)
    B_ch = rgb[..., 2].astype(np.int16)
    yellow_mask = (R_ch > 120) & (G_ch > 100) & (B_ch < 105) & (((R_ch + G_ch) // 2 - B_ch) > 40)
    in_xy = valid & (pts_w[..., 0] > -0.48) & (pts_w[..., 0] < 0.48) & (pts_w[..., 1] > -0.24) & (pts_w[..., 1] < 0.16)

    # 1. Yellow cup from nadir canvas + SAM3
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
        if m_cc is None or a_cc < 50:
            return None, None, {"z_table": z_table, "num_cands": 0, "err": "NO_YELLOW_CUP"}
        pts_c = pts_w[m_cc]
        c_cup = {"area": a_cc, "pts": pts_c, "z_max": float(np.percentile(pts_c[:, 2], 98))}
        cup_excl = cv2.dilate(m_cc.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    u_pts = c_cup["pts"]
    u_top = u_pts[u_pts[:, 2] > c_cup["z_max"] - 0.045]
    u_xy, u_rad = _fit_circle_center_xy(u_top[:, :2] if len(u_top) >= 20 else u_pts[:, :2])
    cup = {
        "pos": np.array([u_xy[0], u_xy[1], z_table + 0.042], dtype=float),
        "z_max": c_cup["z_max"],
        "rad": u_rad,
    }

    # 2. Vase: FIRST detect directly from cached un-stitched 640x480 oblique+nadir views via SAM3!
    mv_vase = _detect_vase_from_cached_multiview(env, u_xy, z_table)
    if mv_vase is not None:
        vase = mv_vase
        vase_src = mv_vase["src"]
        v_rad = mv_vase["rad"]
    else:
        c_vase = None
        vase_src = "fallback"
        sam_vase_cands = []
        for pname in _VASE_PROMPTS:
            for d in sam.get(pname, []):
                m = d["mask"] & in_xy & (pts_w[..., 1] > -0.165) & (pts_w[..., 1] < 0.12) & (~cup_excl) & (~yellow_mask) & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.25)
                m_cc, a_cc = _largest_cc(m)
                if m_cc is None or a_cc < 35:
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
            vase_mask = in_xy & (pts_w[..., 1] > -0.165) & (pts_w[..., 1] < 0.12) & (~cup_excl) & (~yellow_mask) & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.24)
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
            tall = [c for c in cands if c["z_max"] > z_table + 0.095 and c["area"] >= 150]
            c_vase = max(tall if tall else cands, key=lambda c: c["area"])

        v_pts = c_vase["pts"]
        v_top = v_pts[v_pts[:, 2] > c_vase["z_max"] - 0.018]
        v_xy, v_rad = _fit_circle_center_xy(v_top[:, :2] if len(v_top) >= 20 else v_pts[:, :2])
        vase = {
            "pos": np.array([v_xy[0], v_xy[1], c_vase["z_max"]], dtype=float),
            "z_max": c_vase["z_max"],
            "rad": float(np.clip(v_rad, 0.020, 0.024)),
            "from_mv_sam3": False,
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
    """Use close-up wrist RGB-D + SAM3 to refine yellow cup XY to sub-mm accuracy."""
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
    """Use high overhead wrist RGB-D + SAM3 to refine vase rim XY and z_max without background contamination."""
    cam_key = f"{side}_wrist"
    est_xy = np.asarray(est_vase["pos"][:2], dtype=float)
    est_zmax = float(est_vase["z_max"])
    from_mv = bool(est_vase.get("from_mv_sam3", False))
    try:
        rgb, depth, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, cam_key)

        R_ch = rgb[..., 0].astype(np.int16)
        G_ch = rgb[..., 1].astype(np.int16)
        B_ch = rgb[..., 2].astype(np.int16)
        yellow = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
        dx = pts_w[..., 0] - est_xy[0]
        dy = pts_w[..., 1] - est_xy[1]
        near_r = 0.11 if from_mv else 0.13
        near = (dx * dx + dy * dy) < (near_r * near_r)

        sam_pts = None
        sam_src = "fallback"
        sam_score = 0.0
        try:
            sam = segment_sam3(rgb, _VASE_PROMPTS, score_thresh=0.25)
            cands = []
            for pname in _VASE_PROMPTS:
                for d in sam.get(pname, []):
                    if d["area"] < 500:
                        continue
                    m_er = cv2.erode(d["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    m_v = m_er & valid & near & (depth > 0.12) & (~yellow) & (pts_w[..., 2] > z_table + 0.03) & (pts_w[..., 2] < z_table + 0.26)
                    if int(m_v.sum()) < 250:
                        continue
                    p_v = pts_w[m_v]
                    if float(np.percentile(p_v[:, 2], 98)) < z_table + 0.095:
                        continue
                    med_xy = np.median(p_v[:, :2], axis=0)
                    dist_est = float(np.linalg.norm(med_xy - est_xy))
                    if dist_est < near_r:
                        rank = float(d["score"]) - 1.5 * dist_est
                        cands.append((rank, float(d["score"]), p_v, pname, dist_est))
            if cands:
                cands.sort(key=lambda x: -x[0])
                _, sam_score, sam_pts, pname, dist_est = cands[0]
                sam_src = f"SAM3({pname}:{sam_score:.2f})"
        except Exception as e:
            print(f"WARN SAM3 wrist vase: {e}", flush=True)

        if sam_pts is not None and len(sam_pts) >= 250:
            pts = sam_pts
            z_max = max(float(np.percentile(pts[:, 2], 98.5)), z_table + 0.130)
            rim = pts[pts[:, 2] > z_max - 0.015]
            if len(rim) < 80:
                rim = pts[pts[:, 2] > z_max - 0.025]
            ref_xy, rad = _fit_circle_center_xy(rim[:, :2] if len(rim) >= 50 else pts[:, :2])
            max_shift = 0.095 if sam_score >= 0.45 else (0.060 if from_mv else 0.085)
        else:
            mask = valid & (depth > 0.14) & (~yellow) & near & (pts_w[..., 1] > -0.165) & (pts_w[..., 2] > z_table + 0.065) & (pts_w[..., 2] < z_table + 0.25)
            pts = pts_w[mask]
            if len(pts) < 200:
                print(f"WRIST_REFINE_VASE_SKIP side={side} src={sam_src} pts={len(pts)}", flush=True)
                return est_vase
            z_max = max(float(np.percentile(pts[:, 2], 99)), est_zmax, z_table + 0.145)
            rim = pts[pts[:, 2] > z_max - 0.015]
            if len(rim) < 80:
                rim = pts[pts[:, 2] > z_max - 0.025]
            ref_xy, rad = _fit_circle_center_xy(rim[:, :2] if len(rim) >= 50 else pts[:, :2])
            max_shift = 0.030 if from_mv else 0.065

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
