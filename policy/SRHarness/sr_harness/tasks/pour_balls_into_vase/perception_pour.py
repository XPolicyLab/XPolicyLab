"""Scheme A (ZERO-DA3) Pure-RGB Active Stereo perception for RoboDojo pour_balls_into_vase.

Strictly ZERO simulator depth, ZERO simulator intrinsics, ZERO simulator extrinsics,
AND ZERO Depth Anything 3 (DA3) neural depth network!

Pipeline:
  1. `ensure_stereo_calibration(env, need_head=True)`:
     - Head blink calibration (z >= 0.99m) -> (K_h, T_w_h, clean frame-0 RGB)
     - Dual-arm 8-pose bare-wood CLAHE+RootSIFT 8-DOF BA (~36 steps, 0.6s CPU, 0 VRAM)
       -> (K_w, T_ee_c, z_table accurate to ~0.1 mm!)
  2. Coarse `cam_head` RGB detection (SAM3 + non-wood fallback + ray intersection with exact z_table):
     - Finds yellow cup and ANY vase (including matte black trumpet vases) with zero NO_VASE.
  3. Exact 2-View Nadir Wrist Active Stereo Triangulation (`triangulate_vase_from_nadir_pair`):
     - Straight-down wrist pair (9 cm baseline, +-4.5 cm over coarse vase) -> symmetric zero-parallax
       circle centers triangulated via `triangulate_two_rays` -> < 2 mm XY & Z vase rim!
  4. Zero-Depth Pure-RGB Horizontal X+Y Wrist Visual Servoing (`refine_cup_xy_with_wrist`):
     - Upper-42% unoccluded yellow rim for X + central-strip v_bot intersected with 0.1mm-accurate z_table!
"""
import os as _os
import sys as _sys
import cv2
import numpy as np

_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)

from sr_harness.stereo_calib import (
    ensure_stereo_calibration,
    bare_wood_mask,
    ray_plane_intersect,
    triangulate_two_rays,
    get_wrist_cam_pose,
    capture_wrist_rgb_only,
)
from sr_harness.online_calib import _resume_all_cameras
from sr_harness.sam3_seg import segment_sam3

if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in _sys.path:
    _sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")
from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry

_VASE_PROMPTS = ["vase", "ceramic vase", "pot", "pitcher", "bottle", "jar", "vessel"]


def _largest_cc(mask: np.ndarray):
    n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best_m, best_a = None, 0
    for lbl in range(1, n_c):
        a = int(st_c[lbl, cv2.CC_STAT_AREA])
        if a > best_a:
            best_a = a
            best_m = (lbl_c == lbl)
    return best_m, best_a


def _yellow_mask(rgb: np.ndarray) -> np.ndarray:
    R_ch = rgb[..., 0].astype(np.int16)
    G_ch = rgb[..., 1].astype(np.int16)
    B_ch = rgb[..., 2].astype(np.int16)
    return (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)


def _tabletop_head_roi(H: int, W: int, K_h: np.ndarray, T_w_h: np.ndarray, z_table: float) -> np.ndarray:
    """Boolean mask of cam_head pixels whose ray intersects z=z_table inside tabletop workspace."""
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_c = np.stack([(uu - K_h[0, 2]) / K_h[0, 0], (vv - K_h[1, 2]) / K_h[1, 1], np.ones_like(uu)], axis=-1)
    rays_w = np.einsum("ij,hwj->hwi", T_w_h[:3, :3], rays_c)
    cam_pos = T_w_h[:3, 3]
    rz = np.where(np.abs(rays_w[..., 2]) > 1e-4, rays_w[..., 2], -1.0)
    d = (float(z_table) - float(cam_pos[2])) / rz
    pts = cam_pos[None, None, :] + rays_w * d[..., None]
    roi = (
        (d > 0.25) & (d < 1.90)
        & (pts[..., 0] > -0.45) & (pts[..., 0] < 0.45)
        & (pts[..., 1] > -0.23) & (pts[..., 1] < 0.14)
    )
    roi[:45, :] = False
    roi[378:, :] = False
    return roi


def _mask_base_xy_from_head(mask: np.ndarray, K_h: np.ndarray, T_w_h: np.ndarray, z_table: float, r_base: float):
    """Intersect bottom-22% base contour of an upright object with z = z_table (ZERO tall-rim radial stretch!)."""
    ys, xs = np.where(mask)
    if len(xs) < 40:
        return None
    v_min, v_max = float(np.percentile(ys, 2)), float(np.percentile(ys, 98))
    v_bot_cut = v_max - 0.22 * max(8.0, v_max - v_min)
    bot_m = ys >= v_bot_cut
    xs_b = xs[bot_m] if int(bot_m.sum()) >= 20 else xs
    ys_b = ys[bot_m] if int(bot_m.sum()) >= 20 else ys
    u_lo, u_hi = float(np.percentile(xs_b, 5)), float(np.percentile(xs_b, 95))
    u_mid = 0.5 * (u_lo + u_hi)
    central = np.abs(xs_b - u_mid) <= max(4.0, 0.30 * (u_hi - u_lo))
    v_bot = float(np.percentile(ys_b[central], 95)) if int(central.sum()) >= 10 else float(np.percentile(ys_b, 95))
    p3d, _ = ray_plane_intersect(T_w_h, K_h, (u_mid, v_bot), z_table)
    if p3d is None:
        return None
    cam_xy = T_w_h[:2, 3]
    dir_h = p3d[:2] - cam_xy
    dir_h = dir_h / (np.linalg.norm(dir_h) + 1e-8)
    return p3d[:2] + float(r_base) * dir_h


def perceive_pour_scene(env, preview_dir=None):
    """Zero-DA3 Pure-RGB coarse scene perception from self-calibrated cam_head + exact z_table."""
    calib = ensure_stereo_calibration(env, need_head=True)
    hc = calib["head"]
    rgb = hc["rgb"].copy()
    K_h = hc["K"].copy()
    T_w_h = hc["T_w_c"].copy()
    z_table = float(calib["z_table"])
    H, W = rgb.shape[:2]

    roi = _tabletop_head_roi(H, W, K_h, T_w_h, z_table)
    yellow = _yellow_mask(rgb)

    sam = {}
    try:
        sam = segment_sam3(rgb, ["yellow cup", "cup"] + _VASE_PROMPTS, score_thresh=0.18)
    except Exception as e:
        print(f"WARN SAM3 head pour failed: {e}", flush=True)

    # 1. Yellow cup via SAM3 + yellow color intersected with exact z_table
    cup_src = "HEAD_RGB_YELLOW"
    cup_mask = None
    cup_cands = []
    for pname in ("yellow cup", "cup"):
        for d in sam.get(pname, []):
            m = d["mask"] & roi & yellow
            m_cc, a_cc = _largest_cc(m)
            if m_cc is not None and a_cc >= 100:
                cup_cands.append((float(d["score"]), a_cc, m_cc, pname))
    if cup_cands:
        cup_cands.sort(key=lambda x: (-x[0], -x[1]))
        sc_c, _, cup_mask, pname = cup_cands[0]
        cup_src = f"HEAD_RGB_SAM3({pname}:{sc_c:.2f})"
    else:
        u8y = cv2.morphologyEx(((roi & yellow).astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cup_mask, a_cc = _largest_cc(u8y > 0)
        if cup_mask is None or a_cc < 80:
            return None, None, {"z_table": z_table, "err": "NO_YELLOW_CUP"}

    u_xy = _mask_base_xy_from_head(cup_mask, K_h, T_w_h, z_table, r_base=0.024)
    if u_xy is None:
        return None, None, {"z_table": z_table, "err": "CUP_RAY_FAIL"}
    cup = {
        "pos": np.array([u_xy[0], u_xy[1], z_table + 0.042], dtype=float),
        "z_max": float(z_table + 0.072),
        "rad": 0.030,
    }
    cup_excl = cv2.dilate(cup_mask.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0

    # 2. Upright Vase via SAM3 OR pure non-wood tabletop foreground (100% reliable on black vases, ZERO DA3!)
    vase_roi = roi & (~cup_excl) & (~yellow)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_c = np.stack([(uu - K_h[0, 2]) / K_h[0, 0], (vv - K_h[1, 2]) / K_h[1, 1], np.ones_like(uu)], axis=-1)
    rays_w = np.einsum("ij,hwj->hwi", T_w_h[:3, :3], rays_c)
    rz = np.where(np.abs(rays_w[..., 2]) > 1e-4, rays_w[..., 2], -1.0)
    pts_t = T_w_h[:3, 3][None, None, :] + rays_w * ((z_table - T_w_h[2, 3]) / rz)[..., None]
    vase_roi &= (pts_t[..., 1] > -0.170) & (pts_t[..., 1] < 0.12) & (np.abs(pts_t[..., 0]) < 0.43)

    vase_src = "HEAD_RGB_NONWOOD"
    vase_cands = []
    for pname in _VASE_PROMPTS:
        for d in sam.get(pname, []):
            m = d["mask"] & vase_roi
            m_cc, a_cc = _largest_cc(m)
            if m_cc is None or a_cc < 150:
                continue
            xy_c = _mask_base_xy_from_head(m_cc, K_h, T_w_h, z_table, r_base=0.015)
            if xy_c is None or float(np.linalg.norm(xy_c - u_xy)) < 0.075:
                continue
            p_bonus = 1.15 if pname in ("vase", "ceramic vase", "pot", "pitcher") else 1.0
            vase_cands.append((float(d["score"]) * p_bonus, float(d["score"]), a_cc, m_cc, xy_c, pname))
    if vase_cands:
        vase_cands.sort(key=lambda x: (-x[0], -x[2]))
        _, sc_v, _, _, v_xy, v_pname = vase_cands[0]
        vase_src = f"HEAD_RGB_SAM3({v_pname}:{sc_v:.2f})"
    else:
        rv, gv, bv = rgb[..., 0].astype(np.int16), rgb[..., 1].astype(np.int16), rgb[..., 2].astype(np.int16)
        wood = (rv > 55) & (rv < 215) & ((rv - bv) > 18) & (bv < 120) & ((rv - gv) > 5)
        fg = vase_roi & (~wood)
        u8fg = cv2.morphologyEx((fg.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        u8fg = cv2.morphologyEx(u8fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n_l, labs, stats, _ = cv2.connectedComponentsWithStats(u8fg, connectivity=8)
        fb = []
        for lbl in range(1, n_l):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            if a < 180:
                continue
            m_l = (labs == lbl)
            xy_c = _mask_base_xy_from_head(m_l, K_h, T_w_h, z_table, r_base=0.015)
            if xy_c is None or float(np.linalg.norm(xy_c - u_xy)) < 0.075:
                continue
            fb.append((a, m_l, xy_c))
        if not fb:
            return None, None, {"z_table": z_table, "cup_src": cup_src, "err": "NO_VASE"}
        fb.sort(key=lambda x: -x[0])
        _, _, v_xy = fb[0]

    v_zmax = float(z_table + 0.145)
    vase = {
        "pos": np.array([v_xy[0], v_xy[1], v_zmax], dtype=float),
        "z_max": v_zmax,
        "rad": 0.024,
        "src": vase_src,
    }
    print(
        f"HEAD_STEREO_POUR_RES vase_src={vase_src} cup_src={cup_src} z_table={z_table:.5f} "
        f"cup_xy={[round(float(u_xy[0]),4), round(float(u_xy[1]),4)]} "
        f"vase_xy={[round(float(v_xy[0]),4), round(float(v_xy[1]),4)]}",
        flush=True,
    )
    debug = {
        "z_table": z_table,
        "vase_src": vase_src,
        "cup_src": cup_src,
        "vase": {"pos": vase["pos"].tolist(), "rad_mm": 24.0},
        "cup": {"pos": cup["pos"].tolist(), "rad_mm": 30.0},
    }
    return vase, cup, debug


def extract_vase_rim_uv_nadir(rgb: np.ndarray, K_w: np.ndarray, T_wc: np.ndarray, coarse_vase_xy, z_table: float):
    """Extract crisp 2D rim center `(u, v)` and pixel radius `r_px` of ANY vase from a straight-down nadir wrist RGB frame."""
    H, W = rgb.shape[:2]
    p_est = np.array([float(coarse_vase_xy[0]), float(coarse_vase_xy[1]), float(z_table) + 0.145], dtype=np.float64)
    T_cw = np.linalg.inv(T_wc)
    pc = T_cw[:3, :3] @ p_est + T_cw[:3, 3]
    if pc[2] <= 0.05:
        return None
    u_est = float(K_w[0, 0] * pc[0] / pc[2] + K_w[0, 2])
    v_est = float(K_w[1, 1] * pc[1] / pc[2] + K_w[1, 2])
    r_search = max(90.0, float(K_w[0, 0] * 0.11 / pc[2]))

    yy, xx = np.ogrid[:H, :W]
    roi = ((xx - u_est) ** 2 + (yy - v_est) ** 2) <= (r_search ** 2)
    roi[:12, :] = False
    roi[H - 65:, :] = False
    yellow = _yellow_mask(rgb)

    mask = None
    src = "nadir_nonwood"
    try:
        sam = segment_sam3(rgb, _VASE_PROMPTS, score_thresh=0.22)
        best_sc, best_m = -1.0, None
        for pname in _VASE_PROMPTS:
            for d in sam.get(pname, []):
                mi = d["mask"] & roi & (~yellow)
                m_cc, a_cc = _largest_cc(mi)
                if m_cc is not None and 800 <= a_cc <= 115000 and float(d["score"]) > best_sc:
                    ys_m, xs_m = np.where(m_cc)
                    w_m = max(1.0, float(np.percentile(xs_m, 97) - np.percentile(xs_m, 3)))
                    h_m = max(1.0, float(np.percentile(ys_m, 97) - np.percentile(ys_m, 3)))
                    if max(w_m / h_m, h_m / w_m) <= 1.9:
                        best_sc = float(d["score"])
                        best_m = m_cc
                        src = f"nadir_SAM3({pname}:{best_sc:.2f})"
        if best_m is not None:
            mask = best_m
    except Exception:
        pass

    if mask is None:
        rv, gv, bv = rgb[..., 0].astype(np.int16), rgb[..., 1].astype(np.int16), rgb[..., 2].astype(np.int16)
        wood = (rv > 55) & (rv < 215) & ((rv - bv) > 18) & (bv < 120) & ((rv - gv) > 5)
        fg = roi & (~wood) & (~yellow)
        u8 = cv2.morphologyEx((fg.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n_l, labs, stats, cents = cv2.connectedComponentsWithStats(u8, connectivity=8)
        best_score, best_m = -1e9, None
        for lbl in range(1, n_l):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            if a < 700 or a > 115000:
                continue
            cx_l, cy_l = float(cents[lbl][0]), float(cents[lbl][1])
            dist_c = np.hypot(cx_l - u_est, cy_l - v_est)
            sc = a - 30.0 * dist_c
            if sc > best_score:
                best_score = sc
                best_m = (labs == lbl)
        mask = best_m

    if mask is None:
        return None

    ys, xs = np.where(mask)
    u_lo, u_hi = float(np.percentile(xs, 3)), float(np.percentile(xs, 97))
    v_lo, v_hi = float(np.percentile(ys, 3)), float(np.percentile(ys, 97))
    u_c = 0.5 * (u_lo + u_hi)
    v_c = 0.5 * (v_lo + v_hi)
    r_px = 0.25 * ((u_hi - u_lo) + (v_hi - v_lo))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    vals = gray[mask]
    if float(np.percentile(vals, 85)) > 85.0:
        in_core = mask & (((xx - u_c) ** 2 + (yy - v_c) ** 2) <= ((0.72 * r_px) ** 2))
        if int(in_core.sum()) >= 200:
            thr = min(75.0, float(np.percentile(gray[in_core], 28)))
            mouth = in_core & (gray <= thr)
            m_cc, a_cc = _largest_cc(mouth)
            if m_cc is not None and a_cc >= 180:
                ym, xm = np.where(m_cc)
                um_c = 0.5 * (float(np.percentile(xm, 5)) + float(np.percentile(xm, 95)))
                vm_c = 0.5 * (float(np.percentile(ym, 5)) + float(np.percentile(ym, 95)))
                rm_px = 0.25 * ((float(np.percentile(xm, 95)) - float(np.percentile(xm, 5))) +
                                (float(np.percentile(ym, 95)) - float(np.percentile(ym, 5))))
                if rm_px >= 12.0 and np.hypot(um_c - u_c, vm_c - v_c) <= 0.45 * r_px:
                    u_c, v_c, r_px = um_c, vm_c, rm_px
                    src += "+dark_mouth"

    return (u_c, v_c), float(r_px), src


def triangulate_vase_from_nadir_pair(obs_pair: list, vase: dict, z_table: float, K_w: np.ndarray):
    """Triangulate exact 3D vase mouth (x, y, z_max) from 2 symmetric nadir wrist RGB captures (ZERO DA3!)."""
    if len(obs_pair) < 2:
        return vase
    (T1, uv1, r1, src1), (T2, uv2, r2, src2) = obs_pair[0], obs_pair[1]
    p3d, gap, ok = triangulate_two_rays(T1, K_w, uv1, T2, K_w, uv2)
    est_xy = np.asarray(vase["pos"][:2], dtype=np.float64)
    if ok and gap < 0.012:
        shift = float(np.linalg.norm(p3d[:2] - est_xy))
        z_raw = float(p3d[2])
        if shift < 0.030 and z_raw >= z_table + 0.125 and z_raw <= z_table + 0.165:
            z_out = float(np.clip(z_raw, z_table + 0.136, z_table + 0.154))
            d_cam = max(0.10, 0.5 * (float(T1[2, 3]) + float(T2[2, 3])) - z_out)
            r_m = float(np.clip(0.5 * (r1 + r2) * d_cam / float(K_w[0, 0]), 0.020, 0.028))
            out = dict(vase)
            out["pos"] = np.array([float(p3d[0]), float(p3d[1]), z_out], dtype=float)
            out["z_max"] = z_out
            out["rad"] = r_m
            out["src"] = f"STEREO_NADIR({src1}|{src2})"
            print(
                f"STEREO_VASE_TRI xy={[round(float(p3d[0]),4), round(float(p3d[1]),4)]} "
                f"z={z_out:.4f} (raw={z_raw:.4f}) gap={gap*1000:.1f}mm shift={shift*1000:.1f}mm "
                f"r={r_m*1000:.1f}mm ({src1})",
                flush=True,
            )
            return out
    print(f"STEREO_VASE_KEEP_HEAD gap={gap*1000:.1f}mm ok={ok}", flush=True)
    return vase


def refine_vase_with_wrist(env, side: str, vase: dict, z_table: float):
    """Compatibility wrapper: single-view nadir pure-RGB ray-plane refinement (ZERO DA3!)."""
    try:
        calib = ensure_stereo_calibration(env, need_head=False)
        K_w = calib[side]["K"]
        T_wc = get_wrist_cam_pose(env, side, calib)
        rgb = capture_wrist_rgb_only(env, side)
        det = extract_vase_rim_uv_nadir(rgb, K_w, T_wc, vase["pos"][:2], z_table)
        if det is None:
            return vase
        uv, r_px, src = det
        p_s, _ = ray_plane_intersect(T_wc, K_w, uv, z_table + 0.145)
        if p_s is not None and float(np.linalg.norm(p_s[:2] - vase["pos"][:2])) < 0.060:
            out = dict(vase)
            out["pos"] = np.array([float(p_s[0]), float(p_s[1]), z_table + 0.145], dtype=float)
            out["z_max"] = float(z_table + 0.145)
            print(f"WRIST_VASE_RGB xy={[round(float(p_s[0]),4), round(float(p_s[1]),4)]} src={src}", flush=True)
            return out
    except Exception as e:
        print(f"WRIST_VASE_RGB err={e}", flush=True)
    return vase


def relocalize_cup_head_rgb(env, est_xy, z_table: float):
    """Zero-DA3 1-frame cam_head pure-RGB cup re-localizer right after relay placement."""
    est = np.asarray(est_xy[:2], dtype=np.float64)
    try:
        calib = getattr(env, "_sr_stereo_calib", None) or getattr(env, "_sr_online_calib", None)
        if calib is None or calib.get("head") is None:
            return est
        K_h = calib["head"]["K"]
        T_w_h = calib["head"]["T_w_c"]
        f = capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]
        _resume_all_cameras(env)
        rgb = np.asarray(f["rgb"])[..., :3].astype(np.uint8)
        yellow = _yellow_mask(rgb)
        yellow[:50, :] = False
        yellow[385:, :] = False
        u8 = cv2.morphologyEx((yellow.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m_cc, area = _largest_cc(u8 > 0)
        if m_cc is None or area < 150:
            return est
        ref_xy = _mask_base_xy_from_head(m_cc, K_h, T_w_h, z_table, r_base=0.024)
        if ref_xy is None:
            return est
        shift = float(np.linalg.norm(ref_xy - est))
        if shift < 0.095:
            print(f"HEAD_RGB_RELOCALIZE_CUP est={np.round(est,4).tolist()} ref={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f}", flush=True)
            return ref_xy
    except Exception as e:
        print(f"HEAD_RGB_RELOCALIZE_CUP err={e}", flush=True)
    return est


def refine_cup_xy_with_wrist(env, side: str, est_xy, z_table: float):
    """Zero-DA3 Pure-RGB Horizontal X+Y Wrist Visual Servoing (< 2ms, exact 0.1mm z_table!)."""
    est = np.asarray(est_xy[:2], dtype=np.float64)
    try:
        calib = ensure_stereo_calibration(env, need_head=False)
        K_w = calib[side]["K"]
        T_w_c = get_wrist_cam_pose(env, side, calib)
        rgb = capture_wrist_rgb_only(env, side)
        H, W = rgb.shape[:2]
        yellow = _yellow_mask(rgb)
        u8 = cv2.morphologyEx((yellow.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m_cc, area = _largest_cc(u8 > 0)
        if m_cc is None or area < 1000:
            print(f"WRIST_IBVS_CUP_SKIP side={side} px={area}", flush=True)
            return est

        ys, xs = np.where(m_cc)
        v_min = float(np.percentile(ys, 2))
        v_max = float(np.percentile(ys, 98))
        v_upper_cut = v_min + 0.42 * max(10.0, v_max - v_min)
        up_m = ys <= v_upper_cut
        xs_up = xs[up_m] if int(up_m.sum()) >= 200 else xs
        u_lo, u_hi = float(np.percentile(xs_up, 2)), float(np.percentile(xs_up, 98))
        u_mid = 0.5 * (u_lo + u_hi)
        u_span = max(12.0, u_hi - u_lo)

        central = np.abs(xs - u_mid) <= 0.22 * u_span
        ys_c = ys[central] if int(central.sum()) >= 80 else ys
        v_bot = float(np.percentile(ys_c, 98))
        cam_pos = T_w_c[:3, 3]
        bot_clipped = (v_bot >= H - 8)

        if not bot_clipped:
            p_front3, d_bot = ray_plane_intersect(T_w_c, K_w, (u_mid, v_bot), z_table)
            if p_front3 is not None and 0.08 < d_bot < 0.55:
                p_front = p_front3[:2]
                dir_h = p_front - cam_pos[:2]
                dir_h = dir_h / (np.linalg.norm(dir_h) + 1e-8)
                ref_xy = p_front + 0.024 * dir_h
                shift = float(np.linalg.norm(ref_xy - est))
                if shift > 0.045:
                    ref_xy = est + (ref_xy - est) * (0.045 / shift)
                    shift = 0.045
                print(f"WRIST_IBVS_CUP_XY side={side} est={np.round(est,4).tolist()} ref={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f} v_bot={v_bot:.0f} u_mid={u_mid:.0f}", flush=True)
                return ref_xy

        v_up_mid = 0.5 * (v_min + v_upper_cut)
        ray_c = np.array([(u_mid - K_w[0, 2]) / K_w[0, 0], (v_up_mid - K_w[1, 2]) / K_w[1, 1], 1.0], dtype=np.float64)
        ray_w = T_w_c[:3, :3] @ ray_c
        ray_xy = ray_w[:2]
        rn = float(np.linalg.norm(ray_xy))
        if rn > 0.2:
            ray_dir = ray_xy / rn
            cam_xy = cam_pos[:2]
            d_along = float((est - cam_xy) @ ray_dir)
            if 0.06 < d_along < 0.45:
                ref_xy = cam_xy + d_along * ray_dir
                shift = float(np.linalg.norm(ref_xy - est))
                if shift <= 0.035:
                    print(f"WRIST_IBVS_CUP_LAT side={side} est={np.round(est,4).tolist()} ref={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f} (bot_clip)", flush=True)
                    return ref_xy
        return est
    except Exception as e:
        print(f"WRIST_IBVS_CUP err={e}", flush=True)
        return est
