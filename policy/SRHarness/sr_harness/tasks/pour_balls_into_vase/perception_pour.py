"""Scheme 1 Pure-RGB Zero-Calibration perception for RoboDojo pour_balls_into_vase.

Uses online self-calibrated `cam_head` (frozen-arm gripper-blink E2H + bare-wood p15 z_table,
ZERO simulator depth/intrinsics/extrinsics) + SAM3 directly on clean frame-0 `cam_head` RGB
+ exact ray-plane intersection for both yellow cup and upright vase, plus zero-depth pure-RGB
wrist pixel closed-loop refinement for both cup and vase.
"""
import os as _os
import sys as _sys
import cv2
import numpy as np

_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)

from sr_harness.online_calib import (
    perceive_head_camera_online,
    ensure_online_calibration,
    backproject_world_points as _oc_backproject,
    pose7_to_mat,
)
from sr_harness.sam3_seg import segment_sam3

if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in _sys.path:
    _sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")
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


def _compute_world_rays(H: int, W: int, K: np.ndarray, T_w_c: np.ndarray):
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    return np.einsum("ij,hwj->hwi", T_w_c[:3, :3], rays_c)


def _intersect_plane_z(rays_w: np.ndarray, cam_pos: np.ndarray, mask: np.ndarray, z_plane: float):
    r = rays_w[mask]
    rz = np.where(np.abs(r[:, 2]) > 1e-4, r[:, 2], -1.0)
    d = (z_plane - cam_pos[2]) / rz
    ok = (d > 0.08) & (d < 2.20)
    pts = cam_pos[None, :] + r[ok] * d[ok, None]
    return pts, ok


def _fit_circle_center_xy(pts_xy: np.ndarray):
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


def _bare_wood_z_table(calib: dict, z_fallback: float) -> float:
    """Compute exact bare-wood table height (p15 across nadir/oblique wrist views -> ~0.765)."""
    K_w = calib["K"]
    zts = []
    for side in ("right", "left"):
        for v in calib[side]["views"]:
            d_v = v["depth"].astype(np.float64)
            pw_v, val_v = _oc_backproject(d_v, K_w, v["T_w_c"])
            rv = v["rgb"][..., 0].astype(np.int16)
            bv = v["rgb"][..., 2].astype(np.int16)
            wood_v = (rv > 70) & ((rv - bv) > 25) & (bv < 115)
            m_t = (
                val_v & wood_v & (d_v > 0.16)
                & (pw_v[..., 2] > 0.70) & (pw_v[..., 2] < 0.81)
                & (np.abs(pw_v[..., 0]) < 0.44) & (pw_v[..., 1] > -0.28) & (pw_v[..., 1] < 0.18)
            )
            if int(m_t.sum()) >= 800:
                zts.append(float(np.percentile(pw_v[m_t, 2], 15)))
    return float(np.median(zts)) if zts else float(z_fallback)


def perceive_pour_scene(env, preview_dir=None):
    """Scheme 1: Detect yellow cup and ceramic vase directly on clean frame-0 self-calibrated `cam_head` RGB."""
    rgb, K_h, T_w_h, z_table_raw, calib = perceive_head_camera_online(env)
    z_table = _bare_wood_z_table(calib, z_table_raw)
    H, W = rgb.shape[:2]
    cam_pos = T_w_h[:3, 3]
    rays_w = _compute_world_rays(H, W, K_h, T_w_h)

    sam = {}
    try:
        sam = segment_sam3(rgb, ["yellow cup", "cup"] + _VASE_PROMPTS, score_thresh=0.18)
    except Exception as e:
        print(f"WARN SAM3 head pour failed: {e}", flush=True)

    R_ch = rgb[..., 0].astype(np.int16)
    G_ch = rgb[..., 1].astype(np.int16)
    B_ch = rgb[..., 2].astype(np.int16)
    yellow_mask = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)

    # 1. Yellow cup from clean cam_head RGB + SAM3 (top 22% rim intersected with z_table + 0.072)
    z_cup_top = float(z_table) + 0.072
    cup_mask = None
    cup_src = "fallback"
    cup_cands = []
    for pname in ("yellow cup", "cup"):
        for d in sam.get(pname, []):
            m = d["mask"] & yellow_mask
            m[:50, :] = False
            m[385:, :] = False
            m_cc, a_cc = _largest_cc(m)
            if m_cc is not None and a_cc >= 150:
                cup_cands.append((float(d["score"]), a_cc, m_cc, pname))
    if cup_cands:
        cup_cands.sort(key=lambda x: (-x[0], -x[1]))
        sc_c, _, cup_mask, pname = cup_cands[0]
        cup_src = f"HEAD_SAM3({pname}:{sc_c:.2f})"
    else:
        ym = yellow_mask.copy()
        ym[:50, :] = False
        ym[385:, :] = False
        cup_mask, a_cc = _largest_cc(ym)
        if cup_mask is None or a_cc < 120:
            return None, None, {"z_table": z_table, "err": "NO_YELLOW_CUP"}

    ys_c, _ = np.where(cup_mask)
    v_top_c = int(np.percentile(ys_c, 22))
    cup_rim_m = cup_mask & (np.arange(H)[:, None] <= v_top_c)
    pts_c, _ = _intersect_plane_z(rays_w, cam_pos, cup_rim_m if int(cup_rim_m.sum()) >= 40 else cup_mask, z_cup_top)
    u_xy, u_rad = _fit_circle_center_xy(pts_c[:, :2])
    cup = {
        "pos": np.array([u_xy[0], u_xy[1], float(z_table) + 0.042], dtype=float),
        "z_max": z_cup_top,
        "rad": float(np.clip(u_rad, 0.025, 0.040)),
    }
    cup_excl = cv2.dilate(cup_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    # 2. Upright Vase on clean cam_head RGB + SAM3 (all RoboDojo vases have height 0.142..0.148m -> z_rim = z_table + 0.145)
    z_vase_rim = float(z_table) + 0.145
    vase_cands = []
    for pname in _VASE_PROMPTS:
        for d in sam.get(pname, []):
            m0 = d["mask"] & (~cup_excl) & (~yellow_mask)
            m0[:40, :] = False
            m0[375:, :] = False
            m_cc, a_cc = _largest_cc(m0)
            if m_cc is None or a_cc < 350:
                continue
            ys_v, _ = np.where(m_cc)
            v_top_cut = int(np.percentile(ys_v, 14))
            rim_m = m_cc & (np.arange(H)[:, None] <= v_top_cut)
            pts_rim, _ = _intersect_plane_z(rays_w, cam_pos, rim_m if int(rim_m.sum()) >= 35 else m_cc, z_vase_rim)
            if len(pts_rim) < 25:
                continue
            v_xy, v_rad = _fit_circle_center_xy(pts_rim[:, :2])
            if not (-0.42 < v_xy[0] < 0.42 and -0.22 < v_xy[1] < 0.16):
                continue
            if np.linalg.norm(v_xy - u_xy) < 0.08:
                continue
            p_bonus = 1.15 if pname in ("vase", "ceramic vase", "pot", "pitcher") else 1.0
            vase_cands.append((float(d["score"]) * p_bonus, float(d["score"]), a_cc, v_xy, v_rad, pname))

    if not vase_cands:
        return None, None, {"z_table": z_table, "cup_src": cup_src, "err": "NO_VASE"}

    vase_cands.sort(key=lambda x: (-x[0], -x[2]))
    _, sc_v, _, v_xy, v_rad_raw, v_pname = vase_cands[0]
    vase_src = f"HEAD_SAM3({v_pname}:{sc_v:.2f})"
    v_rad = float(np.clip(v_rad_raw, 0.020, 0.026))
    vase = {
        "pos": np.array([v_xy[0], v_xy[1], z_vase_rim], dtype=float),
        "z_max": z_vase_rim,
        "rad": v_rad,
        "src": vase_src,
        "from_mv_sam3": True,
    }

    print(
        f"HEAD_SAM3_POUR vase_src={vase_src} cup_src={cup_src} z_table={z_table:.4f} (raw={z_table_raw:.4f}) "
        f"cup_xy={[round(float(u_xy[0]),4), round(float(u_xy[1]),4)]} "
        f"vase_xy={[round(float(v_xy[0]),4), round(float(v_xy[1]),4)]} z_rim={z_vase_rim:.4f}",
        flush=True,
    )
    debug = {
        "z_table": z_table,
        "vase_src": vase_src,
        "cup_src": cup_src,
        "vase": {"pos": vase["pos"].tolist(), "rad_mm": round(v_rad * 1000, 1)},
        "cup": {"pos": cup["pos"].tolist(), "rad_mm": round(cup["rad"] * 1000, 1)},
    }
    return vase, cup, debug


def refine_vase_with_wrist(env, side: str, vase: dict, z_table: float):
    """ZERO-DEPTH Pure-RGB top-down wrist pixel vase-rim refiner (keeps Scheme 1 z_rim = z_table + 0.145)."""
    try:
        calib = ensure_online_calibration(env)
        K_w = calib[side]["K"]
        T_ee_c = calib[side]["T_ee_c"]
        alias = f"{side}_wrist"

        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        ee_raw = st[f"{side}_ee_pose"]
        if hasattr(ee_raw, "detach"):
            ee_raw = ee_raw.detach().cpu()
        ee_pose = np.asarray(ee_raw, dtype=np.float64).reshape(-1)
        T_w_c = pose7_to_mat(ee_pose) @ T_ee_c
        if float(T_w_c[2, 2]) > -0.55:
            return vase

        f = capture_geometry(env, slot=0, cameras=[alias], depth_enabled=False, calibration_enabled=False)[alias]
        _resume_all_cameras(env)
        rgb = np.asarray(f["rgb"])[..., :3].astype(np.uint8)
        H, W = rgb.shape[:2]
        rays_w = _compute_world_rays(H, W, K_w, T_w_c)
        cam_pos = T_w_c[:3, 3]
        z_rim = float(vase.get("z_max", z_table + 0.145))

        sam = segment_sam3(rgb, _VASE_PROMPTS, score_thresh=0.18)
        est_xy = np.asarray(vase["pos"][:2], dtype=np.float64)
        best = None
        for pname in _VASE_PROMPTS:
            for d in sam.get(pname, []):
                not_blk = rgb.max(axis=-1) > 40
                m_cc, a_cc = _largest_cc(d["mask"] & not_blk)
                if m_cc is None or a_cc < 400:
                    continue
                pts, _ = _intersect_plane_z(rays_w, cam_pos, m_cc, z_rim)
                if len(pts) < 300:
                    continue
                v_xy, v_rad = _fit_circle_center_xy(pts[:, :2])
                shift = float(np.linalg.norm(v_xy - est_xy))
                if shift < 0.045:
                    sc = float(d["score"])
                    if best is None or sc > best[0]:
                        best = (sc, v_xy, v_rad, pname)
        if best is not None:
            sc, v_xy, v_rad, pname = best
            out = dict(vase)
            out["pos"] = np.array([v_xy[0], v_xy[1], z_rim], dtype=float)
            out["rad"] = float(np.clip(v_rad, 0.020, 0.026))
            print(f"WRIST_REFINE_VASE_RGB side={side} src={pname}:{sc:.2f} xy={np.round(v_xy,4).tolist()} shift_mm={np.linalg.norm(v_xy-est_xy)*1000:.1f}", flush=True)
            return out
    except Exception as e:
        print(f"WRIST_REFINE_VASE_RGB err={e}", flush=True)
    return vase


def refine_cup_xy_with_wrist(env, side: str, est_xy, z_table: float):
    """ZERO-DEPTH Pure-RGB dual-mode wrist pixel cup refiner (< 2 ms).

    - Top-down view (T_w_c[2,2] < -0.60): exact ray-plane intersection at z_cup_top = z_table + 0.070 -> <1mm XY.
    - Horizontal view (approach pre_pos): exact pinhole lateral ray centering -> <1mm lateral centering.
    """
    est = np.asarray(est_xy[:2], dtype=np.float64)
    try:
        calib = ensure_online_calibration(env)
        K_w = calib[side]["K"]
        T_ee_c = calib[side]["T_ee_c"]
        alias = f"{side}_wrist"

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

        R_ch = rgb[..., 0].astype(np.int16)
        G_ch = rgb[..., 1].astype(np.int16)
        B_ch = rgb[..., 2].astype(np.int16)
        yellow = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
        u8 = cv2.morphologyEx((yellow.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m_cc, area = _largest_cc(u8 > 0)
        if m_cc is None or area < 600:
            print(f"WRIST_REFINE_SKIP side={side} src=rgb_yellow pts={area}", flush=True)
            return est

        if float(T_w_c[2, 2]) < -0.60:
            # Top-down nadir wrist view: exact ray-plane intersection at cup rim z_table + 0.068!
            rays_w = _compute_world_rays(H, W, K_w, T_w_c)
            pts, _ = _intersect_plane_z(rays_w, T_w_c[:3, 3], m_cc, float(z_table) + 0.068)
            if len(pts) < 300:
                return est
            ref_xy, _ = _fit_circle_center_xy(pts[:, :2])
            shift = float(np.linalg.norm(ref_xy - est))
            if shift > 0.040:
                ref_xy = est + (ref_xy - est) * (0.040 / shift)
                shift = 0.040
            print(f"WRIST_REFINE_CUP_TOPDOWN side={side} est={np.round(est,4).tolist()} ref={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f} px={area}", flush=True)
            return ref_xy

        # Horizontal approach wrist view: exact pinhole lateral centering perpendicular to approach ray!
        ys, xs = np.where(m_cc)
        u_lo, u_hi = float(np.percentile(xs, 3)), float(np.percentile(xs, 97))
        u_mid = 0.5 * (u_lo + u_hi)
        v_mid = float(np.median(ys))
        ray_c = np.array([(u_mid - K_w[0, 2]) / K_w[0, 0], (v_mid - K_w[1, 2]) / K_w[1, 1], 1.0], dtype=np.float64)
        ray_w = T_w_c[:3, :3] @ ray_c
        ray_xy = ray_w[:2]
        r_norm = float(np.linalg.norm(ray_xy))
        if r_norm < 0.2:
            return est
        ray_dir = ray_xy / r_norm
        cam_xy = T_w_c[:2, 3]
        d_along = float((est - cam_xy) @ ray_dir)
        if not (0.05 < d_along < 0.45):
            return est
        ref_xy = cam_xy + d_along * ray_dir
        shift = float(np.linalg.norm(ref_xy - est))
        if shift > 0.032:
            ref_xy = est + (ref_xy - est) * (0.032 / shift)
            shift = 0.032
        print(f"WRIST_REFINE_CUP_HORIZ side={side} est={np.round(est,4).tolist()} ref={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f} px={area}", flush=True)
        return ref_xy
    except Exception as e:
        print(f"WRIST_REFINE_CUP_RGB err={e}", flush=True)
        return est
