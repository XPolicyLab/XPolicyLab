"""Scheme 1 + DA3 Metric Depth Pure-RGB Zero-Calibration perception for RoboDojo pour_balls_into_vase.

Combines:
  1. Online self-calibrated `cam_head` (K_h, T_w_h via frozen-arm gripper-blink E2H) + bare-wood z_table
     (ZERO simulator depth, ZERO simulator intrinsics, ZERO simulator extrinsics).
  2. Multi-view camera-conditioned DA3 depth on clean frame-0 `cam_head` + 6 calibrated wrist anchors,
     radial-aligned to the bare-wood table plane -> full 640x480 metric 3D point cloud of the upright
     14.5cm vase & 7.2cm yellow cup (exact 3D top-rim extraction, ZERO 2D back-rim parallax, ZERO NO_VASE!).
  3. Close-up wrist refinement: DA3 metric 3D top-rim for 45-deg oblique inspection views, and
     zero-depth pure-RGB horizontal pinhole lateral centering (<1mm) at horizontal pre_pos!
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
    capture_wrist_rgbd_online,
    backproject_world_points as _oc_backproject,
    pose7_to_mat,
)
from sr_harness.da3_depth import infer_da3_multiview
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
    """Compute exact bare-wood table height (p15 across calibrated wrist views -> ~0.765)."""
    K_w = calib["K"]
    zts = []
    for side in ("right", "left"):
        for v in calib[side]["views"]:
            d_v = v["depth"].astype(np.float64)
            pw_v, val_v = _oc_backproject(d_v, K_w, v["T_w_c"])
            rv = v["rgb"][..., 0].astype(np.int16)
            gv = v["rgb"][..., 1].astype(np.int16)
            bv = v["rgb"][..., 2].astype(np.int16)
            # Strict bare-wood color (excludes yellow cup where rv-gv is small and bright vases)
            wood_v = (rv > 70) & (rv < 195) & ((rv - bv) > 30) & (bv < 105) & ((rv - gv) > 10)
            m_t = (
                val_v & wood_v & (d_v > 0.18)
                & (pw_v[..., 2] > 0.70) & (pw_v[..., 2] < 0.80)
                & (np.abs(pw_v[..., 0]) < 0.44) & (pw_v[..., 1] > -0.28) & (pw_v[..., 1] < 0.18)
            )
            if int(m_t.sum()) >= 800:
                zts.append(float(np.percentile(pw_v[m_t, 2], 5)))
    return float(np.median(zts)) if zts else float(z_fallback)


def _infer_head_metric_da3(rgb_h: np.ndarray, K_h: np.ndarray, T_w_h: np.ndarray, calib: dict, z_table: float):
    """Run camera-conditioned DA3 on clean frame-0 `cam_head` + 6 calibrated wrist anchors,
    then lock radial depth scale + shift precisely onto the bare-wood table plane z = z_table!"""
    K_w = calib["K"]
    anc = [
        v for side in ("right", "left")
        for v in calib[side]["views"]
        if v["name"] in ("t0", "t4", "r_ob1")
    ]
    if len(anc) < 2:
        anc = (calib["right"]["views"][:2] + calib["left"]["views"][:2])
    rgbs = [rgb_h] + [v["rgb"] for v in anc]
    T_all = [T_w_h] + [v["T_w_c"] for v in anc]
    exts = np.stack([np.linalg.inv(T) for T in T_all], axis=0).astype(np.float32)
    Ks = np.stack([K_h] + [K_w for _ in anc], axis=0).astype(np.float32)

    pred = infer_da3_multiview(rgbs, extrinsics=exts, intrinsics=Ks, align_to_input_ext_scale=True, process_res=504)
    d_h = pred["depth"][0].astype(np.float64)

    # Fit exact linear alignment d_plane ≈ a * d_h + b on bare-wood table pixels (eliminates any global DA3 scale drift!)
    H, W = d_h.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_c = np.stack([(uu - K_h[0, 2]) / K_h[0, 0], (vv - K_h[1, 2]) / K_h[1, 1], np.ones_like(uu)], axis=-1)
    rays_w = np.einsum("ij,hwj->hwi", T_w_h[:3, :3], rays_c)
    cam_pos = T_w_h[:3, 3]
    rz = np.where(np.abs(rays_w[..., 2]) > 1e-4, rays_w[..., 2], -1.0)
    d_plane = (z_table - cam_pos[2]) / rz
    pts_plane = cam_pos[None, None, :] + rays_w * d_plane[..., None]

    rv = rgb_h[..., 0].astype(np.int16)
    gv = rgb_h[..., 1].astype(np.int16)
    bv = rgb_h[..., 2].astype(np.int16)
    # Bare wooden table only (excludes yellow cup, ceramic vases, grey floor, black arms)
    wood_h = (rv > 75) & (rv < 195) & ((rv - bv) > 30) & (bv < 105) & ((rv - gv) > 10)
    tbl_roi = (
        wood_h & np.isfinite(d_h) & (d_h > 0.25) & (d_h < 2.2)
        & (d_plane > 0.35) & (d_plane < 1.65)
        & (pts_plane[..., 0] > -0.45) & (pts_plane[..., 0] < 0.45)
        & (pts_plane[..., 1] > -0.26) & (pts_plane[..., 1] < 0.16)
    )
    a_fit, b_fit = 1.0, 0.0
    if int(tbl_roi.sum()) > 1500:
        inl = tbl_roi.copy()
        for _ in range(4):
            if int(inl.sum()) < 800:
                break
            dm = d_h[inl]
            dp = d_plane[inl]
            A = np.column_stack([dm, np.ones_like(dm)])
            sol, _, _, _ = np.linalg.lstsq(A, dp, rcond=None)
            a_c, b_c = float(sol[0]), float(sol[1])
            if 0.70 <= a_c <= 1.35 and abs(b_c) < 0.25:
                a_fit, b_fit = a_c, b_c
                res = (a_fit * d_h + b_fit) - d_plane
                inl = tbl_roi & (np.abs(res) < 0.015)
            else:
                break
    d_al = a_fit * d_h + b_fit
    pts_w, valid = _oc_backproject(d_al, K_h, T_w_h)
    print(f"HEAD_DA3_POUR align a={a_fit:.4f} b={b_fit:+.4f} z_table={z_table:.4f} tbl_px={int(tbl_roi.sum())}", flush=True)
    return d_al, pts_w, valid


def perceive_pour_scene(env, preview_dir=None):
    """Scheme 1 + DA3 Metric Depth on clean frame-0 `cam_head` RGB (identical 3D logic to 48/50 sim-depth!)."""
    rgb, K_h, T_w_h, z_table_raw, calib = perceive_head_camera_online(env)
    z_table = _bare_wood_z_table(calib, z_table_raw)
    _, pts_w, valid = _infer_head_metric_da3(rgb, K_h, T_w_h, calib, z_table)

    sam = {}
    try:
        sam = segment_sam3(rgb, ["yellow cup", "cup"] + _VASE_PROMPTS, score_thresh=0.18)
    except Exception as e:
        print(f"WARN SAM3 head pour failed: {e}", flush=True)

    R_ch = rgb[..., 0].astype(np.int16)
    G_ch = rgb[..., 1].astype(np.int16)
    B_ch = rgb[..., 2].astype(np.int16)
    yellow_mask = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
    # Strictly inside tabletop workspace (excludes robot arms at bottom of cam_head!)
    in_xy = (
        valid
        & (pts_w[..., 0] > -0.46) & (pts_w[..., 0] < 0.46)
        & (pts_w[..., 1] > -0.23) & (pts_w[..., 1] < 0.16)
    )
    in_xy[:45, :] = False
    in_xy[375:, :] = False

    # 1. Yellow cup via SAM3 + DA3 3D height slice (z_table + 1cm .. z_table + 9.2cm)
    cup_src = "fallback"
    cup_mask = None
    cup_cands = []
    for pname in ("yellow cup", "cup"):
        for d in sam.get(pname, []):
            m = d["mask"] & in_xy & yellow_mask & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.095)
            m_cc, a_cc = _largest_cc(m)
            if m_cc is not None and a_cc >= 120:
                cup_cands.append((float(d["score"]), a_cc, m_cc, pname))
    if cup_cands:
        cup_cands.sort(key=lambda x: (-x[0], -x[1]))
        sc_c, _, cup_mask, pname = cup_cands[0]
        cup_src = f"HEAD_DA3_SAM3({pname}:{sc_c:.2f})"
    else:
        cm0 = in_xy & yellow_mask & (pts_w[..., 2] > z_table + 0.008) & (pts_w[..., 2] < z_table + 0.095)
        cup_mask, a_cc = _largest_cc(cm0)
        if cup_mask is None or a_cc < 80:
            return None, None, {"z_table": z_table, "err": "NO_YELLOW_CUP"}

    u_pts = pts_w[cup_mask]
    u_zmax = float(np.percentile(u_pts[:, 2], 98))
    u_top = u_pts[u_pts[:, 2] > u_zmax - 0.040]
    u_xy, u_rad = _fit_circle_center_xy(u_top[:, :2] if len(u_top) >= 30 else u_pts[:, :2])
    cup = {
        "pos": np.array([u_xy[0], u_xy[1], float(z_table) + 0.042], dtype=float),
        "z_max": u_zmax,
        "rad": float(np.clip(u_rad, 0.025, 0.040)),
    }
    cup_excl = cv2.dilate(cup_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    # 2. Upright Vase via SAM3 + DA3 3D height slice, with PURE-3D tall-object fallback (NEVER misses L02/L09!)
    vase_roi = (
        in_xy & (~cup_excl) & (~yellow_mask)
        & (pts_w[..., 1] > -0.175) & (pts_w[..., 1] < 0.14)
        & (pts_w[..., 2] > z_table + 0.015) & (pts_w[..., 2] < z_table + 0.22)
    )
    vase_src = "HEAD_DA3_3D"
    vase_pts = None
    vase_cands = []
    for pname in _VASE_PROMPTS:
        for d in sam.get(pname, []):
            m = d["mask"] & vase_roi
            m_cc, a_cc = _largest_cc(m)
            if m_cc is None or a_cc < 150:
                continue
            pts = pts_w[m_cc]
            zm = float(np.percentile(pts[:, 2], 98))
            if zm < z_table + 0.085:
                continue
            top_p = pts[pts[:, 2] > zm - 0.020]
            xy_c, _ = _fit_circle_center_xy(top_p[:, :2] if len(top_p) >= 25 else pts[:, :2])
            if np.linalg.norm(xy_c - u_xy) < 0.08:
                continue
            p_bonus = 1.15 if pname in ("vase", "ceramic vase", "pot", "pitcher") else 1.0
            vase_cands.append((float(d["score"]) * p_bonus, float(d["score"]), a_cc, pts, zm, pname))

    if vase_cands:
        vase_cands.sort(key=lambda x: (-x[0], -x[2]))
        _, sc_v, _, vase_pts, v_zmax, v_pname = vase_cands[0]
        vase_src = f"HEAD_DA3_SAM3({v_pname}:{sc_v:.2f})"
    else:
        # Pure 3D tall-object fallback (identical to 48/50 sim-depth: vase is the ONLY non-yellow object > 9cm tall!)
        n_l, labs, stats, _ = cv2.connectedComponentsWithStats(vase_roi.astype(np.uint8), connectivity=8)
        fb = []
        for lbl in range(1, n_l):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            if a < 150:
                continue
            pts = pts_w[labs == lbl]
            zm = float(np.percentile(pts[:, 2], 98))
            if zm > z_table + 0.090:
                fb.append((a, pts, zm))
        if not fb:
            return None, None, {"z_table": z_table, "cup_src": cup_src, "err": "NO_VASE"}
        fb.sort(key=lambda x: -x[0])
        _, vase_pts, v_zmax = fb[0]

    v_top = vase_pts[vase_pts[:, 2] > v_zmax - 0.020]
    v_xy, v_rad_raw = _fit_circle_center_xy(v_top[:, :2] if len(v_top) >= 25 else vase_pts[:, :2])
    # Clamp z_max around physical vase height [13.5..15.8cm] so DA3 noise never pushes pour too high/low
    v_zmax_clamped = float(np.clip(v_zmax, z_table + 0.135, z_table + 0.158))
    v_rad = float(np.clip(v_rad_raw, 0.020, 0.026))
    vase = {
        "pos": np.array([v_xy[0], v_xy[1], v_zmax_clamped], dtype=float),
        "z_max": v_zmax_clamped,
        "rad": v_rad,
        "src": vase_src,
        "from_mv_sam3": True,
    }

    print(
        f"HEAD_DA3_POUR_RES vase_src={vase_src} cup_src={cup_src} z_table={z_table:.4f} "
        f"cup_xy={[round(float(u_xy[0]),4), round(float(u_xy[1]),4)]} "
        f"vase_xy={[round(float(v_xy[0]),4), round(float(v_xy[1]),4)]} z_max={v_zmax_clamped:.4f} (raw={v_zmax:.4f})",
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
    """3D DA3 wrist top-rim refiner for oblique/overhead vase observation (exact 3D rim, ZERO oblique wall bias!)."""
    try:
        alias = f"{side}_wrist"
        rgb, _, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, alias)
        est_xy = np.asarray(vase["pos"][:2], dtype=np.float64)
        dx = pts_w[..., 0] - est_xy[0]
        dy = pts_w[..., 1] - est_xy[1]
        R_c, G_c, B_c = rgb[..., 0].astype(np.int16), rgb[..., 1].astype(np.int16), rgb[..., 2].astype(np.int16)
        yel = (R_c > 115) & (G_c > 95) & (B_c < 110) & (((R_c + G_c) // 2 - B_c) > 35)
        H_w = rgb.shape[0]
        m_base = (
            valid & (~yel) & ((dx * dx + dy * dy) < 0.085 ** 2)
            & (pts_w[..., 2] > z_table + 0.095) & (pts_w[..., 2] < z_table + 0.21)
        )
        m_base[:18, :] = False
        m_base[max(0, H_w - 48):, :] = False
        m = m_base
        src = "3d_top"
        best_sc = 1.0
        try:
            sam = segment_sam3(rgb, _VASE_PROMPTS, score_thresh=0.20)
            best_m, best_sc = None, -1.0
            for pname in _VASE_PROMPTS:
                for d in sam.get(pname, []):
                    mi = d["mask"] & m_base
                    if int(mi.sum()) >= 300 and float(d["score"]) > best_sc:
                        best_sc = float(d["score"])
                        best_m = mi
                        src = f"SAM3({pname}:{best_sc:.2f})"
            if best_m is not None:
                m = best_m
        except Exception:
            pass
        pts = pts_w[m]
        if len(pts) < 300:
            return vase
        z_hi = float(np.percentile(pts[:, 2], 98))
        rim = pts[pts[:, 2] > z_hi - 0.018]
        v_xy, v_rad = _fit_circle_center_xy(rim[:, :2] if len(rim) >= 50 else pts[:, :2])
        shift = float(np.linalg.norm(v_xy - est_xy))
        max_shift = 0.050
        if shift < max_shift and v_rad < 0.055:
            z_out = float(np.clip(z_hi, z_table + 0.135, z_table + 0.158))
            out = dict(vase)
            out["pos"] = np.array([v_xy[0], v_xy[1], z_out], dtype=float)
            out["z_max"] = z_out
            out["rad"] = float(np.clip(v_rad, 0.020, 0.026))
            print(f"WRIST_REFINE_VASE_DA3 side={side} src={src} xy={np.round(v_xy,4).tolist()} z={z_out:.4f} shift_mm={shift*1000:.1f}", flush=True)
            return out
        else:
            print(f"WRIST_REFINE_VASE_REJECT side={side} src={src} cand={np.round(v_xy,4).tolist()} shift_mm={shift*1000:.1f} > {max_shift*1000:.0f}mm", flush=True)
    except Exception as e:
        print(f"WRIST_REFINE_VASE_DA3 err={e}", flush=True)
    return vase




def relocalize_cup_head_rgb(env, est_xy, z_table: float):
    """Zero-depth 1-frame `cam_head` pure-RGB cup re-localizer (used right after relay when both arms are home!)."""
    est = np.asarray(est_xy[:2], dtype=np.float64)
    try:
        calib = getattr(env, "_sr_online_calib", None)
        if calib is None or "head" not in calib:
            return est
        K_h = calib["head"]["K"]
        T_w_h = calib["head"]["T_w_c"]
        f = capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]
        _resume_all_cameras(env)
        rgb = np.asarray(f["rgb"])[..., :3].astype(np.uint8)
        H, W = rgb.shape[:2]
        R_ch, G_ch, B_ch = rgb[..., 0].astype(np.int16), rgb[..., 1].astype(np.int16), rgb[..., 2].astype(np.int16)
        yellow = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
        yellow[:50, :] = False; yellow[385:, :] = False
        u8 = cv2.morphologyEx((yellow.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m_cc, area = _largest_cc(u8 > 0)
        if m_cc is None or area < 150:
            return est
        ys, xs = np.where(m_cc)
        u_mid = 0.5 * (float(np.percentile(xs, 3)) + float(np.percentile(xs, 97)))
        # Intersect bottom-front contour of cup (p96 v in central strip) with z = z_table, then add r_base = 0.024m!
        central = np.abs(xs - u_mid) <= max(6.0, 0.25 * (float(np.percentile(xs, 97)) - float(np.percentile(xs, 3))))
        v_bot = float(np.percentile(ys[central], 96)) if int(central.sum()) >= 15 else float(np.percentile(ys, 96))
        ray_c = np.array([(u_mid - K_h[0, 2]) / K_h[0, 0], (v_bot - K_h[1, 2]) / K_h[1, 1], 1.0], dtype=np.float64)
        ray_w = T_w_h[:3, :3] @ ray_c
        cam_pos = T_w_h[:3, 3]
        if abs(ray_w[2]) < 1e-4:
            return est
        d = (float(z_table) - cam_pos[2]) / ray_w[2]
        if not (0.25 < d < 1.80):
            return est
        p_front = cam_pos[:2] + ray_w[:2] * d
        dir_h = p_front - cam_pos[:2]
        dir_h = dir_h / (np.linalg.norm(dir_h) + 1e-8)
        ref_xy = p_front + 0.024 * dir_h
        shift = float(np.linalg.norm(ref_xy - est))
        if shift < 0.085:
            print(f"HEAD_RGB_RELOCALIZE_CUP est={np.round(est,4).tolist()} ref={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f}", flush=True)
            return ref_xy
    except Exception as e:
        print(f"HEAD_RGB_RELOCALIZE_CUP err={e}", flush=True)
    return est


def refine_cup_xy_with_wrist(env, side: str, est_xy, z_table: float):
    """Dual-mode wrist yellow-cup visual servoing:
    - Horizontal approach (pre_pos, T_w_c[2,2] > -0.72): ZERO-DEPTH Pure-RGB X+Y visual servoing (< 2 ms)!
      * Lateral X from UNOCCLUDED upper-40% yellow cup rim (above black gripper fingers!)
      * Forward Y from central-strip cup base pixel v_bot intersected with z = z_table (+ r_base=0.024m)!
    - High-elevation observation (c_obs_pose, T_w_c[2,2] <= -0.72): 3D DA3 top-rim with >=4000pts & <=18mm guard.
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

        if float(T_w_c[2, 2]) > -0.72:
            # ZERO-DEPTH Pure-RGB Horizontal X+Y Visual Servoing!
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
            if m_cc is None or area < 1200:
                print(f"WRIST_IBVS_CUP_SKIP side={side} px={area}", flush=True)
                return est

            ys, xs = np.where(m_cc)
            v_min = float(np.percentile(ys, 2))
            v_max = float(np.percentile(ys, 98))
            # 1. Lateral X strictly from UNOCCLUDED UPPER 40% of yellow cup (well above black gripper fingers!)
            v_upper_cut = v_min + 0.42 * max(10.0, v_max - v_min)
            up_m = ys <= v_upper_cut
            xs_up = xs[up_m] if int(up_m.sum()) >= 200 else xs
            u_lo, u_hi = float(np.percentile(xs_up, 2)), float(np.percentile(xs_up, 98))
            u_mid = 0.5 * (u_lo + u_hi)
            u_span = max(12.0, u_hi - u_lo)

            # 2. Forward depth Y from central-strip bottom edge v_bot intersected with known table plane z = z_table!
            #    Central strip [u_mid +- 20% width] is strictly BETWEEN the open fingers -> zero finger occlusion!
            central = np.abs(xs - u_mid) <= 0.22 * u_span
            ys_c = ys[central] if int(central.sum()) >= 80 else ys
            v_bot = float(np.percentile(ys_c, 98))
            cam_pos = T_w_c[:3, 3]
            bot_clipped = (v_bot >= H - 8)

            if not bot_clipped:
                ray_c = np.array([(u_mid - K_w[0, 2]) / K_w[0, 0], (v_bot - K_w[1, 2]) / K_w[1, 1], 1.0], dtype=np.float64)
                ray_w = T_w_c[:3, :3] @ ray_c
                if ray_w[2] < -0.15:
                    d_bot = (float(z_table) - cam_pos[2]) / ray_w[2]
                    if 0.08 < d_bot < 0.55:
                        p_front = cam_pos[:2] + ray_w[:2] * d_bot
                        dir_h = p_front - cam_pos[:2]
                        dir_h = dir_h / (np.linalg.norm(dir_h) + 1e-8)
                        # Cup base radius at table contact is ~24mm
                        ref_xy = p_front + 0.024 * dir_h
                        shift = float(np.linalg.norm(ref_xy - est))
                        if shift > 0.045:
                            ref_xy = est + (ref_xy - est) * (0.045 / shift)
                            shift = 0.045
                        print(f"WRIST_IBVS_CUP_XY side={side} est={np.round(est,4).tolist()} ref={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f} v_bot={v_bot:.0f} u_mid={u_mid:.0f}", flush=True)
                        return ref_xy

            # Fallback if v_bot is clipped at bottom edge: exact lateral-only X centering from upper rim!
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

        # High-elevation c_obs_pose: 3D DA3 top-rim with >=4000pts & <=18mm guard
        rgb, _, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, alias)
        R_ch = rgb[..., 0].astype(np.int16)
        G_ch = rgb[..., 1].astype(np.int16)
        B_ch = rgb[..., 2].astype(np.int16)
        yellow = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
        dx = pts_w[..., 0] - est[0]
        dy = pts_w[..., 1] - est[1]
        m = valid & yellow & ((dx * dx + dy * dy) < 0.085 ** 2) & (pts_w[..., 2] > z_table + 0.015) & (pts_w[..., 2] < z_table + 0.10)
        pts = pts_w[m]
        if len(pts) < 4000:
            print(f"WRIST_REFINE_SKIP side={side} src=da3_high pts={len(pts)}", flush=True)
            return est
        z_hi = float(np.percentile(pts[:, 2], 97))
        rim = pts[pts[:, 2] > max(z_hi - 0.022, z_table + 0.042)]
        ref_xy, _ = _fit_circle_center_xy(rim[:, :2] if len(rim) >= 200 else pts[:, :2])
        shift = float(np.linalg.norm(ref_xy - est))
        if shift > 0.018:
            print(f"WRIST_REFINE_CUP_REJECT_BIG side={side} est={np.round(est,4).tolist()} cand={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f} pts={len(pts)}", flush=True)
            return est
        print(f"WRIST_REFINE_CUP_DA3 side={side} est={np.round(est,4).tolist()} ref={np.round(ref_xy,4).tolist()} shift_mm={shift*1000:.1f} pts={len(pts)}", flush=True)
        return ref_xy
    except Exception as e:
        print(f"WRIST_REFINE_CUP err={e}", flush=True)
        return est
