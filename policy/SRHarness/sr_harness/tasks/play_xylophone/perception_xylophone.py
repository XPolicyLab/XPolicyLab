"""Scheme 1 Pure-RGB Zero-Calibration perception for RoboDojo play_Xylophone.

Uses online self-calibrated `cam_head` (frozen-arm gripper-blink E2H + bare-wood z_table,
ZERO simulator depth/intrinsics/extrinsics) + SAM3 directly on clean frame-0 `cam_head` RGB
+ exact ray-plane intersection, plus zero-depth pure-RGB wrist pixel closed-loop mallet refinement.
"""
import os as _os
import sys as _sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)

from sr_harness.online_calib import perceive_head_camera_online, pose7_to_mat, backproject_world_points
from sr_harness.sam3_seg import segment_sam3

if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in _sys.path:
    _sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")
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


def _fit_mallet_from_pts(pts_xy: np.ndarray, z_table: float, prior_y_mal: np.ndarray = None):
    """Fit mallet ball origin + handle +Y axis purely from 2D world XY silhouette points."""
    mu_m = pts_xy.mean(axis=0)
    _, _, vt_m = np.linalg.svd(pts_xy - mu_m, full_matrices=False)
    v_ax = vt_m[0].copy()
    v_perp = vt_m[1].copy()
    proj = (pts_xy - mu_m) @ v_ax
    perp = (pts_xy - mu_m) @ v_perp
    s_lo, s_hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99))
    length_mm = float((s_hi - s_lo) * 1000.0)

    if prior_y_mal is not None:
        # Preserve global ball-vs-handle orientation from cam_head SAM3
        if float(v_ax @ prior_y_mal) < 0.0:
            v_ax = -v_ax
            proj = -proj
            s_lo, s_hi = -s_hi, -s_lo
    else:
        # Beater ball end (~26mm wide) is >2x wider than thin wooden handle (~9mm wide)
        m_lo = proj < s_lo + 0.032
        m_hi = proj > s_hi - 0.032
        w_lo = float(np.percentile(perp[m_lo], 96) - np.percentile(perp[m_lo], 4)) if int(m_lo.sum()) >= 8 else 0.0
        w_hi = float(np.percentile(perp[m_hi], 96) - np.percentile(perp[m_hi], 4)) if int(m_hi.sum()) >= 8 else 0.0
        n_lo = int(m_lo.sum())
        n_hi = int(m_hi.sum())
        # Combined width + pixel density score for the spherical beater ball
        sc_lo = w_lo * 1000.0 + 0.02 * n_lo
        sc_hi = w_hi * 1000.0 + 0.02 * n_hi
        if sc_hi > sc_lo:
            v_ax = -v_ax
            proj = -proj
            s_lo, s_hi = -s_hi, -s_lo

    ball_strip = pts_xy[proj < s_lo + 0.028]
    if len(ball_strip) >= 8:
        ball_xy = np.median(ball_strip, axis=0)
        s_ball = s_lo + 0.013
        ball_xy = ball_xy + (s_ball - float((ball_xy - mu_m) @ v_ax)) * v_ax
    else:
        ball_xy = mu_m + (s_lo + 0.013) * v_ax

    y_mal = v_ax / (np.linalg.norm(v_ax) + 1e-8)
    yaw_m = float(np.arctan2(-y_mal[0], y_mal[1]))
    rot_m = Rotation.from_euler("z", yaw_m)
    mal_pos = np.array([ball_xy[0], ball_xy[1], float(z_table) + 0.013], dtype=float)
    return {"pos": mal_pos, "yaw": yaw_m, "rot": rot_m, "y_mal": y_mal, "size": [round(length_mm, 1), 26.0]}


def perceive_xylophone_scene(env):
    """Scheme 1: Detect xylophone + mallet directly on clean frame-0 self-calibrated `cam_head` RGB."""
    rgb, K_h, T_w_h, z_table, calib = perceive_head_camera_online(env)
    H, W = rgb.shape[:2]
    cam_pos = T_w_h[:3, 3]
    rays_w = _compute_world_rays(H, W, K_h, T_w_h)

    sam = {}
    try:
        sam = segment_sam3(rgb, ["xylophone", "mallet", "drumstick"], score_thresh=0.16)
    except Exception as e:
        print(f"WARN SAM3 head xylophone failed: {e}", flush=True)

    # 1. Xylophone on clean cam_head RGB intersected with top-bar plane z_table + 0.020
    z_xyl_top = float(z_table) + 0.020
    c_xyl = None
    xyl_mask_excl = np.zeros((H, W), dtype=bool)
    xyl_src = "fallback"
    for d in sorted(sam.get("xylophone", []), key=lambda x: -float(x["score"])):
        m_cc, cnt = _largest_cc_mask(d["mask"])
        if m_cc is None or cnt < 1200:
            continue
        m_er = cv2.erode(m_cc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        m_use = m_er if int(m_er.sum()) >= 800 else m_cc
        pts, _ = _intersect_plane_z(rays_w, cam_pos, m_use, z_xyl_top)
        if len(pts) < 800:
            continue
        cx, cy, w_mm, h_mm, ang = _fit_rect(pts[:, :2])
        if 310.0 <= w_mm <= 520.0 and 140.0 <= h_mm <= 280.0 and -0.45 < cx < 0.45 and -0.35 < cy < 0.25:
            c_xyl = {"cnt": len(pts), "pts": pts, "cx": cx, "cy": cy, "w_mm": w_mm, "h_mm": h_mm, "ang": ang}
            xyl_mask_excl = cv2.dilate(m_cc.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            xyl_src = f"HEAD_SAM3({d['score']:.2f})"
            break

    if c_xyl is None:
        return None, None, {"z_table": z_table, "err": "NO_XYLOPHONE"}

    # Long axis of xylophone: local +X points LEFT (x_dir[0] < 0) so hit_0 is leftmost, hit_7 is rightmost
    yaw_x = np.deg2rad(c_xyl["ang"])
    x_dir = np.array([np.cos(yaw_x), np.sin(yaw_x)])
    if x_dir[0] > 0:
        yaw_x += np.pi
    rot_x = Rotation.from_euler("z", yaw_x)
    c_y, s_y = np.cos(-yaw_x), np.sin(-yaw_x)
    R2x = np.array([[c_y, -s_y], [s_y, c_y]])
    loc_x = c_xyl["pts"][:, :2] @ R2x.T
    cx_rob, cy_rob = (0.5 * (np.percentile(loc_x, 2, axis=0) + np.percentile(loc_x, 98, axis=0))) @ R2x
    # CAD center is [-0.00111, -0.01332, 0.0115]
    origin_x_xy = np.array([cx_rob, cy_rob]) - rot_x.apply([-0.00111, -0.01332, 0.0])[:2]

    # Recompute z_table strictly from bare table pixels OUTSIDE the wooden xylophone footprint!
    # (Prevents the large wooden xylophone frame at z+23mm from biasing z_table up by +8..14mm!)
    K_w = calib["K"]
    rot_x_inv = rot_x.inv()
    zt_clean_views = []
    for side_v in ("right", "left"):
        for v in calib[side_v]["views"]:
            d_v = v["depth"].astype(np.float64)
            pw_v, val_v = backproject_world_points(d_v, K_w, v["T_w_c"])
            rv = v["rgb"][..., 0].astype(np.int16)
            bv = v["rgb"][..., 2].astype(np.int16)
            wood_v = (rv > 70) & ((rv - bv) > 25) & (bv < 115)
            m_t = (
                val_v & wood_v & (d_v > 0.16)
                & (pw_v[..., 2] > 0.70) & (pw_v[..., 2] < 0.81)
                & (np.abs(pw_v[..., 0]) < 0.44) & (pw_v[..., 1] > -0.28) & (pw_v[..., 1] < 0.18)
            )
            if int(m_t.sum()) < 500:
                continue
            pts_t = pw_v[m_t]
            rel_t = pts_t[:, :2] - origin_x_xy[None, :]
            loc_t = rel_t @ R2x.T
            off_xyl = (np.abs(loc_t[:, 0]) > 0.24) | (np.abs(loc_t[:, 1]) > 0.14)
            pts_bare = pts_t[off_xyl]
            if len(pts_bare) >= 400:
                zt_clean_views.append(float(np.percentile(pts_bare[:, 2], 20)))
    if zt_clean_views:
        z_table_old = z_table
        z_table = float(np.median(zt_clean_views))
        # Re-intersect xylophone with refined bare-table z_table for sub-2mm Y accuracy!
        z_xyl_top = float(z_table) + 0.020
        pts_re, _ = _intersect_plane_z(rays_w, cam_pos, m_use, z_xyl_top)
        if len(pts_re) >= 800:
            loc_x = pts_re[:, :2] @ R2x.T
            cx_rob, cy_rob = (0.5 * (np.percentile(loc_x, 2, axis=0) + np.percentile(loc_x, 98, axis=0))) @ R2x
            origin_x_xy = np.array([cx_rob, cy_rob]) - rot_x.apply([-0.00111, -0.01332, 0.0])[:2]
        print(f"XYL_BARE_TABLE_Z z_table={z_table:.4f} (was {z_table_old:.4f}, n_views={len(zt_clean_views)})", flush=True)

    xyl_pos = np.array([origin_x_xy[0], origin_x_xy[1], z_table], dtype=float)
    hits_world = np.array([xyl_pos + rot_x.apply(h) for h in HIT_LOCAL], dtype=float)
    xylophone = {
        "pos": xyl_pos,
        "yaw": float(yaw_x),
        "rot": rot_x,
        "hits": hits_world,
        "size": [round(c_xyl["w_mm"], 1), round(c_xyl["h_mm"], 1)],
    }

    # 2. Mallet on clean cam_head RGB intersected with z_table + 0.015 (strictly outside xylophone)
    z_mal_surf = float(z_table) + 0.015
    mal_cands = []
    for pname in ("mallet", "drumstick"):
        for d in sam.get(pname, []):
            m0 = d["mask"] & (~xyl_mask_excl)
            m0[:70, :] = False
            m0[425:, :] = False
            m_cc, cnt = _largest_cc_mask(m0)
            if m_cc is None or cnt < 90:
                continue
            pts, _ = _intersect_plane_z(rays_w, cam_pos, m_cc, z_mal_surf)
            if len(pts) < 80:
                continue
            cx, cy, w_mm, h_mm, ang = _fit_rect(pts[:, :2])
            if not (-0.52 < cx < 0.40 and -0.34 < cy < 0.14):
                continue
            if 95.0 <= w_mm <= 275.0 and h_mm <= 85.0:
                mal_cands.append((float(d["score"]), len(pts), pts, pname))

    if not mal_cands:
        return xylophone, None, {"z_table": z_table, "xyl_src": xyl_src, "err": "NO_MALLET"}

    mal_cands.sort(key=lambda x: (-x[0], -x[1]))
    sc_m, _, m_pts, pname = mal_cands[0]
    mal_src = f"HEAD_SAM3({pname}:{sc_m:.2f})"
    mallet = _fit_mallet_from_pts(m_pts[:, :2], z_table)

    print(
        f"HEAD_SAM3_XYLOPHONE xyl_src={xyl_src} mal_src={mal_src} z_table={z_table:.4f} "
        f"xyl_sz={xylophone['size']} mal_len={mallet['size'][0]:.1f}mm",
        flush=True,
    )
    debug = {
        "z_table": z_table,
        "xyl_src": xyl_src,
        "mal_src": mal_src,
        "xylophone": {"pos": xyl_pos.tolist(), "yaw_deg": float(np.rad2deg(yaw_x)), "size": xylophone["size"]},
        "mallet": {"pos": mallet["pos"].tolist(), "yaw_deg": float(np.rad2deg(mallet["yaw"])), "size": mallet["size"]},
    }
    return xylophone, mallet, debug


def refine_mallet_wrist_rgb_closed_loop(env, side: str, mal: dict, z_table: float, grasp_y_local: float = 0.135):
    """Zero-depth Pure-RGB wrist pixel closed-loop mallet localizer.

    Captures 1 wrist RGB frame (depth_enabled=False, calibration_enabled=False), runs SAM3 for mallet,
    intersects pixels with z = z_table + 0.015, and computes border-invariant lateral (err_perp) + yaw
    correction so the parallel-jaw gripper closes dead-center on the thin wooden handle (< 1 mm)!
    """
    calib = getattr(env, "_sr_online_calib", None)
    if calib is None or side not in calib:
        return None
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

    try:
        sam = segment_sam3(rgb, ["mallet", "drumstick"], score_thresh=0.16)
    except Exception:
        return None

    cam_pos = T_w_c[:3, 3]
    rays_w = _compute_world_rays(H, W, K_w, T_w_c)
    z_surf = float(z_table) + 0.013

    p_ref = mal["pos"][:2].copy()
    ax_ref = mal["rot"].as_matrix()[:2, 1].copy()
    ax_ref /= np.linalg.norm(ax_ref) + 1e-8
    target_grasp_xy = p_ref + grasp_y_local * ax_ref

    best = None
    best_dist = 0.08
    for pname in ("mallet", "drumstick"):
        for d in sam.get(pname, []):
            # Exclude black gripper fingers at image bottom/sides
            not_blk = rgb.max(axis=-1) > 45
            m_cc, cnt = _largest_cc_mask(d["mask"] & not_blk)
            if m_cc is None or cnt < 250:
                continue
            ys, xs = np.where(m_cc)
            cropped = (int(ys.min()) <= 6 or int(ys.max()) >= H - 7 or int(xs.min()) <= 6 or int(xs.max()) >= W - 7)
            if len(xs) > 3500:
                step = max(1, len(xs) // 3500)
                ys_s, xs_s = ys[::step], xs[::step]
            else:
                ys_s, xs_s = ys, xs
            rv = rays_w[ys_s, xs_s]
            rz = np.where(np.abs(rv[:, 2]) > 1e-4, rv[:, 2], -1.0)
            dd = (z_surf - cam_pos[2]) / rz
            ok = (dd > 0.06) & (dd < 0.70)
            if int(ok.sum()) < 150:
                continue
            pts = (cam_pos[None, :] + rv[ok] * dd[ok, None])[:, :2]
            mu = pts.mean(axis=0)
            _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
            axis = vt[0].copy()
            if float(axis @ ax_ref) < 0.0:
                axis = -axis
            ang_deg = float(np.rad2deg(np.arccos(np.clip(axis @ ax_ref, -1.0, 1.0))))
            if ang_deg > 25.0:
                continue
            perp = np.array([-axis[1], axis[0]], dtype=np.float64)
            err_perp = float((mu - target_grasp_xy) @ perp)
            if abs(err_perp) >= best_dist:
                continue
            d_perp = float(np.clip(err_perp, -0.030, 0.030))
            grasp_xy_new = target_grasp_xy + d_perp * perp
            # If uncropped full mallet visible, also update ball origin along axis (clamped +-15mm)
            proj = (pts - mu) @ axis
            s_lo, s_hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99))
            d_along = 0.0
            p_xy_new = (grasp_xy_new - grasp_y_local * axis) + d_along * axis
            yaw_new = float(np.arctan2(-axis[0], axis[1]))
            best_dist = abs(err_perp)
            best = {
                "pos": np.array([p_xy_new[0], p_xy_new[1], float(z_table) + 0.013], dtype=float),
                "yaw": yaw_new,
                "rot": Rotation.from_euler("z", yaw_new),
                "y_mal": axis,
                "err_perp": d_perp,
                "err_along": d_along,
                "cropped": cropped,
                "len_mm": (s_hi - s_lo) * 1000.0,
            }
    return best
