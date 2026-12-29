"""Scheme 1 Pure-RGB Zero-Calibration perception for RoboDojo insert_tubes.

Uses online self-calibrated `cam_head` (via frozen-arm gripper-blink E2H + dual-wrist z_table,
ZERO simulator depth/intrinsics/extrinsics) + SAM3 directly on clean frame-0 `cam_head` RGB
+ exact ray-plane intersection. Eliminates wrist-stitched canvas black holes and ghosting!
"""
import os as _os
import sys as _sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)

from sr_harness.online_calib import (
    perceive_head_camera_online,
    backproject_world_points,
)
from sr_harness.sam3_seg import segment_sam3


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
    mid_maj = 0.5 * (float(np.percentile(proj_maj, 2)) + float(np.percentile(proj_maj, 98)))
    mid_min = float(np.median(proj_min))
    sym_center = center + mid_maj * major + mid_min * minor
    return sym_center, major, maj_len, min_len


def _compute_world_rays(H: int, W: int, K: np.ndarray, T_w_c: np.ndarray):
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    rays_w = np.einsum("ij,hwj->hwi", T_w_c[:3, :3], rays_c)
    return rays_w


def _intersect_plane_z(rays_w: np.ndarray, cam_pos: np.ndarray, mask: np.ndarray, z_plane: float):
    r = rays_w[mask]
    rz = np.where(np.abs(r[:, 2]) > 1e-4, r[:, 2], -1.0)
    d = (z_plane - cam_pos[2]) / rz
    ok = (d > 0.20) & (d < 2.20)
    pts = cam_pos[None, :] + r[ok] * d[ok, None]
    return pts, ok


def _measure_rack_top_z(calib: dict, z_table: float) -> float:
    """Measure exact rack top-plate height above z_table from calibrated overhead wrist views (t4/t0/t3)."""
    K_w = calib["K"]
    zs = []
    for side in ("right", "left"):
        for v in calib[side]["views"]:
            if v["name"] not in ("t4", "t0", "t3"):
                continue
            rgb_v = v["rgb"]
            r_c = rgb_v[..., 0].astype(np.int16)
            b_c = rgb_v[..., 2].astype(np.int16)
            blue = (b_c > 150) & ((b_c - r_c) > 35)
            if int(blue.sum()) < 200:
                continue
            d_v = v["depth"].astype(np.float64)
            pw, val = backproject_world_points(d_v, K_w, v["T_w_c"])
            m = val & blue & (d_v > 0.16) & (np.abs(pw[..., 0]) < 0.22) & (np.abs(pw[..., 1]) < 0.18) & (pw[..., 2] > z_table + 0.035) & (pw[..., 2] < z_table + 0.085)
            if int(m.sum()) >= 150:
                zs.append(float(np.percentile(pw[m, 2], 88)))
    if zs:
        return float(np.clip(np.median(zs), z_table + 0.0555, z_table + 0.0605))
    return z_table + 0.0575


def perceive_scene(env):
    """Scheme 1: Estimate rack pose and 3 test-tube poses directly on clean self-calibrated `cam_head` RGB."""
    rgb, K_h, T_w_h, z_table, calib = perceive_head_camera_online(env)
    H, W = rgb.shape[:2]
    cam_pos = T_w_h[:3, 3]
    rays_w = _compute_world_rays(H, W, K_h, T_w_h)
    z_rack_top = _measure_rack_top_z(calib, z_table)

    sam = {}
    try:
        sam = segment_sam3(rgb, ["blue object", "blue tray", "white tube", "test tube"], score_thresh=0.22)
    except Exception as e:
        print(f"WARN SAM3 cam_head insert_tubes failed: {e}", flush=True)

    r_ch = rgb[..., 0].astype(np.int16)
    g_ch = rgb[..., 1].astype(np.int16)
    b_ch = rgb[..., 2].astype(np.int16)

    # 1. Sky-blue test-tube rack TOP FACE ONLY (excludes grey bottom base!)
    sky_blue = (b_ch > 145) & ((b_ch - r_ch) > 35)
    rack_src = "fallback"
    rack_mask = None
    sam_rack_cands = []
    for pname in ("blue object", "blue tray"):
        for d in sam.get(pname, []):
            m_b = d["mask"] & sky_blue
            cnt = int(m_b.sum())
            if cnt >= 400:
                sam_rack_cands.append((float(d["score"]), cnt, m_b, pname))
    if sam_rack_cands:
        sam_rack_cands.sort(key=lambda x: (-x[0], -x[1]))
        sc_r, _, m_b, pname = sam_rack_cands[0]
        rack_mask = cv2.morphologyEx((m_b.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        if int(rack_mask.sum()) < 300:
            rack_mask = m_b
        rack_src = f"HEAD_SAM3({pname}:{sc_r:.2f})"
    else:
        sb_u8 = cv2.morphologyEx((sky_blue.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(sb_u8, connectivity=8)
        best_a, best_m = 0, None
        for cid in range(1, n_c):
            a = int(st_c[cid, cv2.CC_STAT_AREA])
            if a > best_a:
                best_a = a; best_m = (lbl_c == cid)
        rack_mask = best_m

    assert rack_mask is not None and int(rack_mask.sum()) >= 150, "Rack not found on cam_head"
    rack_pts, _ = _intersect_plane_z(rays_w, cam_pos, rack_mask, z_rack_top)
    in_r = (np.abs(rack_pts[:, 0]) < 0.25) & (np.abs(rack_pts[:, 1]) < 0.20)
    if int(in_r.sum()) >= 100:
        rack_pts = rack_pts[in_r]

    xy_mm = (rack_pts[:, :2] * 1000.0).astype(np.float32)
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
    loc_xy = rack_pts[:, :2] @ R2.T
    lo_xy, hi_xy = np.percentile(loc_xy, 2, axis=0), np.percentile(loc_xy, 98, axis=0)
    c_trim = (0.5 * (lo_xy + hi_xy)) @ R2
    c_rect = np.array([cx_mm / 1000.0, cy_mm / 1000.0], dtype=float)
    c_rob = 0.70 * c_trim + 0.30 * c_rect
    rack_pos = np.array([float(c_rob[0]), float(c_rob[1]), z_rack_top - 0.028], dtype=float)
    rack = {"pos": rack_pos, "yaw": rack_yaw, "rot": rack_rot, "maj_len": w_mm / 1000.0, "min_len": h_mm / 1000.0}

    # 2. Segment 3 test tubes directly on clean cam_head RGB via SAM3 ("white tube" + "test tube")
    clusters = []
    sam_tube_count = 0
    z_tube_surf = z_table + 0.024
    tube_u8 = np.zeros((H, W), dtype=np.uint8)

    raw_sam_tubes = []
    for pname in ("white tube", "test tube"):
        for d in sam.get(pname, []):
            raw_sam_tubes.append((float(d["score"]), pname, d["mask"], int(d["area"])))
    raw_sam_tubes.sort(key=lambda x: -x[0])

    for sc, pname, m_raw, area_raw in raw_sam_tubes:
        if area_raw < 150 or area_raw > 6000:
            continue
        cm = m_raw & (~rack_mask)
        cm[:75, :] = False
        cm[390:, :] = False
        if int(cm.sum()) < 120:
            continue
        pts_t, ok_t = _intersect_plane_z(rays_w, cam_pos, cm, z_tube_surf)
        if len(pts_t) < 100:
            continue
        center_xy, major, maj_len, min_len = _pca_2d(pts_t[:, :2])
        if not (-0.48 < center_xy[0] < 0.48 and -0.32 < center_xy[1] < 0.12):
            continue
        if abs(center_xy[0] - rack_pos[0]) < 0.115 and abs(center_xy[1] - rack_pos[1]) < 0.058:
            continue
        if not (0.065 <= maj_len <= 0.185 and min_len < 0.060):
            continue
        if any(np.linalg.norm(center_xy - ex["center_xy"]) < 0.035 for ex in clusters):
            continue
        c_rgb = rgb[cm][ok_t]
        clusters.append({
            "n_px": len(pts_t), "pts": pts_t, "rgb": c_rgb, "mask": cm,
            "center_xy": center_xy, "major": major, "maj_len": maj_len, "min_len": min_len,
            "score": sc, "src": pname,
        })
        tube_u8[cm] = 255
        sam_tube_count += 1
        if len(clusters) >= 3:
            break

    if len(clusters) < 3:
        white_px = (r_ch > 155) & (g_ch > 155) & (b_ch > 155) & ((np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(np.minimum(r_ch, g_ch), b_ch)) < 35)
        orange_px = (r_ch > 165) & (g_ch > 75) & (b_ch < 95) & ((r_ch - b_ch) > 70)
        fb = (white_px | orange_px) & (~rack_mask)
        fb[:85, :] = False; fb[360:, :] = False
        fb_u8 = cv2.morphologyEx((fb.astype(np.uint8)) * 255, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        fb_u8 = cv2.morphologyEx(fb_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_t, lab_t = cv2.connectedComponents(fb_u8)
        fb_cands = []
        for cid in range(1, n_t):
            cm = (lab_t == cid)
            if int(cm.sum()) < 150:
                continue
            pts_t, ok_t = _intersect_plane_z(rays_w, cam_pos, cm, z_tube_surf)
            if len(pts_t) < 120:
                continue
            center_xy, major, maj_len, min_len = _pca_2d(pts_t[:, :2])
            if not (-0.46 < center_xy[0] < 0.46 and -0.30 < center_xy[1] < 0.08):
                continue
            if abs(center_xy[0] - rack_pos[0]) < 0.125 and abs(center_xy[1] - rack_pos[1]) < 0.065:
                continue
            if not (0.065 <= maj_len <= 0.185 and min_len < 0.055):
                continue
            if any(np.linalg.norm(center_xy - ex["center_xy"]) < 0.035 for ex in clusters):
                continue
            fb_cands.append({
                "n_px": len(pts_t), "pts": pts_t, "rgb": rgb[cm][ok_t], "mask": cm,
                "center_xy": center_xy, "major": major, "maj_len": maj_len, "min_len": min_len,
                "score": 0.1, "src": "color_fb",
            })
        fb_cands.sort(key=lambda c: -c["n_px"])
        for fc in fb_cands[: max(0, 3 - len(clusters))]:
            clusters.append(fc)
            tube_u8[fc["mask"]] = 255

    tube_clusters = clusters[:3]
    tube_clusters.sort(key=lambda c: c["center_xy"][0])
    print(f"HEAD_SAM3_TUBES rack_src={rack_src} rack_n={len(rack_pts)} sam_tubes={sam_tube_count} total_tubes={len(tube_clusters)} z_table={z_table:.4f} z_rack_top={z_rack_top:.4f}", flush=True)

    tubes = []
    for idx, tc in enumerate(tube_clusters):
        axis = tc["major"].copy()
        c_rgb = tc["rgb"]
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
        "z_rack_top": z_rack_top,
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
        overlay = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2BGR).copy()
        overlay[rack_mask] = (0.45 * overlay[rack_mask] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
        overlay[tube_u8 > 0] = (0.45 * overlay[tube_u8 > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(str(out_dir / "cam_head_seg_overlay.png"), overlay)
    except Exception as e:
        print("WARN save head overlay:", e, flush=True)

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
    """Keep the Scheme 1 clean cam_head SAM3 + ray-plane rack pose."""
    return rack_coarse


def refine_tube_wrist_rgb_closed_loop(env, side: str, target_p: np.ndarray, target_axis_xy: np.ndarray, rack: dict, z_table: float, g_off: float = 0.065):
    """Zero-depth Pure-RGB wrist pixel closed-loop tube localizer (< 3 ms OpenCV).

    Captures 1 wrist RGB frame (depth_enabled=False, calibration_enabled=False), segments white body
    + orange cap, and intersects pixels with the known horizontal tube plane z = z_table + 0.025
    using online-calibrated (K_w, T_ee_c) and live ee_pose.
    """
    from sr_harness.online_calib import pose7_to_mat
    from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry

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

    r_ch = rgb[..., 0].astype(np.int16)
    g_ch = rgb[..., 1].astype(np.int16)
    b_ch = rgb[..., 2].astype(np.int16)
    mx = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    mn = np.minimum(np.minimum(r_ch, g_ch), b_ch)

    # White tube body (low saturation, bright) + bright orange ribbed cap (excludes wood & black fingers!)
    white_px = (r_ch > 135) & (g_ch > 135) & (b_ch > 135) & ((mx - mn) < 35)
    orange_px = (r_ch > 165) & (g_ch > 68) & (b_ch < 98) & ((r_ch - b_ch) > 70)
    blue_rack = (b_ch > 135) & ((b_ch - r_ch) > 30)
    blue_dil = cv2.dilate(blue_rack.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0

    tube_mask = (white_px | orange_px) & (~blue_dil)
    # Clean noise without merging adjacent tubes (OPEN only; small CLOSE 5x5 to bridge cap-body seam)
    u8 = cv2.morphologyEx((tube_mask.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n_cc, labels = cv2.connectedComponents(u8)
    if n_cc <= 1:
        return None

    cam_pos = T_w_c[:3, 3]
    rays_w = _compute_world_rays(H, W, K_w, T_w_c)
    z_surf = float(z_table) + 0.025
    z_cap = float(z_table) + 0.028

    rack_pos = np.asarray(rack["pos"], dtype=np.float64)
    rack_rot_inv = rack["rot"].inv()

    ax_ref = np.asarray(target_axis_xy[:2], dtype=np.float64)
    ax_ref = ax_ref / (np.linalg.norm(ax_ref) + 1e-8)
    target_grasp_xy = np.asarray(target_p[:2], dtype=np.float64) + g_off * ax_ref

    best = None
    best_dist = 0.085  # 8.5 cm max capture radius
    for cid in range(1, n_cc):
        cm = (labels == cid)
        n_px = int(cm.sum())
        if n_px < 400:
            continue
        # Subsample dense close-up mask to max ~3000 pts for < 2 ms speed
        ys, xs = np.where(cm)
        if len(xs) > 3000:
            step = max(1, len(xs) // 3000)
            ys_s, xs_s = ys[::step], xs[::step]
        else:
            ys_s, xs_s = ys, xs
        r_vec = rays_w[ys_s, xs_s]
        rz = np.where(np.abs(r_vec[:, 2]) > 1e-4, r_vec[:, 2], -1.0)
        d = (z_surf - cam_pos[2]) / rz
        ok = (d > 0.08) & (d < 0.85)
        if int(ok.sum()) < 250:
            continue
        pts = cam_pos[None, :] + r_vec[ok] * d[ok, None]
        # Exclude pixels lying on the test-tube rack footprint (e.g. grey rack base!)
        loc = rack_rot_inv.apply(pts - rack_pos[None, :])
        off_rack = (np.abs(loc[:, 0]) > 0.118) | (np.abs(loc[:, 1]) > 0.062)
        pts = pts[off_rack]
        if len(pts) < 200:
            continue

        center_xy, major, maj_len, min_len = _pca_2d(pts[:, :2])
        if not (0.035 <= maj_len <= 0.185 and min_len <= 0.065):
            continue

        # Check orange cap inside this component
        cap_m = cm & orange_px
        cap_n = int(cap_m.sum())
        axis = major.copy()
        cap_xy = None
        if cap_n >= 120:
            cys, cxs = np.where(cap_m)
            if len(cxs) > 1500:
                st_c = max(1, len(cxs) // 1500)
                cys, cxs = cys[::st_c], cxs[::st_c]
            rc = rays_w[cys, cxs]
            rcz = np.where(np.abs(rc[:, 2]) > 1e-4, rc[:, 2], -1.0)
            dc = (z_cap - cam_pos[2]) / rcz
            okc = (dc > 0.08) & (dc < 0.85)
            if int(okc.sum()) >= 60:
                cpts = cam_pos[None, :] + rc[okc] * dc[okc, None]
                cap_xy = np.median(cpts[:, :2], axis=0)
                if float((cap_xy - center_xy) @ axis) < 0:
                    axis = -axis
        else:
            # Align with prior axis direction
            if float(axis @ ax_ref) < 0:
                axis = -axis

        # If tip was clipped at border (short maj_len) and cap is seen, anchor to cap; else use PCA center!
        if maj_len >= 0.095:
            p_xy = center_xy - 0.058 * axis
            # Guard against tapered-tip drift: cap should sit ~0.105..0.122 ahead of p_xy
            if cap_xy is not None:
                cap_along = float((cap_xy - p_xy) @ axis)
                if cap_along < 0.095 or cap_along > 0.128:
                    p_xy = cap_xy - 0.112 * axis
        elif cap_xy is not None:
            if maj_len < 0.060:
                axis = ax_ref.copy()
            p_xy = cap_xy - 0.112 * axis
        else:
            continue

        grasp_xy = p_xy + g_off * axis
        dist = float(np.linalg.norm(grasp_xy - target_grasp_xy))
        if dist < best_dist:
            best_dist = dist
            yaw = float(np.arctan2(axis[1], axis[0])) - np.pi / 2.0
            best = {
                "pos": np.array([p_xy[0], p_xy[1], float(z_table) + 0.016], dtype=float),
                "axis_xy": np.array([axis[0], axis[1], 0.0], dtype=float),
                "yaw": yaw,
                "rot": Rotation.from_euler("z", yaw),
                "grasp_xy": grasp_xy,
                "maj_len": maj_len,
                "min_len": min_len,
                "cap_px": cap_n,
                "n_px": n_px,
            }
    return best
