import sys
import cv2
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.da3_depth import infer_da3_depth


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
    """Robust XY center from bounding box + minEnclosingCircle average."""
    if len(pts_xy) < 10:
        return np.median(pts_xy, axis=0), 0.03
    # Trim 2% outliers per axis
    lo = np.percentile(pts_xy, 2, axis=0)
    hi = np.percentile(pts_xy, 98, axis=0)
    mid = 0.5 * (lo + hi)
    rad = 0.25 * ((hi[0] - lo[0]) + (hi[1] - lo[1]))
    return mid, float(rad)


def perceive_pour_scene(env, preview_dir=None):
    frames = capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=True)
    _resume_all_cameras(env)
    f = frames["head"]
    rgb = np.asarray(f["rgb"])[..., :3]
    rgb_cam = np.asarray(f["rgb"], dtype=np.uint8)
    depth = infer_da3_depth(rgb_cam)
    K = np.asarray(f["intrinsic"], dtype=np.float64)
    T_w_c = np.asarray(f["extrinsic"], dtype=np.float64)
    pts_w, valid = backproject_world_points(depth, K, T_w_c)

    ws_mask = valid & (pts_w[..., 0] > -0.48) & (pts_w[..., 0] < 0.48) & (pts_w[..., 1] > -0.28) & (pts_w[..., 1] < 0.16) & (pts_w[..., 2] > 0.70) & (pts_w[..., 2] < 0.80)
    z_table = float(np.median(pts_w[ws_mask][:, 2])) if np.any(ws_mask) else 0.765

    # 1. Pure yellow + low-height mask for cup (cup is only ~7.2cm tall -> strictly < z_table + 0.088)
    #    This prevents merging with nearby/occluding black robot grippers!
    R_ch = rgb[..., 0].astype(np.int16)
    G_ch = rgb[..., 1].astype(np.int16)
    B_ch = rgb[..., 2].astype(np.int16)
    yellow_mask = (R_ch > 120) & (G_ch > 100) & (B_ch < 105) & (((R_ch + G_ch) // 2 - B_ch) > 40)

    in_xy = valid & (pts_w[..., 0] > -0.48) & (pts_w[..., 0] < 0.48) & (pts_w[..., 1] > -0.24) & (pts_w[..., 1] < 0.16)
    cup_mask = in_xy & yellow_mask & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.088)
    n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(cup_mask.astype(np.uint8), connectivity=8)
    cup_cands = []
    for lbl in range(1, n_c):
        area = int(st_c[lbl, cv2.CC_STAT_AREA])
        if area < 50:
            continue
        pts = pts_w[lbl_c == lbl]
        cup_cands.append({"area": area, "pts": pts, "z_max": float(np.percentile(pts[:, 2], 98))})
    if not cup_cands:
        return None, None, {"z_table": z_table, "num_cands": 0, "err": "NO_YELLOW_CUP"}
    c_cup = max(cup_cands, key=lambda c: c["area"])

    # 2. Vase = largest non-yellow tall cluster (height > 10cm above table)
    vase_mask = in_xy & (~yellow_mask) & (pts_w[..., 2] > z_table + 0.015) & (pts_w[..., 2] < z_table + 0.19)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(vase_mask.astype(np.uint8), connectivity=8)
    cands = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 150:
            continue
        pts = pts_w[labels == lbl]
        z_max = float(np.percentile(pts[:, 2], 98))
        cands.append({"area": area, "pts": pts, "z_max": z_max})
    if not cands:
        return None, None, {"z_table": z_table, "num_cands": 0, "err": "NO_VASE"}
    tall = [c for c in cands if c["z_max"] > z_table + 0.10]
    c_vase = max(tall if tall else cands, key=lambda c: c["area"])

    # Vase mouth: top 18mm rim
    v_pts = c_vase["pts"]
    v_top = v_pts[v_pts[:, 2] > c_vase["z_max"] - 0.018]
    v_xy, v_rad = _fit_circle_center_xy(v_top[:, :2] if len(v_top) >= 20 else v_pts[:, :2])
    vase = {
        "pos": np.array([v_xy[0], v_xy[1], c_vase["z_max"]], dtype=float),
        "z_max": c_vase["z_max"],
        "rad": v_rad,
    }

    # Cup center: upper 45mm body
    u_pts = c_cup["pts"]
    u_top = u_pts[u_pts[:, 2] > c_cup["z_max"] - 0.045]
    u_xy, u_rad = _fit_circle_center_xy(u_top[:, :2] if len(u_top) >= 20 else u_pts[:, :2])
    cup = {
        "pos": np.array([u_xy[0], u_xy[1], z_table + 0.042], dtype=float),
        "z_max": c_cup["z_max"],
        "rad": u_rad,
    }

    debug = {
        "z_table": z_table,
        "num_cands": len(cands),
        "vase": {"pos": vase["pos"].tolist(), "rad_mm": round(v_rad * 1000, 1)},
        "cup": {"pos": cup["pos"].tolist(), "rad_mm": round(u_rad * 1000, 1)},
    }
    return vase, cup, debug


def refine_cup_xy_with_wrist(env, side: str, est_xy, z_table: float):
    """Use close-up wrist RGB-D at pre_pos to refine yellow cup XY to sub-mm accuracy before grasping."""
    cam_key = f"{side}_wrist"
    try:
        frames = capture_geometry(env, slot=0, cameras=[cam_key], depth_enabled=False, calibration_enabled=True)
        _resume_all_cameras(env)
        f = frames[cam_key]
        rgb = np.asarray(f["rgb"])[..., :3]
        rgb_cam = np.asarray(f["rgb"], dtype=np.uint8)
        depth = infer_da3_depth(rgb_cam)
        K = np.asarray(f["intrinsic"], dtype=np.float64)
        T_w_c = np.asarray(f["extrinsic"], dtype=np.float64)
        pts_w, valid = backproject_world_points(depth, K, T_w_c)

        R_ch = rgb[..., 0].astype(np.int16)
        G_ch = rgb[..., 1].astype(np.int16)
        B_ch = rgb[..., 2].astype(np.int16)
        yellow = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
        dx = pts_w[..., 0] - float(est_xy[0])
        dy = pts_w[..., 1] - float(est_xy[1])
        near = (dx * dx + dy * dy) < (0.09 * 0.09)
        mask = valid & yellow & near & (pts_w[..., 2] > z_table + 0.010) & (pts_w[..., 2] < z_table + 0.11)
        pts = pts_w[mask]
        if len(pts) < 100:
            print(f"WRIST_REFINE_SKIP side={side} pts={len(pts)}", flush=True)
            return np.asarray(est_xy, dtype=float)
        # Use upper-mid body points for stable center
        z_hi = float(np.percentile(pts[:, 2], 95))
        body = pts[pts[:, 2] > z_hi - 0.045]
        ref_xy, rad = _fit_circle_center_xy(body[:, :2] if len(body) >= 50 else pts[:, :2])
        shift = np.linalg.norm(ref_xy - np.asarray(est_xy, dtype=float))
        if shift > 0.045:
            print(f"WRIST_REFINE_CLAMP side={side} shift_mm={shift*1000:.1f}", flush=True)
            return np.asarray(est_xy, dtype=float)
        print(f"WRIST_REFINE_CUP side={side} est={[round(float(est_xy[0]),4), round(float(est_xy[1]),4)]} ref={[round(float(ref_xy[0]),4), round(float(ref_xy[1]),4)]} shift_mm={shift*1000:.1f} pts={len(pts)}", flush=True)
        return np.asarray(ref_xy, dtype=float)
    except Exception as e:
        print(f"WRIST_REFINE_ERR side={side} err={e}", flush=True)
        return np.asarray(est_xy, dtype=float)


def refine_vase_with_wrist(env, side: str, est_vase: dict, z_table: float):
    """Use 45-deg oblique overhead wrist RGB-D to refine vase rim XY and z_max."""
    cam_key = f"{side}_wrist"
    est_xy = np.asarray(est_vase["pos"][:2], dtype=float)
    est_zmax = float(est_vase["z_max"])
    try:
        frames = capture_geometry(env, slot=0, cameras=[cam_key], depth_enabled=False, calibration_enabled=True)
        _resume_all_cameras(env)
        f = frames[cam_key]
        rgb = np.asarray(f["rgb"])[..., :3]
        rgb_cam = np.asarray(f["rgb"], dtype=np.uint8)
        depth = infer_da3_depth(rgb_cam)
        K = np.asarray(f["intrinsic"], dtype=np.float64)
        T_w_c = np.asarray(f["extrinsic"], dtype=np.float64)
        pts_w, valid = backproject_world_points(depth, K, T_w_c)

        R_ch = rgb[..., 0].astype(np.int16)
        G_ch = rgb[..., 1].astype(np.int16)
        B_ch = rgb[..., 2].astype(np.int16)
        yellow = (R_ch > 115) & (G_ch > 95) & (B_ch < 110) & (((R_ch + G_ch) // 2 - B_ch) > 35)
        dx = pts_w[..., 0] - est_xy[0]
        dy = pts_w[..., 1] - est_xy[1]
        near = (dx * dx + dy * dy) < (0.11 * 0.11)
        mask = valid & (depth > 0.14) & (~yellow) & near & (pts_w[..., 2] > z_table + 0.04) & (pts_w[..., 2] < est_zmax + 0.035)
        pts = pts_w[mask]
        if len(pts) < 120:
            print(f"WRIST_REFINE_VASE_SKIP side={side} pts={len(pts)}", flush=True)
            return est_vase
        z_max = float(np.percentile(pts[:, 2], 99))
        rim = pts[pts[:, 2] > z_max - 0.035]
        ref_xy, rad = _fit_circle_center_xy(rim[:, :2] if len(rim) >= 50 else pts[:, :2])
        shift = float(np.linalg.norm(ref_xy - est_xy))
        if shift > 0.055 or abs(z_max - est_zmax) > 0.045:
            print(f"WRIST_REFINE_VASE_CLAMP side={side} shift_mm={shift*1000:.1f} dz_mm={(z_max-est_zmax)*1000:.1f}", flush=True)
            return est_vase
        out = dict(est_vase)
        out["pos"] = np.array([ref_xy[0], ref_xy[1], float(est_vase["pos"][2])], dtype=float)
        out["z_max"] = z_max
        print(f"WRIST_REFINE_VASE side={side} est={[round(float(est_xy[0]),4), round(float(est_xy[1]),4), round(est_zmax,4)]} ref={[round(float(ref_xy[0]),4), round(float(ref_xy[1]),4), round(z_max,4)]} shift_mm={shift*1000:.1f} pts={len(pts)}", flush=True)
        return out
    except Exception as e:
        print(f"WRIST_REFINE_VASE_ERR side={side} err={e}", flush=True)
        return est_vase
