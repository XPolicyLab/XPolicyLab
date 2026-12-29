import sys
import cv2
import numpy as np

import sys as _sys, os as _os
_sr_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../.."))
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import perceive_workspace_canvas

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
    # Make long axis along w
    if w < h:
        w, h = h, w
        ang += 90.0
    # Normalize angle to [-90, 90)
    while ang >= 90.0:
        ang -= 180.0
    while ang < -90.0:
        ang += 180.0
    return float(cx), float(cy), float(w * 1000.0), float(h * 1000.0), float(ang)


def perceive_xylophone_scene(env):
    rgb, pts_w, valid = perceive_workspace_canvas(env)

    # Table plane z_table
    ws_mask = valid & (pts_w[..., 0] > -0.45) & (pts_w[..., 0] < 0.45) & (pts_w[..., 1] > -0.30) & (pts_w[..., 1] < 0.25) & (pts_w[..., 2] > 0.70) & (pts_w[..., 2] < 0.80)
    z_table = float(np.percentile(pts_w[ws_mask, 2], 15))

    # Foreground objects above table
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
        cands.append({"cnt": cnt, "pts": p, "cx": cx, "cy": cy, "w_mm": w_mm, "h_mm": h_mm, "ang": ang})

    cands.sort(key=lambda c: c["cnt"], reverse=True)
    if len(cands) < 2:
        return None, None, {"z_table": z_table, "num_cands": len(cands)}

    # Largest cluster is xylophone (~420x212mm)
    c_xyl = cands[0]
    # Long axis of xylophone: local +X points LEFT (x_dir[0] < 0) so hit_0 is leftmost, hit_7 is rightmost!
    yaw_x = np.deg2rad(c_xyl["ang"])
    x_dir = np.array([np.cos(yaw_x), np.sin(yaw_x)])
    if x_dir[0] > 0:
        yaw_x += np.pi
    rot_x = Rotation.from_euler("z", yaw_x)
    # CAD center is [-0.0011, -0.0133, 0.0115]
    origin_x_xy = np.array([c_xyl["cx"], c_xyl["cy"]]) - rot_x.apply([-0.00111, -0.01332, 0.0])[:2]
    xyl_pos = np.array([origin_x_xy[0], origin_x_xy[1], z_table], dtype=float)
    hits_world = np.array([xyl_pos + rot_x.apply(h) for h in HIT_LOCAL], dtype=float)
    xylophone = {"pos": xyl_pos, "yaw": float(yaw_x), "rot": rot_x, "hits": hits_world, "size": [round(c_xyl["w_mm"], 1), round(c_xyl["h_mm"], 1)]}

    # Find mallet among remaining clusters: longest cluster (length ~160..240mm)
    mal_cands = [c for c in cands[1:] if c["cy"] < 0.05 and 110.0 <= c["w_mm"] <= 230.0 and c["h_mm"] <= 70.0]
    c_mal = max(mal_cands if mal_cands else cands[1:], key=lambda c: c["w_mm"])
    # Exact mallet localization:
    # 1) Beater ball is the ONLY part above z_table + 0.018 (~22x21mm) -> exact ball_xy!
    # 2) Furthest point in mallet cluster from ball_xy is the handle tip (y=+0.20) -> exact y_mal vector!
    m_pts = c_mal["pts"]
    # Robust PCA end-disambiguation: beater ball is the taller/wider end of the 200mm mallet (immune to mallet_stand height!)
    xy_m = m_pts[:, :2]
    mu_m = xy_m.mean(axis=0)
    _, _, vt_m = np.linalg.svd(xy_m - mu_m, full_matrices=False)
    v_ax = vt_m[0]
    proj = (xy_m - mu_m) @ v_ax
    s_lo, s_hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99))
    end_lo = m_pts[proj < s_lo + 0.032]
    end_hi = m_pts[proj > s_hi - 0.032]
    z_lo = float(np.percentile(end_lo[:, 2], 90)) if len(end_lo) >= 5 else 0.0
    z_hi = float(np.percentile(end_hi[:, 2], 90)) if len(end_hi) >= 5 else 0.0
    if z_hi > z_lo:
        # Ball is at s_hi -> y_mal (ball -> handle tip) points along -v_ax
        v_ax = -v_ax
        proj = -proj
        s_lo, s_hi = -s_hi, -s_lo
    # Now ball end is at s_lo, handle tip end is at s_hi, y_mal = v_ax
    ball_strip = m_pts[proj < s_lo + 0.030]
    if len(ball_strip) >= 10:
        ball_top = ball_strip[ball_strip[:, 2] >= np.percentile(ball_strip[:, 2], 50)]
        ball_xy = np.median(ball_top[:, :2], axis=0)
        # Snap longitudinal coordinate to 11mm inside ball outer tip (exact 22mm ball center)
        s_ball = s_lo + 0.011
        ball_xy = ball_xy + (s_ball - float((ball_xy - mu_m) @ v_ax)) * v_ax
        mal_z = float(np.percentile(ball_top[:, 2], 65)) - 0.008
    else:
        ball_xy = mu_m + (s_lo + 0.011) * v_ax
        mal_z = z_table + 0.018
    y_mal = v_ax / (np.linalg.norm(v_ax) + 1e-8)
    length_mm = float((s_hi - s_lo) * 1000.0)
    yaw_m = float(np.arctan2(-y_mal[0], y_mal[1]))
    rot_m = Rotation.from_euler("z", yaw_m)
    mal_z = float(z_table + 0.014)
    mal_pos = np.array([ball_xy[0], ball_xy[1], mal_z], dtype=float)
    mallet = {"pos": mal_pos, "yaw": yaw_m, "rot": rot_m, "size": [round(length_mm, 1), 26.0]}

    debug = {
        "z_table": z_table,
        "num_cands": len(cands),
        "xylophone": {"pos": xyl_pos.tolist(), "yaw_deg": float(np.rad2deg(yaw_x)), "size": xylophone["size"]},
        "mallet": {"pos": mal_pos.tolist(), "yaw_deg": float(np.rad2deg(yaw_m)), "size": mallet["size"]},
    }
    return xylophone, mallet, debug
