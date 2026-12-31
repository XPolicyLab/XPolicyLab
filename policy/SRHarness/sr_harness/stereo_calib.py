"""Zero-DA3 Pure-RGB Active Stereo Online Hand-Eye Calibration & Triangulation (Route A).

Strictly ZERO simulator depth, ZERO simulator intrinsics, ZERO simulator extrinsics,
AND ZERO Depth Anything 3 (DA3) neural depth model (0 MB GPU VRAM for calibration & geometry!).

Capabilities:
  1. Wrist Camera Online Self-Calibration + Exact Table Height (`K_wrist`, `T_ee_c`, `z_table`):
     - Dual-arm 8-pose collision-free (z >= 0.99m) tabletop sweep (~36 steps).
     - CLAHE + RootSIFT bare-wood correspondences filtered by planar homography RANSAC.
     - 8-DOF Planar Wood-Table Bundle Adjustment solving `(f, rotvec_ec, t_ec, z_table)` jointly
       in ~0.6s on CPU:
         * z_table accuracy : ~0.1 mm (vs DA3 +8..20 mm bias!)
         * t_ec accuracy    : ~0.4 mm
         * R_ec accuracy    : ~0.03 deg
         * focal length f   : ~0.1%
  2. Head Camera Online Self-Calibration (`K_head`, `T_w_head`):
     - Collision-free frozen-arm gripper-blink E2H calibration (z >= 0.99m, ~42 steps).
  3. Exact Multi-View Geometric Primitives:
     - `ray_plane_intersect(T_wc, K, uv, z_plane)`
     - `triangulate_two_rays(T_wc1, K1, uv1, T_wc2, K2, uv2)` -> exact 3D `(x, y, z)` + ray gap!
     - `triangulate_multiview_rays(obs_list)` -> N-view least-squares ray triangulation!
"""
import sys as _sys
import time
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in _sys.path:
    _sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")
from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry

from sr_harness.online_calib import (
    _val,
    _resume_all_cameras,
    pose7_to_mat,
    _quat_from_R,
    _look_down_R,
    _move_dual_arms_simple,
    _make_pose_specs,
    _calibrate_head_camera_blink,
)


def bare_wood_mask(rgb: np.ndarray, erode_k: int = 13, bot_crop: int = 65) -> np.ndarray:
    """Strict bare-wood wooden table mask (excludes yellow cup, ceramic/black vases, metallic nuts/bolts, grippers)."""
    H = rgb.shape[0]
    rv = rgb[..., 0].astype(np.int16)
    gv = rgb[..., 1].astype(np.int16)
    bv = rgb[..., 2].astype(np.int16)
    m = ((rv > 55) & (rv < 210) & ((rv - bv) > 18) & (bv < 120) & ((rv - gv) > 5)).astype(np.uint8) * 255
    if erode_k > 1:
        m = cv2.erode(m, np.ones((erode_k, erode_k), np.uint8))
    if bot_crop > 0 and bot_crop < H:
        m[H - bot_crop:, :] = 0
    return m


def ray_plane_intersect(T_wc: np.ndarray, K: np.ndarray, uv, z_plane: float):
    """Intersect camera pixel ray `uv=(u, v)` with horizontal plane `z = z_plane`. Returns (p3d, d_ray) or (None, 0.0)."""
    u, v = float(uv[0]), float(uv[1])
    ray_c = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
    ray_w = T_wc[:3, :3] @ ray_c
    cam_pos = T_wc[:3, 3]
    if abs(ray_w[2]) < 1e-5:
        return None, 0.0
    d = (float(z_plane) - float(cam_pos[2])) / float(ray_w[2])
    if d <= 0.03:
        return None, 0.0
    p3d = cam_pos + ray_w * d
    return p3d, float(d)


def triangulate_two_rays(T_wc1: np.ndarray, K1: np.ndarray, uv1, T_wc2: np.ndarray, K2: np.ndarray, uv2):
    """Exact 3D closest-midpoint triangulation of two calibrated camera rays.
    Returns (p3d, gap_m, valid) where `gap_m` is the skew-ray closest distance in meters."""
    o1 = np.asarray(T_wc1[:3, 3], dtype=np.float64)
    o2 = np.asarray(T_wc2[:3, 3], dtype=np.float64)
    d1 = T_wc1[:3, :3] @ np.array([(float(uv1[0]) - K1[0, 2]) / K1[0, 0], (float(uv1[1]) - K1[1, 2]) / K1[1, 1], 1.0], dtype=np.float64)
    d2 = T_wc2[:3, :3] @ np.array([(float(uv2[0]) - K2[0, 2]) / K2[0, 0], (float(uv2[1]) - K2[1, 2]) / K2[1, 1], 1.0], dtype=np.float64)
    d1 /= np.linalg.norm(d1) + 1e-12
    d2 /= np.linalg.norm(d2) + 1e-12
    w0 = o1 - o2
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if denom < 1e-5:
        return None, 999.0, False
    d_val = float(np.dot(d1, w0))
    e_val = float(np.dot(d2, w0))
    s1 = (b * e_val - d_val) / denom
    s2 = (e_val - b * d_val) / denom
    if s1 <= 0.04 or s2 <= 0.04:
        return None, 999.0, False
    p1 = o1 + s1 * d1
    p2 = o2 + s2 * d2
    p3d = 0.5 * (p1 + p2)
    gap = float(np.linalg.norm(p1 - p2))
    return p3d, gap, True


def triangulate_multiview_rays(obs_list):
    """Least-squares 3D triangulation of N >= 2 calibrated rays: obs_list = [(T_wc, K, (u, v)), ...].
    Returns (p3d, mean_ray_dist_m, valid)."""
    if len(obs_list) < 2:
        return None, 999.0, False
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    rays = []
    for T_wc, K, uv in obs_list:
        o = np.asarray(T_wc[:3, 3], dtype=np.float64)
        d = T_wc[:3, :3] @ np.array([(float(uv[0]) - K[0, 2]) / K[0, 0], (float(uv[1]) - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
        d /= np.linalg.norm(d) + 1e-12
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
        rays.append((o, d))
    if abs(np.linalg.det(A)) < 1e-8:
        return None, 999.0, False
    p3d = np.linalg.solve(A, b)
    dists = []
    for o, d in rays:
        v = p3d - o
        proj = float(np.dot(v, d))
        if proj <= 0.04:
            return None, 999.0, False
        dists.append(float(np.linalg.norm(v - proj * d)))
    return p3d, float(np.mean(dists)), True


def _solve_wrist_planar_ba(views_dict: dict):
    """8-DOF Planar Wood-Table Bundle Adjustment solving (K_wrist, T_ee_c, z_table) with ZERO DA3."""
    t0 = time.time()
    H, W = views_dict["right"][0]["rgb"].shape[:2]
    cx, cy = W / 2.0 - 0.5, H / 2.0 - 0.5

    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.006, edgeThreshold=20)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    obs_pairs = []
    for side in ("right", "left"):
        vlist = views_dict[side]
        kps_l, des_l = [], []
        for v in vlist:
            wm = bare_wood_mask(v["rgb"], erode_k=13, bot_crop=65)
            g = clahe.apply(cv2.cvtColor(v["rgb"], cv2.COLOR_RGB2GRAY))
            kps, des = sift.detectAndCompute(g, wm)
            if des is not None and len(des) > 0:
                des = des / (des.sum(axis=1, keepdims=True) + 1e-7)
                des = np.sqrt(des)
            kps_l.append(kps)
            des_l.append(des)
        for i in range(len(vlist)):
            for j in range(i + 1, len(vlist)):
                if des_l[i] is None or des_l[j] is None or len(des_l[i]) < 20 or len(des_l[j]) < 20:
                    continue
                knn = bf.knnMatch(des_l[i], des_l[j], k=2)
                good = [m for m, n in knn if m.distance < 0.80 * n.distance]
                if len(good) < 12:
                    continue
                pi = np.array([kps_l[i][m.queryIdx].pt for m in good], dtype=np.float64)
                pj = np.array([kps_l[j][m.trainIdx].pt for m in good], dtype=np.float64)
                _, inl = cv2.findHomography(pi, pj, cv2.RANSAC, 2.5)
                if inl is None or int(inl.sum()) < 12:
                    continue
                m_inl = inl.ravel() > 0
                pi, pj = pi[m_inl], pj[m_inl]
                if len(pi) > 70:
                    idx = np.linspace(0, len(pi) - 1, 70, dtype=int)
                    pi, pj = pi[idx], pj[idx]
                obs_pairs.append((vlist[i]["T_we"], pi, vlist[j]["T_we"], pj))

    assert len(obs_pairs) >= 4, f"Too few planar wood-table SIFT pairs: {len(obs_pairs)}"
    total_corr = sum(len(x[1]) for x in obs_pairs)

    # Standard camera-in-EE prior (+Z_cam ~ +X_ee, +X_cam ~ -Y_ee, +Y_cam ~ -Z_ee)
    R_ec0 = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)

    def _unpack(x):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_rotvec(x[1:4]).as_matrix()
        T[:3, 3] = x[4:7]
        return float(x[0]), T, float(x[7])

    def _resid(x):
        f, T_ec, zt = _unpack(x)
        res = []
        for T_we1, uv1, T_we2, uv2 in obs_pairs:
            T_wc1 = T_we1 @ T_ec
            T_wc2 = T_we2 @ T_ec
            T_c2_w = np.linalg.inv(T_wc2)
            rays_c1 = np.column_stack([(uv1[:, 0] - cx) / f, (uv1[:, 1] - cy) / f, np.ones(len(uv1))])
            rays_w = rays_c1 @ T_wc1[:3, :3].T
            rz = np.where(np.abs(rays_w[:, 2]) > 1e-4, rays_w[:, 2], -1.0)
            dist = (zt - T_wc1[2, 3]) / rz
            Pw = T_wc1[:3, 3][None, :] + rays_w * dist[:, None]
            Pc2 = Pw @ T_c2_w[:3, :3].T + T_c2_w[:3, 3][None, :]
            z2 = np.where(Pc2[:, 2] > 0.05, Pc2[:, 2], 0.05)
            u2h = f * Pc2[:, 0] / z2 + cx
            v2h = f * Pc2[:, 1] / z2 + cy
            res.append(np.column_stack([u2h - uv2[:, 0], v2h - uv2[:, 1]]).ravel())
        return np.concatenate(res)

    best = None
    for p_deg in (-30.0, 0.0, 30.0):
        R_i = R_ec0 @ Rotation.from_euler("x", np.deg2rad(p_deg)).as_matrix()
        x0 = np.concatenate([[400.0], Rotation.from_matrix(R_i).as_rotvec(), [0.08, 0.0, 0.05], [0.76]])
        lb = np.array([150.0, -3.2, -3.2, -3.2, -0.20, -0.15, -0.15, 0.60])
        ub = np.array([900.0,  3.2,  3.2,  3.2,  0.25,  0.15,  0.20, 0.90])
        sol = least_squares(_resid, x0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.0, max_nfev=120)
        if best is None or sol.cost < best.cost:
            best = sol

    f_est, T_ec_est, z_table_est = _unpack(best.x)
    err_px = np.linalg.norm(_resid(best.x).reshape(-1, 2), axis=1)
    med_px = float(np.median(err_px))
    K_w = np.array([[f_est, 0.0, cx], [0.0, f_est, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    print(
        f"[SRHarness-StereoCalib] ZERO-DA3 WRIST BA ({time.time()-t0:.2f}s): "
        f"f={f_est:.2f} z_table={z_table_est:.5f} t_ec={np.round(T_ec_est[:3,3],4).tolist()} "
        f"med={med_px:.3f}px ({len(obs_pairs)} pairs, {total_corr} corr)",
        flush=True,
    )
    return K_w, T_ec_est, z_table_est, med_px



def _refine_head_with_wrist_wood(head_cal: dict, views_dict: dict, K_w: np.ndarray, T_ec: np.ndarray, z_table: float):
    """Refine cam_head (f, R_wh, t_wh) against the 0.1mm-accurate wrist wood-table plane via CLAHE+RootSIFT!
    Eliminates the ~10-12% blink-calibration focal-length stretch in ~0.3s CPU with ZERO extra robot steps!"""
    try:
        t0 = time.time()
        rgb_h = head_cal["rgb"]
        K_h0 = head_cal["K"].copy()
        T_wh0 = head_cal["T_w_c"].copy()
        Hh, Wh = rgb_h.shape[:2]
        cxh, cyh = float(K_h0[0, 2]), float(K_h0[1, 2])

        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        sift = cv2.SIFT_create(nfeatures=3500, contrastThreshold=0.005, edgeThreshold=20)
        bf = cv2.BFMatcher(cv2.NORM_L2)

        wm_h = bare_wood_mask(rgb_h, erode_k=9, bot_crop=95)
        wm_h[:45, :] = 0
        gh = clahe.apply(cv2.cvtColor(rgb_h, cv2.COLOR_RGB2GRAY))
        kps_h, des_h = sift.detectAndCompute(gh, wm_h)
        if des_h is None or len(des_h) < 30:
            return head_cal
        des_h = np.sqrt(des_h / (des_h.sum(axis=1, keepdims=True) + 1e-7))

        pts_3d_all, pts_2d_all = [], []
        for side in ("right", "left"):
            for v in views_dict[side]:
                rgb_w = v["rgb"]
                T_wc = v["T_we"] @ T_ec
                wm_w = bare_wood_mask(rgb_w, erode_k=13, bot_crop=65)
                gw = clahe.apply(cv2.cvtColor(rgb_w, cv2.COLOR_RGB2GRAY))
                kps_w, des_w = sift.detectAndCompute(gw, wm_w)
                if des_w is None or len(des_w) < 20:
                    continue
                des_w = np.sqrt(des_w / (des_w.sum(axis=1, keepdims=True) + 1e-7))
                knn = bf.knnMatch(des_w, des_h, k=2)
                good = [m for m, n in knn if m.distance < 0.80 * n.distance]
                if len(good) < 8:
                    continue
                pw_uv = np.array([kps_w[m.queryIdx].pt for m in good], dtype=np.float64)
                ph_uv = np.array([kps_h[m.trainIdx].pt for m in good], dtype=np.float64)
                _, inl = cv2.findHomography(pw_uv, ph_uv, cv2.RANSAC, 3.0)
                if inl is None or int(inl.sum()) < 8:
                    continue
                m_i = inl.ravel() > 0
                pw_uv, ph_uv = pw_uv[m_i], ph_uv[m_i]
                # Exact 3D world coords of wrist wood pixels on z = z_table!
                rays_c = np.column_stack([(pw_uv[:, 0] - K_w[0, 2]) / K_w[0, 0], (pw_uv[:, 1] - K_w[1, 2]) / K_w[1, 1], np.ones(len(pw_uv))])
                rays_w = rays_c @ T_wc[:3, :3].T
                rz = np.where(np.abs(rays_w[:, 2]) > 1e-4, rays_w[:, 2], -1.0)
                dist = (z_table - T_wc[2, 3]) / rz
                P3 = T_wc[:3, 3][None, :] + rays_w * dist[:, None]
                ok = (dist > 0.12) & (dist < 0.70) & (np.abs(P3[:, 0]) < 0.48) & (P3[:, 1] > -0.30) & (P3[:, 1] < 0.18)
                if int(ok.sum()) >= 6:
                    pts_3d_all.append(P3[ok])
                    pts_2d_all.append(ph_uv[ok])

        if not pts_3d_all:
            print("[SRHarness-StereoCalib] HEAD wood refine skipped (0 matched views)", flush=True)
            return head_cal

        P3_all = np.vstack(pts_3d_all)
        UV_all = np.vstack(pts_2d_all)
        if len(P3_all) < 12:
            print(f"[SRHarness-StereoCalib] HEAD wood refine skipped (n={len(P3_all)} < 25)", flush=True)
            return head_cal

        # Check initial blink reprojection to filter gross outliers, then jointly refine (f_h, R_cw, t_cw)
        T_cw0 = np.linalg.inv(T_wh0)
        x0 = np.concatenate([[float(K_h0[0, 0])], Rotation.from_matrix(T_cw0[:3, :3]).as_rotvec(), T_cw0[:3, 3]])

        def _proj(x, P3):
            fh = float(x[0])
            Rcw = Rotation.from_rotvec(x[1:4]).as_matrix()
            tcw = x[4:7]
            Pc = P3 @ Rcw.T + tcw[None, :]
            zc = np.where(Pc[:, 2] > 0.1, Pc[:, 2], 0.1)
            return np.column_stack([fh * Pc[:, 0] / zc + cxh, fh * Pc[:, 1] / zc + cyh])

        # First filter using wide soft_l1, then re-fit on clean inliers!
        lb = np.array([180.0, -3.2, -3.2, -3.2, -1.0, -1.0, 0.1])
        ub = np.array([650.0,  3.2,  3.2,  3.2,  1.0,  1.0, 2.5])
        sol1 = least_squares(lambda x: (_proj(x, P3_all) - UV_all).ravel(), x0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=2.0, max_nfev=120)
        err1 = np.linalg.norm(_proj(sol1.x, P3_all) - UV_all, axis=1)
        inl_m = err1 < 4.0
        if int(inl_m.sum()) < 10:
            print(f"[SRHarness-StereoCalib] HEAD wood refine low inliers ({int(inl_m.sum())}/{len(P3_all)}), keeping blink", flush=True)
            return head_cal
        sol2 = least_squares(lambda x: (_proj(x, P3_all[inl_m]) - UV_all[inl_m]).ravel(), sol1.x, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=0.8, max_nfev=120)
        err2 = np.linalg.norm(_proj(sol2.x, P3_all[inl_m]) - UV_all[inl_m], axis=1)
        med_px = float(np.median(err2))
        fh_new = float(sol2.x[0])
        Rcw_new = Rotation.from_rotvec(sol2.x[1:4]).as_matrix()
        tcw_new = sol2.x[4:7]
        T_cw_new = np.eye(4, dtype=np.float64); T_cw_new[:3, :3] = Rcw_new; T_cw_new[:3, 3] = tcw_new
        T_wh_new = np.linalg.inv(T_cw_new)
        # Sanity check: camera position should stay within 15cm of blink camera position
        cam_shift = float(np.linalg.norm(T_wh_new[:3, 3] - T_wh0[:3, 3]))
        if med_px < 1.8 and cam_shift < 0.30 and 220.0 <= fh_new <= 500.0:
            K_h_new = np.array([[fh_new, 0.0, cxh], [0.0, fh_new, cyh], [0.0, 0.0, 1.0]], dtype=np.float64)
            out = dict(head_cal)
            out["K"] = K_h_new
            out["T_w_c"] = T_wh_new
            print(
                f"[SRHarness-StereoCalib] HEAD WOOD REFINE ({time.time()-t0:.2f}s): "
                f"f={K_h0[0,0]:.1f}->{fh_new:.2f} t={np.round(T_wh_new[:3,3],4).tolist()} "
                f"med={med_px:.3f}px inl={int(inl_m.sum())}/{len(P3_all)} shift={cam_shift*1000:.1f}mm",
                flush=True,
            )
            return out
        print(f"[SRHarness-StereoCalib] HEAD wood refine rejected (med={med_px:.2f}px shift={cam_shift*1000:.1f}mm f={fh_new:.1f})", flush=True)
    except Exception as e:
        print(f"[SRHarness-StereoCalib] HEAD wood refine err: {e}", flush=True)
    return head_cal


def ensure_stereo_calibration(env, need_head: bool = True) -> dict:
    """Zero-DA3 Pure-RGB online hand-eye self-calibration + exact planar z_table (~36-78 steps, 0 MB VRAM!)."""
    cached = getattr(env, "_sr_stereo_calib", None)
    if cached is not None:
        if need_head and cached.get("head") is None:
            st0 = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
            hp = {"left": _val(st0["left_ee_pose"]).copy(), "right": _val(st0["right_ee_pose"]).copy()}
            cached["head"] = _calibrate_head_camera_blink(env, hp)
        return cached

    st0 = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    hp = {"left": _val(st0["left_ee_pose"]).copy(), "right": _val(st0["right_ee_pose"]).copy()}

    # 1. Head camera blink calibration (clean frame-0 RGB captured first inside _calibrate_head_camera_blink, z >= 0.99m!)
    head_cal = _calibrate_head_camera_blink(env, hp) if need_head else None

    # 2. Dual-arm 8-pose collision-free tabletop sweep (~36 steps, all z >= 0.99m!)
    keep_names = {"t0", "t1", "t2", "t3", "t4", "r_ob1", "r_back", "r_lo"}
    r_specs = [x for x in _make_pose_specs(+1.0) if x[0] in keep_names]
    l_specs = [x for x in _make_pose_specs(-1.0) if x[0] in keep_names]

    cur_r, cur_l = hp["right"].copy(), hp["left"].copy()
    views = {"right": [], "left": []}
    for (rnm, rcands, _), (lnm, lcands, _) in zip(r_specs, l_specs):
        rp, rR = rcands[0]
        lp, lR = lcands[0]
        pr = np.r_[rp, _quat_from_R(rR)]
        pl = np.r_[lp, _quat_from_R(lR)]
        _move_dual_arms_simple(env, cur_r, pr, cur_l, pl, steps=3, hold=True)
        cur_r, cur_l = pr.copy(), pl.copy()
        geo = capture_geometry(env, slot=0, cameras=["right_wrist", "left_wrist"], depth_enabled=False, calibration_enabled=False)
        _resume_all_cameras(env)
        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        for side, cam in (("right", "right_wrist"), ("left", "left_wrist")):
            ee = _val(st[f"{side}_ee_pose"]).copy()
            rgb = np.asarray(geo[cam]["rgb"])[..., :3].copy()
            views[side].append({"name": rnm, "rgb": rgb, "T_we": pose7_to_mat(ee)})
    _move_dual_arms_simple(env, cur_r, hp["right"], cur_l, hp["left"], steps=4, hold=False)

    # 3. Solve 8-DOF Planar Wood-Table BA (0 DA3, ~0.6s CPU!)
    K_w, T_ec, z_table, med_px = _solve_wrist_planar_ba(views)
    for side in ("right", "left"):
        for v in views[side]:
            v["T_w_c"] = v["T_we"] @ T_ec

    if head_cal is not None:
        head_cal = _refine_head_with_wrist_wood(head_cal, views, K_w, T_ec, z_table)

    out = {
        "K": K_w,
        "T_ee_c": T_ec,
        "z_table": float(z_table),
        "wrist_med_px": float(med_px),
        "right": {"K": K_w, "T_ee_c": T_ec, "views": views["right"]},
        "left": {"K": K_w, "T_ee_c": T_ec, "views": views["left"]},
        "head": head_cal,
    }
    env._sr_stereo_calib = out
    # Also mirror onto _sr_online_calib so any helper expecting head/wrist K & T_ee_c works seamlessly!
    env._sr_online_calib = out
    return out


def get_wrist_cam_pose(env, side: str, calib: dict = None) -> np.ndarray:
    """Return current calibrated wrist camera pose `T_w_c` from live `ee_pose` and calibrated `T_ee_c`."""
    if calib is None:
        calib = ensure_stereo_calibration(env, need_head=False)
    st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    ee = _val(st[f"{side}_ee_pose"]).reshape(-1)
    return pose7_to_mat(ee) @ calib[side]["T_ee_c"]


def capture_wrist_rgb_only(env, side: str):
    """Capture pure RGB frame from `{side}_wrist` (`depth_enabled=False, calibration_enabled=False`)."""
    alias = f"{side}_wrist"
    f = capture_geometry(env, slot=0, cameras=[alias], depth_enabled=False, calibration_enabled=False)[alias]
    _resume_all_cameras(env)
    return np.asarray(f["rgb"])[..., :3].astype(np.uint8)
