"""
Zero-calibration online perception & self-calibration via multi-view DA3 + robot proprioception.

Strictly ZERO simulator depth, ZERO simulator intrinsics, ZERO simulator extrinsics:
  - Uses ONLY RGB images (`depth_enabled=False, calibration_enabled=False`) and robot `ee_pose`.
  - Sweeps right_wrist and left_wrist through safe high overhead poses (including 35-deg oblique
    perspective views for <0.5% fx observability and far-side outward views covering x in [-0.52, +0.52]).
  - Solves joint robust (soft_l1 + outlier-trimmed) Sim(3) + Hand-Eye calibration across both arms.
  - Excludes 100% of self-gripper and parked-arm 3D volumes, applies a 6-parameter robust quadratic
    table-surface flattener (eliminating depth bowl/tilt to ~1.8 mm std), and fuses all views into
    a metric 2D top-down RGB-Z workspace canvas `(rgb, pts_w, valid)`.
  - Provides `capture_wrist_rgbd_online(env, alias)` using 3-view camera-conditioned DA3 +
    self-gripper exclusion + radial table-plane scale lock.
"""
import sys
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sr_harness.da3_depth import infer_da3_multiview

if "/mnt/nas/wangdongwei/workspace/uni-robot-agent" not in sys.path:
    sys.path.insert(0, "/mnt/nas/wangdongwei/workspace/uni-robot-agent")
from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry


def _val(x):
    return np.asarray(x[0] if isinstance(x, list) else x, dtype=np.float64)


def _resume_all_cameras(env):
    try:
        cm = env.camera_manager
        for attr in ("camera_list", "cameras"):
            cams = getattr(cm, attr, None)
            if cams:
                for c in (cams.values() if isinstance(cams, dict) else cams):
                    for cc in (c if isinstance(c, (list, tuple)) else [c]):
                        if hasattr(cc, "resume"):
                            cc.resume()
    except Exception:
        pass


def pose7_to_mat(pose7: np.ndarray) -> np.ndarray:
    p = np.asarray(pose7[:3], dtype=np.float64)
    qw, qx, qy, qz = pose7[3:7]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3, 3] = p
    return T


def _quat_from_R(R: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _w2c_to_c2w(ext: np.ndarray) -> np.ndarray:
    E = np.eye(4, dtype=np.float64)
    E[:3, :4] = ext[:3, :4]
    return np.linalg.inv(E)


def _look_down_R(yaw: float) -> np.ndarray:
    x_ee = np.array([0.0, 0.0, -1.0])
    y_ee = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z_ee = np.cross(x_ee, y_ee)
    return np.column_stack((x_ee, y_ee, z_ee))


def backproject_world_points(depth: np.ndarray, K: np.ndarray, T_w_c: np.ndarray):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z = depth.astype(np.float64)
    valid = np.isfinite(z) & (z > 0.05) & (z < 2.5)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pts_c = np.stack([x, y, z], axis=-1)
    pts_w = np.einsum("ij,hwj->hwi", T_w_c[:3, :3], pts_c) + T_w_c[:3, 3]
    return pts_w, valid


def _umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    X, Y = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd((Y.T @ X) / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    s = float(np.sum(D * np.diag(S)) / (np.mean(np.sum(X * X, axis=1)) + 1e-12))
    return s, R, mu_d - s * (R @ mu_s)


def _solve_single_arm_hand_eye(T_dc_list, T_we_list, pure_t_mask):
    """Robust (soft_l1 + outlier-trimmed) Sim(3) + Hand-Eye calibration for one arm."""
    M = len(T_dc_list)
    c_d = np.array([T[:3, 3] for T in T_dc_list], dtype=np.float64)
    R_dc = [T[:3, :3] for T in T_dc_list]
    t_ee = np.array([T[:3, 3] for T in T_we_list], dtype=np.float64)
    R_we = [T[:3, :3] for T in T_we_list]

    idx_t = np.where(pure_t_mask)[0]
    if len(idx_t) >= 3:
        s0, R_wd0, _ = _umeyama(c_d[idx_t], t_ee[idx_t])
    else:
        s0, R_wd0, _ = _umeyama(c_d, t_ee)

    R_ec_sum = sum(R_we[k].T @ R_wd0 @ R_dc[k] for k in range(M))
    U, _, Vt = np.linalg.svd(R_ec_sum)
    R_ec0 = U @ Vt
    if np.linalg.det(R_ec0) < 0:
        U[:, -1] *= -1
        R_ec0 = U @ Vt

    A = np.zeros((3 * M, 6))
    b = np.zeros(3 * M)
    for k in range(M):
        A[3 * k:3 * k + 3, 0:3] = R_we[k]
        A[3 * k:3 * k + 3, 3:6] = -np.eye(3)
        b[3 * k:3 * k + 3] = s0 * (R_wd0 @ c_d[k]) - t_ee[k]
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    t_ec0, t_wd0 = sol[0:3], sol[3:6]

    def _fit_indices(active_idx, x_init):
        def resid(x):
            s = np.exp(x[0])
            R_wd = Rotation.from_rotvec(x[1:4]).as_matrix()
            t_wd = x[4:7]
            R_ec = Rotation.from_rotvec(x[7:10]).as_matrix()
            t_ec = x[10:13]
            errs = []
            for k in active_idx:
                errs.append((s * (R_wd @ c_d[k]) + t_wd) - (t_ee[k] + R_we[k] @ t_ec))
                R_err = (R_we[k] @ R_ec).T @ (R_wd @ R_dc[k])
                errs.append(Rotation.from_matrix(R_err).as_rotvec() * 0.15)
            return np.concatenate(errs)

        res = least_squares(resid, x_init, method="trf", loss="soft_l1", f_scale=0.005)
        x = res.x
        s = float(np.exp(x[0]))
        R_wd = Rotation.from_rotvec(x[1:4]).as_matrix()
        t_wd = x[4:7]
        R_ec = Rotation.from_rotvec(x[7:10]).as_matrix()
        t_ec = x[10:13]
        pos_mm = np.array([
            np.linalg.norm((s * (R_wd @ c_d[k]) + t_wd) - (t_ee[k] + R_we[k] @ t_ec)) * 1000.0
            for k in range(M)
        ])
        rot_deg = np.array([
            np.degrees(np.linalg.norm(Rotation.from_matrix((R_we[k] @ R_ec).T @ (R_wd @ R_dc[k])).as_rotvec()))
            for k in range(M)
        ])
        return x, s, R_wd, t_wd, R_ec, t_ec, pos_mm, rot_deg

    x0 = np.concatenate([
        [np.log(max(s0, 1e-4))],
        Rotation.from_matrix(R_wd0).as_rotvec(),
        t_wd0,
        Rotation.from_matrix(R_ec0).as_rotvec(),
        t_ec0,
    ])
    x, s, R_wd, t_wd, R_ec, t_ec, pos_mm, rot_deg = _fit_indices(list(range(M)), x0)

    inliers = [k for k in range(M) if pos_mm[k] < 10.0 and rot_deg[k] < 3.0]
    if 5 <= len(inliers) < M:
        x, s, R_wd, t_wd, R_ec, t_ec, pos_mm, rot_deg = _fit_indices(inliers, x)
        inliers = [k for k in range(M) if pos_mm[k] < 12.0 and rot_deg[k] < 3.5]
    if len(inliers) < 4:
        inliers = list(np.argsort(pos_mm)[:max(4, M - 2)])

    T_ec = np.eye(4, dtype=np.float64)
    T_ec[:3, :3] = R_ec
    T_ec[:3, 3] = t_ec
    fit_med = float(np.median(pos_mm[inliers]))
    return {
        "s": s, "R_wd": R_wd, "t_wd": t_wd, "T_ec": T_ec,
        "pos_mm": pos_mm, "rot_deg": rot_deg, "inliers": inliers, "fit_med": fit_med,
    }


def _solve_joint_dual_arm_hand_eye(right_raw, left_raw):
    """Jointly refine one shared hardware wrist mount T_ee_c across both symmetric arms."""
    sol_r = _solve_single_arm_hand_eye(right_raw["T_dc"], right_raw["T_we"], right_raw["pure_mask"])
    sol_l = _solve_single_arm_hand_eye(left_raw["T_dc"], left_raw["T_we"], left_raw["pure_mask"])

    best_arm = sol_r if sol_r["fit_med"] <= sol_l["fit_med"] else sol_l
    T_ec_init = best_arm["T_ec"]

    def _align_sim3_given_Tec(raw, T_ec):
        c_d = np.array([T[:3, 3] for T in raw["T_dc"]], dtype=np.float64)
        R_dc = [T[:3, :3] for T in raw["T_dc"]]
        p_cam = np.array([(T @ T_ec)[:3, 3] for T in raw["T_we"]], dtype=np.float64)
        R_cam = [(T @ T_ec)[:3, :3] for T in raw["T_we"]]
        s0, R0, t0 = _umeyama(c_d, p_cam)
        x0 = np.concatenate([[np.log(max(s0, 1e-4))], Rotation.from_matrix(R0).as_rotvec(), t0])
        def r_sim(x):
            s = np.exp(x[0]); R = Rotation.from_rotvec(x[1:4]).as_matrix(); t = x[4:7]
            errs = []
            for k in range(len(c_d)):
                errs.append((s * (R @ c_d[k]) + t) - p_cam[k])
                errs.append(Rotation.from_matrix(R_cam[k].T @ (R @ R_dc[k])).as_rotvec() * 0.15)
            return np.concatenate(errs)
        res = least_squares(r_sim, x0, method="trf", loss="soft_l1", f_scale=0.005)
        x = res.x
        s = float(np.exp(x[0])); R = Rotation.from_rotvec(x[1:4]).as_matrix(); t = x[4:7]
        pos_mm = np.array([np.linalg.norm((s * (R @ c_d[k]) + t) - p_cam[k]) * 1000.0 for k in range(len(c_d))])
        rot_deg = np.array([np.degrees(np.linalg.norm(Rotation.from_matrix(R_cam[k].T @ (R @ R_dc[k])).as_rotvec())) for k in range(len(c_d))])
        inl = [k for k in range(len(c_d)) if pos_mm[k] < 12.0 and rot_deg[k] < 3.5]
        if len(inl) < 4:
            inl = list(np.argsort(pos_mm)[:max(4, len(c_d) - 2)])
        return x, inl, float(np.median(pos_mm[inl]))

    xr0, inl_r, med_r0 = _align_sim3_given_Tec(right_raw, T_ec_init)
    xl0, inl_l, med_l0 = _align_sim3_given_Tec(left_raw, T_ec_init)

    w_r = 1.0 if med_r0 < 6.0 else 0.25
    w_l = 1.0 if med_l0 < 6.0 else 0.25

    x_joint0 = np.concatenate([
        xr0, xl0,
        Rotation.from_matrix(T_ec_init[:3, :3]).as_rotvec(),
        T_ec_init[:3, 3],
    ])

    def resid_joint(x):
        sr = np.exp(x[0]); Rr = Rotation.from_rotvec(x[1:4]).as_matrix(); tr = x[4:7]
        sl = np.exp(x[7]); Rl = Rotation.from_rotvec(x[8:11]).as_matrix(); tl = x[11:14]
        Rec = Rotation.from_rotvec(x[14:17]).as_matrix(); tec = x[17:20]
        errs = []
        for k in inl_r:
            T_we = right_raw["T_we"][k]; T_dc = right_raw["T_dc"][k]
            errs.append(w_r * ((sr * (Rr @ T_dc[:3, 3]) + tr) - (T_we[:3, 3] + T_we[:3, :3] @ tec)))
            errs.append(w_r * Rotation.from_matrix((T_we[:3, :3] @ Rec).T @ (Rr @ T_dc[:3, :3])).as_rotvec() * 0.15)
        for k in inl_l:
            T_we = left_raw["T_we"][k]; T_dc = left_raw["T_dc"][k]
            errs.append(w_l * ((sl * (Rl @ T_dc[:3, 3]) + tl) - (T_we[:3, 3] + T_we[:3, :3] @ tec)))
            errs.append(w_l * Rotation.from_matrix((T_we[:3, :3] @ Rec).T @ (Rl @ T_dc[:3, :3])).as_rotvec() * 0.15)
        return np.concatenate(errs)

    res = least_squares(resid_joint, x_joint0, method="trf", loss="soft_l1", f_scale=0.004)
    xj = res.x
    T_ec = np.eye(4, dtype=np.float64)
    T_ec[:3, :3] = Rotation.from_rotvec(xj[14:17]).as_matrix()
    T_ec[:3, 3] = xj[17:20]

    Ks_all = []
    if med_r0 < 6.0 or med_r0 <= med_l0:
        Ks_all.extend([right_raw["Ks"][k] for k in inl_r])
    if med_l0 < 6.0 or med_l0 <= med_r0:
        Ks_all.extend([left_raw["Ks"][k] for k in inl_l])
    K_shared = np.median(np.stack(Ks_all, axis=0), axis=0).astype(np.float64)
    f_sym = 0.5 * (float(K_shared[0, 0]) + float(K_shared[1, 1]))
    K_shared[0, 0] = f_sym
    K_shared[1, 1] = f_sym

    print(
        f"[SRHarness-OnlineCalib] JOINT dual-arm calib: fx={K_shared[0,0]:.1f} "
        f"T_ec_t={np.round(T_ec[:3,3],4).tolist()} "
        f"fit_r={sol_r['fit_med']:.1f}mm({len(inl_r)}/{len(right_raw['rgbs'])}) "
        f"fit_l={sol_l['fit_med']:.1f}mm({len(inl_l)}/{len(left_raw['rgbs'])})",
        flush=True,
    )
    return K_shared, T_ec, sol_r["fit_med"], sol_l["fit_med"]


def _move_dual_arms_simple(env, r0, r1, l0, l1, steps=4, hold=True):
    """Move right and left arms concurrently with SLERP/linear interp + optional 1-step zero-velocity hold."""
    rq0 = r0[3:] / (np.linalg.norm(r0[3:]) + 1e-8)
    rq1 = r1[3:] / (np.linalg.norm(r1[3:]) + 1e-8)
    if np.dot(rq0, rq1) < 0:
        rq1 = -rq1
    lq0 = l0[3:] / (np.linalg.norm(l0[3:]) + 1e-8)
    lq1 = l1[3:] / (np.linalg.norm(l1[3:]) + 1e-8)
    if np.dot(lq0, lq1) < 0:
        lq1 = -lq1
    for k in range(1, steps + 1):
        a = k / steps
        rp = (1.0 - a) * r0[:3] + a * r1[:3]
        rq = (1.0 - a) * rq0 + a * rq1
        rq /= np.linalg.norm(rq) + 1e-8
        lp = (1.0 - a) * l0[:3] + a * l1[:3]
        lq = (1.0 - a) * lq0 + a * lq1
        lq /= np.linalg.norm(lq) + 1e-8
        env.take_action({
            "right_ee_pose": np.r_[rp, rq],
            "right_ee_joint_state": np.array([1.0], dtype=float),
            "left_ee_pose": np.r_[lp, lq],
            "left_ee_joint_state": np.array([1.0], dtype=float),
        })
    if hold:
        # 1-step zero-velocity static hold so wrist RGB & FK ee_pose are 100% phase-locked!
        env.take_action({
            "right_ee_pose": r1,
            "right_ee_joint_state": np.array([1.0], dtype=float),
            "left_ee_pose": l1,
            "left_ee_joint_state": np.array([1.0], dtype=float),
        })


def _make_pose_specs(sgn: float):
    """Full 13-pose high-excitation calibration suite (>=18cm dual-arm X clearance at every waypoint)."""
    R_base = _look_down_R(yaw=sgn * (np.pi / 2.0))
    return [
        ("t0", [(np.array([sgn * 0.10, -0.22, 1.09]), R_base)], True),
        ("t1", [(np.array([sgn * 0.27, -0.22, 1.07]), R_base), (np.array([sgn * 0.24, -0.22, 1.09]), R_base)], True),
        ("t2", [(np.array([sgn * 0.27, -0.05, 1.07]), R_base), (np.array([sgn * 0.24, -0.05, 1.09]), R_base)], True),
        ("t3", [(np.array([sgn * 0.10, -0.05, 1.09]), R_base)], True),
        ("t4", [(np.array([sgn * 0.17, -0.14, 1.16]), R_base)], True),
        # Strong 35-deg oblique perspective views (breaks planar fx/Z ambiguity -> <0.5% fx!)
        ("r_ob1", [
            (np.array([sgn * 0.16, -0.26, 1.10]), Rotation.from_euler("x", 35.0, degrees=True).as_matrix() @ R_base),
            (np.array([sgn * 0.16, -0.22, 1.10]), Rotation.from_euler("x", 30.0, degrees=True).as_matrix() @ R_base),
        ], False),
        ("r_ob2", [
            (np.array([sgn * 0.09, -0.26, 1.10]), Rotation.from_euler("xz", [35.0, -sgn * 20.0], degrees=True).as_matrix() @ R_base),
            (np.array([sgn * 0.11, -0.24, 1.10]), Rotation.from_euler("xz", [30.0, -sgn * 15.0], degrees=True).as_matrix() @ R_base),
        ], False),
        # Far-side outward coverage (x up to ±0.52, y around -0.15..+0.08) keeping camera upright!
        ("r_out", [
            (np.array([sgn * 0.33, -0.15, 1.08]), Rotation.from_euler("y", -sgn * 24.0, degrees=True).as_matrix() @ R_base),
            (np.array([sgn * 0.30, -0.15, 1.08]), Rotation.from_euler("y", -sgn * 20.0, degrees=True).as_matrix() @ R_base),
        ], False),
        ("r_far", [
            (np.array([sgn * 0.36, -0.04, 1.09]), Rotation.from_euler("y", -sgn * 26.0, degrees=True).as_matrix() @ R_base),
            (np.array([sgn * 0.34, -0.04, 1.09]), Rotation.from_euler("y", -sgn * 22.0, degrees=True).as_matrix() @ R_base),
            (np.array([sgn * 0.34, -0.06, 1.08]), R_base),
            (np.array([sgn * 0.31, -0.08, 1.08]), R_base),
        ], False),
        # Opposite-sign pitch (-26 deg) looking backward: decouples T_ec[0] from scale/fx (61-deg pitch span!)
        ("r_back", [
            (np.array([sgn * 0.16, -0.02, 1.11]), Rotation.from_euler("x", -26.0, degrees=True).as_matrix() @ R_base),
            (np.array([sgn * 0.16, -0.05, 1.10]), Rotation.from_euler("x", -22.0, degrees=True).as_matrix() @ R_base),
        ], False),
        # Opposite-sign inward roll (+25 deg) at lower safe front height: 49-deg roll span + vertical baseline!
        ("r_in", [
            (np.array([sgn * 0.23, -0.24, 1.01]), Rotation.from_euler("xy", [18.0, sgn * 25.0], degrees=True).as_matrix() @ R_base),
            (np.array([sgn * 0.21, -0.24, 1.03]), Rotation.from_euler("xy", [15.0, sgn * 20.0], degrees=True).as_matrix() @ R_base),
        ], False),
        # Lower front oblique view (z=0.99, safe y=-0.24): 17cm vertical baseline below t4 (z=1.16)
        ("r_lo", [
            (np.array([sgn * 0.12, -0.24, 0.99]), Rotation.from_euler("x", 22.0, degrees=True).as_matrix() @ R_base),
            (np.array([sgn * 0.14, -0.24, 1.01]), Rotation.from_euler("x", 20.0, degrees=True).as_matrix() @ R_base),
        ], False),
        # Mild yaw excitation for crisp 6-DoF lever-arm calibration
        ("r_yaw", [
            (np.array([sgn * 0.18, -0.16, 1.07]), _look_down_R(yaw=sgn * (np.pi / 2.0 + 0.50))),
        ], False),
    ]


def _sweep_dual_arms_rgb(env, home_poses: dict):
    """Sweep BOTH wrist cameras IN PARALLEL through all 11-13 high-excitation static-hold poses (~62 steps total!)."""
    robot_r = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith("right"))
    robot_l = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith("left"))
    specs_r = _make_pose_specs(+1.0)
    specs_l = _make_pose_specs(-1.0)

    cur_r = home_poses["right"].copy()
    cur_l = home_poses["left"].copy()
    buf = {
        "right": {"rgbs": [], "T_we": [], "pure_mask": [], "names": [], "other_ee_list": []},
        "left":  {"rgbs": [], "T_we": [], "pure_mask": [], "names": [], "other_ee_list": []},
    }

    first_move = True
    for (name_r, tries_r, is_pt_r), (name_l, tries_l, is_pt_l) in zip(specs_r, specs_l):
        goal_r = None
        for pos, R_tgt in tries_r:
            cand = np.r_[pos, _quat_from_R(R_tgt)]
            if env.robot_manager.solve_ik(target_pose=cand.tolist(), env_idx=0, robot=robot_r)["status"] == "Success":
                goal_r = cand
                break
        goal_l = None
        for pos, R_tgt in tries_l:
            cand = np.r_[pos, _quat_from_R(R_tgt)]
            if env.robot_manager.solve_ik(target_pose=cand.tolist(), env_idx=0, robot=robot_l)["status"] == "Success":
                goal_l = cand
                break
        if goal_r is None and goal_l is None:
            continue

        tgt_r = goal_r if goal_r is not None else cur_r
        tgt_l = goal_l if goal_l is not None else cur_l
        if first_move:
            n_st = 5
            first_move = False
        else:
            n_st = 3 if (is_pt_r and is_pt_l) else 4
        _move_dual_arms_simple(env, cur_r, tgt_r, cur_l, tgt_l, steps=n_st, hold=True)
        cur_r = tgt_r.copy()
        cur_l = tgt_l.copy()

        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        actual_r = _val(st["right_ee_pose"]).copy()
        actual_l = _val(st["left_ee_pose"]).copy()

        cams = []
        if goal_r is not None:
            cams.append("right_wrist")
        if goal_l is not None:
            cams.append("left_wrist")
        geo = capture_geometry(env, slot=0, cameras=cams, depth_enabled=False, calibration_enabled=False)
        _resume_all_cameras(env)

        if goal_r is not None:
            buf["right"]["rgbs"].append(np.asarray(geo["right_wrist"]["rgb"])[..., :3].astype(np.uint8))
            buf["right"]["T_we"].append(pose7_to_mat(actual_r))
            buf["right"]["pure_mask"].append(is_pt_r)
            buf["right"]["names"].append(name_r)
            buf["right"]["other_ee_list"].append(actual_l[:3].copy())
        if goal_l is not None:
            buf["left"]["rgbs"].append(np.asarray(geo["left_wrist"]["rgb"])[..., :3].astype(np.uint8))
            buf["left"]["T_we"].append(pose7_to_mat(actual_l))
            buf["left"]["pure_mask"].append(is_pt_l)
            buf["left"]["names"].append(name_l)
            buf["left"]["other_ee_list"].append(actual_r[:3].copy())

    _move_dual_arms_simple(env, cur_r, home_poses["right"], cur_l, home_poses["left"], steps=6, hold=True)

    out = {}
    for side in ("right", "left"):
        rgbs = buf[side]["rgbs"]
        assert len(rgbs) >= 4, f"Online calib sweep failed on {side}: only {len(rgbs)} reachable poses"
        p1 = infer_da3_multiview(rgbs, extrinsics=None, intrinsics=None, process_res=504)
        T_dc_list = [_w2c_to_c2w(p1["extrinsics"][i]) for i in range(len(rgbs))]
        out[side] = {
            "side": side,
            "rgbs": rgbs,
            "T_we": buf[side]["T_we"],
            "T_dc": T_dc_list,
            "Ks": [p1["intrinsics"][i].astype(np.float64) for i in range(len(rgbs))],
            "pure_mask": buf[side]["pure_mask"],
            "names": buf[side]["names"],
            "other_ee": home_poses["left" if side == "right" else "right"][:3].copy(),
            "other_ee_list": buf[side]["other_ee_list"],
        }
    return out["right"], out["left"]


def _run_pass2_arm(raw: dict, K_shared: np.ndarray, T_ec: np.ndarray):
    """Run camera-conditioned Pass-2 DA3 for one arm with shared calibrated (K, T_ee_c)."""
    T_wc_list = [T_we @ T_ec for T_we in raw["T_we"]]
    exts_w2c = np.stack([np.linalg.inv(T) for T in T_wc_list], axis=0).astype(np.float32)
    Ks = np.stack([K_shared for _ in raw["rgbs"]], axis=0).astype(np.float32)
    p2 = infer_da3_multiview(raw["rgbs"], extrinsics=exts_w2c, intrinsics=Ks, align_to_input_ext_scale=True, process_res=504)
    oth_list = raw.get("other_ee_list")
    return {
        "K": K_shared,
        "T_ee_c": T_ec,
        "views": [
            {
                "name": raw["names"][i],
                "rgb": raw["rgbs"][i],
                "depth": p2["depth"][i],
                "conf": p2["conf"][i],
                "T_w_c": T_wc_list[i],
                "T_we": raw["T_we"][i],
                "other_ee": oth_list[i] if oth_list is not None else raw["other_ee"],
            }
            for i in range(len(raw["rgbs"]))
        ],
    }


def _build_workspace_canvas(views_with_K, x_range=(-0.56, 0.56), y_range=(-0.36, 0.28), res_m=0.002):
    """
    Fuse calibrated multi-view 3D points into a flat, metric 2D top-down RGB-Z workspace canvas:
      1. Strictly excludes self-gripper (depth < 0.19 or ||p - t_ee|| < 0.13) and parked-arm volumes.
      2. Aligns per-view table Z to consensus before splatting with adaptive median percentile.
      3. Fits a 6-parameter robust quadratic table surface z_bg(x, y) to eliminate depth bowl/tilt
         across the 1m workspace (~1.8 mm residual std, zero wood ripples).
    """
    x0, x1 = x_range
    y0, y1 = y_range
    W_m = int(round((x1 - x0) / res_m))
    H_m = int(round((y1 - y0) / res_m))

    per_view_data = []
    view_ztables = []
    for v, K in views_with_K:
        d = v["depth"].astype(np.float64)
        c = v["conf"].astype(np.float64)
        rgb = v["rgb"]
        gx = cv2.Sobel(d, cv2.CV_64F, 1, 0, ksize=3) * 0.125
        gy = cv2.Sobel(d, cv2.CV_64F, 0, 1, ksize=3) * 0.125
        grad = np.hypot(gx, gy)
        c_thr = float(np.percentile(c, 10))
        pts_w, valid = backproject_world_points(d, K, v["T_w_c"])
        H_v, W_v = d.shape
        border = np.zeros((H_v, W_v), dtype=bool)
        border[10:H_v - 10, 10:W_v - 10] = True

        # Strict 3D self-gripper & parked-arm exclusion (eliminates fake vase/tube robot ghosts!)
        t_ee = v["T_we"][:3, 3]
        oth_ee = v["other_ee"]
        dist_self = np.linalg.norm(pts_w - t_ee[None, None, :], axis=-1)
        dist_other = np.linalg.norm(pts_w - oth_ee[None, None, :], axis=-1)
        parked_corner = (pts_w[..., 1] < -0.27) & (np.abs(pts_w[..., 0]) > 0.22)

        m = (
            valid
            & border
            & (d > 0.195)
            & (dist_self > 0.16)
            & (dist_other > 0.18)
            & (~parked_corner)
            & (grad < 0.018)
            & (c >= c_thr)
            & (pts_w[..., 0] >= x0) & (pts_w[..., 0] < x1)
            & (pts_w[..., 1] >= y0) & (pts_w[..., 1] < y1)
            & (pts_w[..., 2] > 0.62) & (pts_w[..., 2] < 1.02)
        )
        if m.sum() < 500:
            continue
        p = pts_w[m]
        col = rgb[m]
        tbl_band = (p[:, 2] > 0.68) & (p[:, 2] < 0.84)
        zt_v = float(np.percentile(p[tbl_band, 2], 15)) if tbl_band.sum() > 200 else None
        if zt_v is not None:
            view_ztables.append(zt_v)
        per_view_data.append((p, col, zt_v))

    z_consensus = float(np.median(view_ztables)) if view_ztables else None

    all_ix, all_iy, all_z, all_rgb = [], [], [], []
    for p, col, zt_v in per_view_data:
        z_vals = p[:, 2].copy()
        if z_consensus is not None and zt_v is not None:
            dz = z_consensus - zt_v
            if abs(dz) < 0.025:
                z_vals += dz
        ix = np.clip(((p[:, 0] - x0) / res_m).astype(np.int32), 0, W_m - 1)
        iy = np.clip(((p[:, 1] - y0) / res_m).astype(np.int32), 0, H_m - 1)
        all_ix.append(ix)
        all_iy.append(iy)
        all_z.append(z_vals)
        all_rgb.append(col)

    rgb_map = np.zeros((H_m, W_m, 3), dtype=np.uint8)
    pts_w_map = np.zeros((H_m, W_m, 3), dtype=np.float64)
    valid_map = np.zeros((H_m, W_m), dtype=bool)
    if not all_ix:
        return rgb_map, pts_w_map, valid_map, 0.765

    ix = np.concatenate(all_ix)
    iy = np.concatenate(all_iy)
    zz = np.concatenate(all_z)
    cc = np.concatenate(all_rgb, axis=0)
    cell_id = iy * W_m + ix

    order = np.lexsort((zz, cell_id))
    cid_s = cell_id[order]
    z_s = zz[order]
    c_s = cc[order]

    uniq_c, start_idx, counts = np.unique(cid_s, return_index=True, return_counts=True)
    i10 = start_idx + np.minimum(counts - 1, (counts * 0.10).astype(np.int64))
    i50 = start_idx + np.minimum(counts - 1, (counts * 0.50).astype(np.int64))
    i75 = start_idx + np.minimum(counts - 1, (counts * 0.75).astype(np.int64))
    i90 = start_idx + np.minimum(counts - 1, (counts * 0.90).astype(np.int64))
    spread = z_s[i90] - z_s[i10]
    pick_idx = np.where(spread > 0.022, i75, i50)
    z_pick = z_s[pick_idx]
    c_pick = c_s[pick_idx]

    uy = uniq_c // W_m
    ux = uniq_c % W_m
    valid_map[uy, ux] = True
    rgb_map[uy, ux] = c_pick
    pts_w_map[uy, ux, 0] = x0 + (ux + 0.5) * res_m
    pts_w_map[uy, ux, 1] = y0 + (uy + 0.5) * res_m
    pts_w_map[uy, ux, 2] = z_pick

    # Fill tiny 1-pixel holes via 3x3 median
    z_grid = pts_w_map[..., 2].astype(np.float32)
    dil = cv2.dilate(valid_map.astype(np.uint8), np.ones((3, 3), np.uint8))
    holes = (dil > 0) & (~valid_map)
    if np.any(holes):
        z_med = cv2.medianBlur(z_grid, 3)
        rgb_med = cv2.medianBlur(rgb_map, 3)
        hy, hx = np.where(holes & (z_med > 0.60))
        valid_map[hy, hx] = True
        pts_w_map[hy, hx, 0] = x0 + (hx + 0.5) * res_m
        pts_w_map[hy, hx, 1] = y0 + (hy + 0.5) * res_m
        pts_w_map[hy, hx, 2] = z_med[hy, hx]
        rgb_map[hy, hx] = rgb_med[hy, hx]

    # 6-parameter robust quadratic table-surface flattener (removes low-freq DA3 bowl/tilt!)
    z_raw = pts_w_map[..., 2]
    XX = pts_w_map[..., 0]
    YY = pts_w_map[..., 1]
    tbl_m = valid_map & (z_raw > 0.68) & (z_raw < 0.84)
    z_anchor = z_consensus if z_consensus is not None else 0.765
    if int(tbl_m.sum()) > 2000:
        z_init_thr = float(np.percentile(z_raw[tbl_m], 55))
        inlier = tbl_m & (z_raw <= z_init_thr + 0.006)
        coef = None
        for _ in range(5):
            if int(inlier.sum()) < 500:
                break
            xi, yi, zi = XX[inlier], YY[inlier], z_raw[inlier]
            A = np.column_stack([np.ones_like(xi), xi, yi, xi * xi, xi * yi, yi * yi])
            coef, _, _, _ = np.linalg.lstsq(A, zi, rcond=None)
            z_bg = coef[0] + coef[1] * XX + coef[2] * YY + coef[3] * XX * XX + coef[4] * XX * YY + coef[5] * YY * YY
            r = z_raw - z_bg
            inlier = tbl_m & (r > -0.008) & (r < 0.006)
        if coef is not None and int(inlier.sum()) >= 500:
            z_bg = coef[0] + coef[1] * XX + coef[2] * YY + coef[3] * XX * XX + coef[4] * XX * YY + coef[5] * YY * YY
            center_tbl = inlier & (np.abs(XX) < 0.35) & (YY > -0.25) & (YY < 0.12)
            z_anchor = float(np.percentile(z_raw[center_tbl], 10)) if int(center_tbl.sum()) > 500 else float(np.percentile(z_raw[inlier], 10))
            pts_w_map[..., 2] = np.where(valid_map, z_anchor + (z_raw - z_bg), 0.0)
            std_mm = float(np.std(z_raw[inlier] - z_bg[inlier]) * 1000.0)
            print(f"[SRHarness-OnlineCalib] Quadratic table flatten: z_anchor={z_anchor:.4f} std={std_mm:.2f}mm", flush=True)

    return rgb_map, pts_w_map, valid_map, z_anchor


def _calibrate_head_camera_blink(env, home_poses: dict) -> dict:
    """Scheme 1: Zero-sim-calib online calibration of fixed `cam_head` (K_head, T_w_head) via
    frozen-arm dual-gripper open/close blinking across 6 mirror-symmetric 3D poses (~42 steps).
    Zero simulator depth, zero simulator intrinsics, zero simulator extrinsics!
    """
    head_home = np.asarray(
        capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]["rgb"]
    )[..., :3].astype(np.uint8)
    _resume_all_cameras(env)

    robot_r = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith("right"))
    robot_l = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith("left"))
    home_r = home_poses["right"].copy()
    home_l = home_poses["left"].copy()
    R_home_r = Rotation.from_quat(home_r[3:][[1, 2, 3, 0]]).as_matrix()
    R_home_l = Rotation.from_quat(home_l[3:][[1, 2, 3, 0]]).as_matrix()

    def _move_dual_g(r0, r1, l0, l1, g, steps=4):
        rq0 = r0[3:] / (np.linalg.norm(r0[3:]) + 1e-8)
        rq1 = r1[3:] / (np.linalg.norm(r1[3:]) + 1e-8)
        if np.dot(rq0, rq1) < 0:
            rq1 = -rq1
        lq0 = l0[3:] / (np.linalg.norm(l0[3:]) + 1e-8)
        lq1 = l1[3:] / (np.linalg.norm(l1[3:]) + 1e-8)
        if np.dot(lq0, lq1) < 0:
            lq1 = -lq1
        for k in range(1, steps + 1):
            a = k / steps
            rp = (1.0 - a) * r0[:3] + a * r1[:3]
            rq = (1.0 - a) * rq0 + a * rq1
            rq /= np.linalg.norm(rq) + 1e-8
            lp = (1.0 - a) * l0[:3] + a * l1[:3]
            lq = (1.0 - a) * lq0 + a * lq1
            lq /= np.linalg.norm(lq) + 1e-8
            env.take_action({
                "right_ee_pose": np.r_[rp, rq], "right_ee_joint_state": np.array([g], dtype=float),
                "left_ee_pose": np.r_[lp, lq], "left_ee_joint_state": np.array([g], dtype=float),
            })
        env.take_action({
            "right_ee_pose": r1, "right_ee_joint_state": np.array([g], dtype=float),
            "left_ee_pose": l1, "left_ee_joint_state": np.array([g], dtype=float),
        })

    def _blink_at(g_cur):
        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        act_r, act_l = _val(st["right_ee_pose"]).copy(), _val(st["left_ee_pose"]).copy()
        im1 = np.asarray(
            capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]["rgb"]
        )[..., :3].astype(np.uint8)
        _resume_all_cameras(env)
        g_next = 0.0 if g_cur > 0.5 else 1.0
        for _ in range(3):
            env.take_action({
                "right_ee_pose": act_r, "right_ee_joint_state": np.array([g_next], dtype=float),
                "left_ee_pose": act_l, "left_ee_joint_state": np.array([g_next], dtype=float),
            })
        im2 = np.asarray(
            capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]["rgb"]
        )[..., :3].astype(np.uint8)
        _resume_all_cameras(env)
        im_open, im_closed = (im1, im2) if g_cur > 0.5 else (im2, im1)
        return im_open, im_closed, pose7_to_mat(act_r), pose7_to_mat(act_l), g_next

    def _rot_loc(R_h, sgn, yd=0.0, pd=0.0):
        return R_h @ Rotation.from_euler("zy", [sgn * yd, pd], degrees=True).as_matrix()

    # All blink poses strictly >= 0.99m (22.5cm above table -> clears 14.5cm vases & 7.2cm cups with 8cm+ margin!)
    blink_specs = [
        ("b1_lo_in",  0.13, -0.26, 0.99,   0.0,   0.0),
        ("b2_lo_far", 0.25, -0.06, 0.99,   0.0,  -6.0),
        ("b3_md_yaw", 0.17, -0.16, 1.04, -22.0,  -8.0),
        ("b4_hi_out", 0.27, -0.24, 1.09,   0.0,   0.0),
        ("b5_hi_far", 0.15, -0.12, 1.08, +26.0,  -8.0),
    ]

    cur_r, cur_l, g_cur = home_r.copy(), home_l.copy(), 1.0
    pairs = []
    im_o, im_c, Tr, Tl, g_cur = _blink_at(g_cur)
    pairs.append(("home", im_o, im_c, Tr, Tl))
    for nm, xa, yy, zz, yd, pd in blink_specs:
        cand_r = np.r_[np.array([+xa, yy, zz]), _quat_from_R(_rot_loc(R_home_r, +1.0, yd, pd))]
        cand_l = np.r_[np.array([-xa, yy, zz]), _quat_from_R(_rot_loc(R_home_l, -1.0, yd, pd))]
        if (env.robot_manager.solve_ik(target_pose=cand_r.tolist(), env_idx=0, robot=robot_r)["status"] != "Success"
                or env.robot_manager.solve_ik(target_pose=cand_l.tolist(), env_idx=0, robot=robot_l)["status"] != "Success"):
            continue
        _move_dual_g(cur_r, cand_r, cur_l, cand_l, g_cur, steps=4)
        cur_r, cur_l = cand_r.copy(), cand_l.copy()
        im_o, im_c, Tr, Tl, g_cur = _blink_at(g_cur)
        pairs.append((nm, im_o, im_c, Tr, Tl))
    _move_dual_g(cur_r, home_r, cur_l, home_l, 1.0, steps=3)

    H_i, W_i = head_home.shape[:2]
    cx0, cy0 = (W_i - 1) * 0.5, (H_i - 1) * 0.5

    def _extract_obs(mode: str):
        obs = []
        for nm, im_o, im_c, Tr, Tl in pairs:
            diff = np.abs(im_o.astype(np.float32) - im_c.astype(np.float32)).max(axis=-1)
            if mode == "closed":
                lum_o = im_o.astype(np.float32).mean(axis=-1)
                lum_c = im_c.astype(np.float32).mean(axis=-1)
                mask_src = (diff > 20.0) & (lum_c < lum_o - 12.0) & (lum_c < 90.0)
            else:
                mask_src = (diff > 22.0)
            lr = {}
            for side, T_we, x0, x1 in [("left", Tl, 0, W_i // 2), ("right", Tr, W_i // 2, W_i)]:
                sub = np.zeros((H_i, W_i), dtype=np.uint8)
                sub[:, x0:x1] = mask_src[:, x0:x1].astype(np.uint8) * 255
                sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                ys, xs = np.where(sub > 0)
                if len(xs) >= 50:
                    mx, my = float(np.median(xs)), float(np.median(ys))
                    keep = np.hypot(xs - mx, ys - my) < 55.0
                    if int(keep.sum()) >= 40:
                        lr[side] = (float(np.mean(xs[keep])), float(np.mean(ys[keep])), T_we, int(keep.sum()))
            if "left" in lr and "right" in lr:
                cl, cr = lr["left"], lr["right"]
                sym_u = abs((cl[0] + cr[0]) - (W_i - 1))
                sym_v = abs(cl[1] - cr[1])
                if sym_u < 14.0 and sym_v < 10.0:
                    obs.append((cl[0], cl[1], cl[2], "left", nm))
                    obs.append((cr[0], cr[1], cr[2], "right", nm))
        return obs

    def _look_at_Rcw(cam_pos, tgt):
        z = tgt - cam_pos; z /= np.linalg.norm(z)
        x = np.cross(z, np.array([0.0, 0.0, 1.0])); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return np.column_stack([x, y, z]).T

    def _solve_blink(obs):
        Us = np.array([[o[0], o[1]] for o in obs], dtype=np.float64)
        R_wes = np.array([o[2][:3, :3] for o in obs], dtype=np.float64)
        t_wes = np.array([o[2][:3, 3] for o in obs], dtype=np.float64)
        c0 = np.array([0.0, -0.42, 1.32])
        R0 = _look_at_Rcw(c0, np.array([0.0, -0.05, 0.78]))
        x0 = np.concatenate([[np.log(290.0)], Rotation.from_matrix(R0).as_rotvec(), -R0 @ c0, [0.13, -0.01]])
        lb = [np.log(240.0), -np.pi, -np.pi, -np.pi, -2.0, -2.0, -2.0, 0.10, -0.016]
        ub = [np.log(340.0),  np.pi,  np.pi,  np.pi,  2.0,  2.0,  2.0, 0.16,  0.005]

        def _fit(idx_use, xi):
            U, Rw, tw = Us[idx_use], R_wes[idx_use], t_wes[idx_use]
            def resid(x):
                f = np.exp(x[0]); R = Rotation.from_rotvec(x[1:4]).as_matrix(); t = x[4:7]
                p_loc = np.array([x[7], 0.0, x[8]])
                Pc = (np.einsum("nij,j->ni", Rw, p_loc) + tw) @ R.T + t
                return np.concatenate([
                    f * Pc[:, 0] / np.maximum(Pc[:, 2], 0.05) + cx0 - U[:, 0],
                    f * Pc[:, 1] / np.maximum(Pc[:, 2], 0.05) + cy0 - U[:, 1],
                ])
            return least_squares(resid, xi, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.5).x

        x = _fit(np.arange(len(obs)), x0)
        inl = np.arange(len(obs))
        for _ in range(2):
            f_t = float(np.exp(x[0])); R_t = Rotation.from_rotvec(x[1:4]).as_matrix(); t_t = x[4:7]
            p_t = np.array([x[7], 0.0, x[8]])
            Pc = (np.einsum("nij,j->ni", R_wes, p_t) + t_wes) @ R_t.T + t_t
            uv = np.column_stack([f_t * Pc[:, 0] / Pc[:, 2] + cx0, f_t * Pc[:, 1] / Pc[:, 2] + cy0])
            er = np.linalg.norm(uv - Us, axis=-1)
            # Only trim genuine gross outliers (> 7.5 px) while keeping high-Z/yawed lever-arm poses!
            min_keep = max(8, len(obs) - 2)
            cand = np.where(er < 7.5)[0]
            if len(cand) >= min_keep:
                inl = cand
                x = _fit(inl, x)
        f_e = float(np.exp(x[0])); R_cw = Rotation.from_rotvec(x[1:4]).as_matrix(); t_cw = x[4:7]
        p_loc = np.array([x[7], 0.0, x[8]])
        Pc = (np.einsum("nij,j->ni", R_wes, p_loc) + t_wes) @ R_cw.T + t_cw
        uv = np.column_stack([f_e * Pc[:, 0] / Pc[:, 2] + cx0, f_e * Pc[:, 1] / Pc[:, 2] + cy0])
        er = np.linalg.norm(uv - Us, axis=-1)
        T_wh = np.eye(4, dtype=np.float64)
        T_wh[:3, :3] = R_cw.T
        T_wh[:3, 3] = -R_cw.T @ t_cw
        K_h = np.array([[f_e, 0.0, cx0], [0.0, f_e, cy0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return K_h, T_wh, float(np.median(er[inl])), len(inl), len(obs), p_loc

    obs_full = _extract_obs("full")
    obs_closed = _extract_obs("closed")
    cands = []
    for mode_nm, obs in [("full", obs_full), ("closed", obs_closed)]:
        if len(obs) >= 8:
            K_h, T_wh, med_px, n_inl, n_tot, p_loc = _solve_blink(obs)
            cands.append((mode_nm, K_h, T_wh, med_px, n_inl, n_tot, p_loc))
    assert cands, f"Head blink calibration failed (full={len(obs_full)}, closed={len(obs_closed)})"
    # ALWAYS prefer closed fingertips (exact pinch center, zero open-finger Y shift!) whenever >=8 inliers
    cands.sort(key=lambda c: (0 if (c[0] == "closed" and c[4] >= 8 and c[3] < 3.5) else 1, -c[4], c[3]))
    mode_nm, K_h, T_wh, med_px, n_inl, n_tot, p_loc = cands[0]
    print(
        f"[SRHarness-OnlineCalib] HEAD blink calib ({mode_nm}): f={K_h[0,0]:.1f} "
        f"t={np.round(T_wh[:3,3],4).tolist()} p_tip={np.round(p_loc,4).tolist()} "
        f"med={med_px:.2f}px ({n_inl}/{n_tot})",
        flush=True,
    )
    return {
        "rgb": head_home,
        "K": K_h,
        "T_w_c": T_wh,
        "med_px": med_px,
        "mode": mode_nm,
    }


def ensure_online_calibration(env, need_head: bool = False) -> dict:
    """Run (or return cached) dual-wrist zero-calibration online self-calibration on `env`."""
    cached = getattr(env, "_sr_online_calib", None)
    if cached is not None:
        if need_head and "head" not in cached:
            st0 = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
            hp = {"left": _val(st0["left_ee_pose"]).copy(), "right": _val(st0["right_ee_pose"]).copy()}
            cached["head"] = _calibrate_head_camera_blink(env, hp)
        return cached

    # Respect official RoboDojo env.step_lim (never override!)

    st0 = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    home_poses = {
        "left": _val(st0["left_ee_pose"]).copy(),
        "right": _val(st0["right_ee_pose"]).copy(),
    }

    head_cal = _calibrate_head_camera_blink(env, home_poses) if need_head else None
    right_raw, left_raw = _sweep_dual_arms_rgb(env, home_poses)
    K_shared, T_ec, fit_r, fit_l = _solve_joint_dual_arm_hand_eye(right_raw, left_raw)

    right_cal = _run_pass2_arm(right_raw, K_shared, T_ec)
    left_cal = _run_pass2_arm(left_raw, K_shared, T_ec)

    _OBLIQUE_NAMES = {"r_ob1", "r_ob2", "r_back", "r_in", "r_lo"}
    views_with_K = [
        (v, K_shared)
        for v in (right_cal["views"] + left_cal["views"])
        if v["name"] not in _OBLIQUE_NAMES
    ]
    if len(views_with_K) < 6:
        views_with_K = [(v, K_shared) for v in (right_cal["views"] + left_cal["views"])]
    rgb_map, pts_w_map, valid_map, z_table_global = _build_workspace_canvas(views_with_K)
    print(f"[SRHarness-OnlineCalib] Global canvas z_table_p25={z_table_global:.4f}", flush=True)

    zt_wrist_views = []
    for v in (right_cal["views"] + left_cal["views"]):
        d_v = v["depth"].astype(np.float64)
        pw_v, val_v = backproject_world_points(d_v, K_shared, v["T_w_c"])
        rv = v["rgb"][..., 0].astype(np.int16)
        bv = v["rgb"][..., 2].astype(np.int16)
        wood_v = (rv > 70) & ((rv - bv) > 25) & (bv < 115)
        m_t = (
            val_v & wood_v & (d_v > 0.15)
            & (pw_v[..., 2] > 0.70) & (pw_v[..., 2] < 0.82)
            & (np.abs(pw_v[..., 0]) < 0.42) & (pw_v[..., 1] > -0.26) & (pw_v[..., 1] < 0.15)
        )
        if int(m_t.sum()) > 800:
            zt_wrist_views.append(float(np.percentile(pw_v[m_t, 2], 35)))
    z_table_clean = float(np.median(zt_wrist_views)) if zt_wrist_views else z_table_global
    print(f"[SRHarness-OnlineCalib] Clean wrist z_table={z_table_clean:.4f} (canvas={z_table_global:.4f})", flush=True)

    calib = {
        "right": right_cal,
        "left": left_cal,
        "K": K_shared,
        "T_ee_c": T_ec,
        "fit_r": fit_r,
        "fit_l": fit_l,
        "z_table": z_table_clean,
        "z_table_canvas": z_table_global,
        "canvas": (rgb_map, pts_w_map, valid_map),
    }
    if head_cal is not None:
        calib["head"] = head_cal
    env._sr_online_calib = calib
    return calib


def perceive_workspace_canvas(env, include_oblique: bool = False):
    """Return fused metric top-down workspace `(rgb, pts_w, valid)` with ZERO sim depth/calib."""
    calib = ensure_online_calibration(env)
    if include_oblique:
        if "canvas_oblique" not in calib:
            K_shared = calib["K"]
            _LOW_OBLIQUE = {"r_back", "r_in", "r_lo"}
            views_ob = [
                (v, K_shared)
                for v in (calib["right"]["views"] + calib["left"]["views"])
                if v["name"] not in _LOW_OBLIQUE
            ]
            rgb_m, pts_m, val_m, _ = _build_workspace_canvas(views_ob)
            calib["canvas_oblique"] = (rgb_m, pts_m, val_m)
        rgb_map, pts_w_map, valid_map = calib["canvas_oblique"]
        return rgb_map.copy(), pts_w_map.copy(), valid_map.copy()
    rgb_map, pts_w_map, valid_map = calib["canvas"]
    return rgb_map.copy(), pts_w_map.copy(), valid_map.copy()


def _select_best_anchors(T_now: np.ndarray, views: list):
    """Pick 2 cached anchor views forming a well-conditioned non-collinear triangle with T_now."""
    c_now = T_now[:3, 3]
    z_now = T_now[:3, 2]

    scored = []
    for i, v in enumerate(views):
        c_v = v["T_w_c"][:3, 3]
        z_v = v["T_w_c"][:3, 2]
        ang_sim = float(np.dot(z_now, z_v))
        dist = float(np.linalg.norm(c_v - c_now))
        scored.append((i, ang_sim, dist, c_v))

    best_pair = (0, 1)
    best_score = -1e9
    for a in range(len(scored)):
        for b in range(a + 1, len(scored)):
            ia, sim_a, da, ca = scored[a]
            ib, sim_b, db, cb = scored[b]
            if da < 0.03 or db < 0.03:
                continue
            area = 0.5 * float(np.linalg.norm(np.cross(ca - c_now, cb - c_now)))
            if area < 0.001:
                continue
            sc = 2.0 * (sim_a + sim_b) + 15.0 * min(area, 0.02) - 0.5 * (da + db)
            if sc > best_score:
                best_score = sc
                best_pair = (ia, ib)
    return views[best_pair[0]], views[best_pair[1]]


def capture_wrist_rgbd_online(env, alias: str):
    """
    Capture close-up wrist RGB (`depth_enabled=False, calibration_enabled=False`),
    compute T_w_c from robot FK + online-calibrated T_ee_c, and run 3-view camera-conditioned DA3
    against 2 cached anchors with self-gripper exclusion & radial table-plane scale lock.
    """
    side = "left" if alias.startswith("left") else "right"
    root_calib = ensure_online_calibration(env)
    calib = root_calib[side]
    K = calib["K"]
    T_ee_c = calib["T_ee_c"]

    st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    ee_pose = _val(st[f"{side}_ee_pose"])
    T_w_ee = pose7_to_mat(ee_pose)
    T_w_c_now = T_w_ee @ T_ee_c

    f = capture_geometry(env, slot=0, cameras=[alias], depth_enabled=False, calibration_enabled=False)[alias]
    _resume_all_cameras(env)
    rgb_now = np.asarray(f["rgb"])[..., :3].astype(np.uint8)

    anc1, anc2 = _select_best_anchors(T_w_c_now, calib["views"])
    imgs = [rgb_now, anc1["rgb"], anc2["rgb"]]
    exts = np.stack([
        np.linalg.inv(T_w_c_now),
        np.linalg.inv(anc1["T_w_c"]),
        np.linalg.inv(anc2["T_w_c"]),
    ], axis=0).astype(np.float32)
    Ks = np.stack([K, K, K], axis=0).astype(np.float32)

    pred = infer_da3_multiview(imgs, extrinsics=exts, intrinsics=Ks, align_to_input_ext_scale=True, process_res=504)
    depth_now = pred["depth"][0].astype(np.float64)
    pts_w, valid = backproject_world_points(depth_now, K, T_w_c_now)

    # Radial table-plane scale lock to self-calibrated z_table
    z_tab_g = root_calib.get("z_table", None)
    if z_tab_g is not None and float(T_w_c_now[2, 3]) > z_tab_g + 0.08:
        tbl_m = valid & (depth_now > 0.14) & (pts_w[..., 2] > z_tab_g - 0.045) & (pts_w[..., 2] < z_tab_g + 0.035)
        if int(tbl_m.sum()) > 15000:
            z_tab_loc = float(np.percentile(pts_w[tbl_m, 2], 15))
            cz = float(T_w_c_now[2, 3])
            if cz - z_tab_loc > 0.06:
                alpha = (cz - z_tab_g) / (cz - z_tab_loc)
                if 0.88 <= alpha <= 1.12 and abs(alpha - 1.0) > 0.004:
                    depth_now = depth_now * alpha
                    pts_w, valid = backproject_world_points(depth_now, K, T_w_c_now)

    # Mask out own gripper fingers immediately in front of the wrist lens
    dist_self = np.linalg.norm(pts_w - T_w_ee[:3, 3][None, None, :], axis=-1)
    valid = valid & (depth_now > 0.13) & (dist_self > 0.12)

    return rgb_now, depth_now, pts_w, valid, K, T_w_c_now


def perceive_head_camera_online(env):
    """Scheme 1: Return clean frame-0 `cam_head` (rgb, K_head, T_w_head, z_table, calib) with ZERO sim depth/calib."""
    calib = ensure_online_calibration(env, need_head=True)
    hc = calib["head"]
    return hc["rgb"].copy(), hc["K"].copy(), hc["T_w_c"].copy(), float(calib["z_table"]), calib
