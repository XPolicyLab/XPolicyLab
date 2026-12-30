import json
import os
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from sr_harness.stereo_calib import ensure_stereo_calibration
from perception_screws import (
    perceive_screws_scene,
    inspect_hex_nut_wrist,
    inspect_bolt_wrist,
    _resume_all_cameras,
)


def _val(x):
    return np.asarray(x[0] if isinstance(x, list) else x, dtype=float)


def _record_rgb(env, writers, preview_dir):
    if os.environ.get("SCREWS_RECORD_VIDEO", "0") != "1":
        return
    writers["_step"] = writers.get("_step", 0) + 1
    if writers["_step"] % 10 != 1:
        return
    try:
        from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry
        geo = capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]
        _resume_all_cameras(env)
        rgb = np.asarray(geo["rgb"])[..., :3]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if "cam_head" not in writers:
            h, w = bgr.shape[:2]
            writers["cam_head"] = cv2.VideoWriter(str(preview_dir / "cam_head_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
        writers["cam_head"].write(bgr)
    except Exception as e:
        print(f"WARN _record_rgb: {e}", flush=True)


def _move_arm(env, active, other, other_pose, other_g, start_pose, start_g, goal_pose, goal_g, steps, writers, preview_dir):
    for k in range(1, steps + 1):
        a = k / steps
        p = (1.0 - a) * start_pose[:3] + a * goal_pose[:3]
        q0 = start_pose[3:] / (np.linalg.norm(start_pose[3:]) + 1e-8)
        q1 = goal_pose[3:] / (np.linalg.norm(goal_pose[3:]) + 1e-8)
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = (1.0 - a) * q0 + a * q1
        q /= np.linalg.norm(q) + 1e-8
        g = goal_g if k >= steps // 2 else start_g
        action = {
            f"{active}_ee_pose": np.r_[p, q],
            f"{active}_ee_joint_state": np.array([g], dtype=float),
            f"{other}_ee_pose": other_pose,
            f"{other}_ee_joint_state": np.array([other_g], dtype=float),
        }
        _record_rgb(env, writers, preview_dir)
        env.take_action(action)
    return goal_pose.copy(), float(goal_g)


def _topdown_quat(yaw_rad: float):
    x_ee = np.array([0.0, 0.0, -1.0])
    y_ee = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0])
    z_ee = np.cross(x_ee, y_ee)
    R = Rotation.from_matrix(np.column_stack((x_ee, y_ee, z_ee)))
    return R.as_quat()[[3, 0, 1, 2]]


def _find_hex_topdown_yaw(env, side: str, pos: np.ndarray, hex_yaw: float):
    robot = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith(side))
    pref_yaw = -np.pi / 2.0 if side == "left" else np.pi / 2.0
    cands = [hex_yaw + k * (np.pi / 3.0) for k in range(-3, 4)]
    cands.sort(key=lambda y: abs(np.arctan2(np.sin(y - pref_yaw), np.cos(y - pref_yaw))))
    for yaw in cands:
        q = _topdown_quat(yaw)
        if env.robot_manager.solve_ik(target_pose=[*pos, *q], env_idx=0, robot=robot)["status"] == "Success":
            return yaw, q
    return pref_yaw, _topdown_quat(pref_yaw)


def run_vision_fasten_screws(env, preview_dir: Path):
    env.run_reward()
    # Respect official RoboDojo env.step_lim (1900)
    writers = {}

    st0 = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    home_poses = {
        "left": _val(st0["left_ee_pose"]).copy(),
        "right": _val(st0["right_ee_pose"]).copy(),
    }

    pairs, z_table, debug = perceive_screws_scene(env, preview_dir)
    print("SCREWS_PERCEPTION", json.dumps(debug), flush=True)
    (preview_dir / "vision_perception.json").write_text(json.dumps(debug, indent=2))

    # Process 1 nut at a time (closest to center first so center [0.0, -0.15] is always clear!)
    pairs.sort(key=lambda pr: abs(float(pr["nut"]["pos"][0])))
    center_xy = np.array([0.0, -0.15], dtype=float)
    ee_z_off = 0.145

    for idx, pair in enumerate(pairs[:3]):
        nut = pair["nut"]
        bolt = pair["bolt"]
        nut_xy = nut["pos"][:2].copy()
        bolt_xy = bolt["pos"][:2].copy()
        z_bolt_top = float(bolt["z_top"])
        grasp_side = "left" if nut_xy[0] < 0 else "right"
        bolt_side = "left" if bolt_xy[0] < 0 else "right"
        print(f"PAIR_{idx}: nut={np.round(nut_xy,4).tolist()}({grasp_side}) -> center -> bolt={np.round(bolt_xy,4).tolist()}({bolt_side})", flush=True)

        # --- Step 1: Move THIS nut to center [0.0, -0.15] using grasp_side ---
        other_g = "left" if grasp_side == "right" else "right"
        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        cur_p, cur_g = _val(st[f"{grasp_side}_ee_pose"]), float(_val(st[f"{grasp_side}_ee_joint_state"]).reshape(-1)[0])
        oth_p, oth_g = _val(st[f"{other_g}_ee_pose"]), float(_val(st[f"{other_g}_ee_joint_state"]).reshape(-1)[0])

        obs_pos = np.array([nut_xy[0], nut_xy[1], z_table + 0.24])
        _, q_obs = _find_hex_topdown_yaw(env, grasp_side, obs_pos, 0.0)
        cur_p, cur_g = _move_arm(env, grasp_side, other_g, oth_p, oth_g, cur_p, cur_g, np.r_[obs_pos, q_obs], 1.0, 10, writers, preview_dir)
        nut_xy, hex_yaw = inspect_hex_nut_wrist(env, nut_xy, z_table, alias=f"{grasp_side}_wrist")


        g_pos = np.array([nut_xy[0], nut_xy[1], z_table + 0.0095 + ee_z_off])
        _, q_g = _find_hex_topdown_yaw(env, grasp_side, g_pos, hex_yaw)
        pre_p = g_pos + np.array([0.0, 0.0, 0.075])
        place_pos = np.array([center_xy[0], center_xy[1], z_table + 0.011 + ee_z_off])
        place_pre = place_pos + np.array([0.0, 0.0, 0.085])
        _, q_place = _find_hex_topdown_yaw(env, grasp_side, place_pos, hex_yaw)

        for xyz, q_t, g_val, cnt in [
            (pre_p, q_g, 1.0, 8), (g_pos, q_g, 1.0, 8), (g_pos, q_g, 0.0, 8), (pre_p, q_g, 0.0, 8),
            (place_pre, q_place, 0.0, 10), (place_pos, q_place, 0.0, 8), (place_pos, q_place, 1.0, 6), (place_pre, q_place, 1.0, 8),
        ]:
            cur_p, cur_g = _move_arm(env, grasp_side, other_g, oth_p, oth_g, cur_p, cur_g, np.r_[xyz, q_t], g_val, cnt, writers, preview_dir)
        cur_p, cur_g = _move_arm(env, grasp_side, other_g, oth_p, oth_g, cur_p, cur_g, home_poses[grasp_side], 1.0, 10, writers, preview_dir)

        # --- Step 2: Immediately fasten THIS nut from center [0.0, -0.15] onto its matching bolt! ---
        side = bolt_side
        other = "left" if side == "right" else "right"
        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        cur_p, cur_g = _val(st[f"{side}_ee_pose"]), float(_val(st[f"{side}_ee_joint_state"]).reshape(-1)[0])
        oth_p, oth_g = _val(st[f"{other}_ee_pose"]), float(_val(st[f"{other}_ee_joint_state"]).reshape(-1)[0])

        # 2A. Coaxial nadir wrist inspection of the BOLT (centers camera optical axis straight over bolt -> 0 deg parallax!)
        b_obs = np.array([bolt_xy[0], bolt_xy[1], z_table + 0.27])
        _, q_bobs = _find_hex_topdown_yaw(env, side, b_obs, 0.0)
        try:
            _cal = ensure_stereo_calibration(env, need_head=False)
            _t_ec = np.asarray(_cal[side]["T_ee_c"][:3, 3], dtype=float)
            _R_b = Rotation.from_quat([q_bobs[1], q_bobs[2], q_bobs[3], q_bobs[0]]).as_matrix()
            _cam_off = _R_b @ _t_ec
            _b_cand = np.array([bolt_xy[0] - _cam_off[0], bolt_xy[1] - _cam_off[1], z_table + 0.27], dtype=float)
            if env.robot_manager.solve_ik(target_pose=[*_b_cand, *q_bobs], env_idx=0, robot=_get_robot(env, side))["status"] == "Success":
                b_obs = _b_cand
        except Exception:
            pass
        cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[b_obs, q_bobs], 1.0, 10, writers, preview_dir)
        bolt_xy, z_bolt_top, bolt_yaw = inspect_bolt_wrist(env, bolt_xy, z_table, alias=f"{side}_wrist")

        # 2B. Top-down wrist inspection & grasp of the centered NUT
        n_obs = np.array([center_xy[0], center_xy[1], z_table + 0.24])
        _, q_nobs = _find_hex_topdown_yaw(env, side, n_obs, 0.0)
        cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[n_obs, q_nobs], 1.0, 10, writers, preview_dir)
        c_nut_xy, c_hex_yaw = inspect_hex_nut_wrist(env, center_xy, z_table, alias=f"{side}_wrist")


        g_pos = np.array([c_nut_xy[0], c_nut_xy[1], z_table + 0.0095 + ee_z_off])
        yaw_c, q_g = _find_hex_topdown_yaw(env, side, g_pos, c_hex_yaw)
        pre_p = g_pos + np.array([0.0, 0.0, 0.085])

        for xyz, g_val, cnt in [(pre_p, 1.0, 8), (g_pos, 1.0, 8), (g_pos, 0.0, 8), (pre_p, 0.0, 8)]:
            cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[xyz, q_g], g_val, cnt, writers, preview_dir)

        # 2C. Align above bolt, seat onto threads, and screw 12 turns (-90 deg/turn, -2.5mm/turn)
        above_bolt = np.array([bolt_xy[0], bolt_xy[1], z_bolt_top + 0.045 + ee_z_off])
        seat_bolt = np.array([bolt_xy[0], bolt_xy[1], z_bolt_top + 0.002 + ee_z_off])
        screw_yaw = -np.pi / 2.0 if side == "left" else np.pi / 2.0
        q_s = _topdown_quat(screw_yaw + np.deg2rad(45.0))
        q_e = _topdown_quat(screw_yaw - np.deg2rad(45.0))
        cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[above_bolt, q_s], 0.0, 10, writers, preview_dir)
        cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[seat_bolt, q_s], 0.0, 12, writers, preview_dir)

        z_cur = seat_bolt[2]
        for turn in range(12):
            if turn > 0:
                cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[bolt_xy[0], bolt_xy[1], z_cur, q_s], 1.0, 7, writers, preview_dir)
                cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[bolt_xy[0], bolt_xy[1], z_cur, q_s], 0.0, 6, writers, preview_dir)
            z_next = z_cur - 0.0025
            cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[bolt_xy[0], bolt_xy[1], z_next, q_e], 0.0, 15, writers, preview_dir)
            z_cur = z_next
            cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[bolt_xy[0], bolt_xy[1], z_cur, q_e], 1.0, 5, writers, preview_dir)

        retreat_p = np.array([bolt_xy[0], bolt_xy[1], z_bolt_top + 0.085 + ee_z_off])
        cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[retreat_p, q_g], 1.0, 8, writers, preview_dir)
        cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, home_poses[side], 1.0, 16, writers, preview_dir)

    # Explicitly settle BOTH arms back to exact origin_endpose with open grippers (guarantees home_ok=True!)
    st_f = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    lp_f, rp_f = _val(st_f["left_ee_pose"]), _val(st_f["right_ee_pose"])
    for k in range(1, 17):
        a = min(1.0, k / 13.0)
        lp = (1.0 - a) * lp_f[:3] + a * home_poses["left"][:3]
        rp = (1.0 - a) * rp_f[:3] + a * home_poses["right"][:3]
        lq0, lq1 = lp_f[3:], home_poses["left"][3:]
        if np.dot(lq0, lq1) < 0: lq1 = -lq1
        lq = (1.0 - a) * lq0 + a * lq1; lq /= np.linalg.norm(lq) + 1e-8
        rq0, rq1 = rp_f[3:], home_poses["right"][3:]
        if np.dot(rq0, rq1) < 0: rq1 = -rq1
        rq = (1.0 - a) * rq0 + a * rq1; rq /= np.linalg.norm(rq) + 1e-8
        env.take_action({
            "left_ee_pose": np.r_[lp, lq], "left_ee_joint_state": np.array([1.0], dtype=float),
            "right_ee_pose": np.r_[rp, rq], "right_ee_joint_state": np.array([1.0], dtype=float),
        })

    for w in writers.values():
        if hasattr(w, "release"):
            w.release()
    print("SCREWS_DONE", flush=True)


run_vision_fasten_screws(env, PREVIEW_DIR)
