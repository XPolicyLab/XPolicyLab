import json
import os
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from perception_xylophone import perceive_xylophone_scene, refine_mallet_wrist_rgb_closed_loop, _resume_all_cameras


def _val(x):
    return np.asarray(x[0] if isinstance(x, list) else x, dtype=float)


def _record_rgb(env, writers, preview_dir):
    if os.environ.get("XYLOPHONE_RECORD_VIDEO", "0") != "1":
        return
    writers["_step"] = writers.get("_step", 0) + 1
    if writers["_step"] % 3 != 1:
        return
    try:
        from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry
        geo = capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]
        _resume_all_cameras(env)
        rgb = geo["rgb"][..., :3]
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
        g = goal_g if (np.allclose(start_pose[:3], goal_pose[:3]) or k >= steps // 2) else start_g
        action = {
            f"{active}_ee_pose": np.r_[p, q],
            f"{active}_ee_joint_state": np.array([g], dtype=float),
            f"{other}_ee_pose": other_pose,
            f"{other}_ee_joint_state": np.array([other_g], dtype=float),
        }
        _record_rgb(env, writers, preview_dir)
        env.take_action(action)
    return goal_pose.copy(), float(goal_g)


def run_vision_play_xylophone(env, preview_dir: Path):
    env.run_reward()
    # Respect official RoboDojo env.step_lim (500)
    writers = {}

    xyl, mal, debug = perceive_xylophone_scene(env)
    print("XYLOPHONE_PERCEPTION", json.dumps(debug), flush=True)
    (preview_dir / "vision_perception.json").write_text(json.dumps(debug, indent=2), encoding="utf-8")
    if xyl is None or mal is None:
        print("PERCEPTION_FAILED", flush=True)
        return

    st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    side = "left"
    other = "right"
    cur_pose = _val(st[f"{side}_ee_pose"])
    cur_g = float(_val(st[f"{side}_ee_joint_state"]).reshape(-1)[0])
    other_pose = _val(st[f"{other}_ee_pose"])
    other_g = float(_val(st[f"{other}_ee_joint_state"]).reshape(-1)[0])
    robot = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith(side))

    # Step 1: Grasp mallet handle at y_local = 0.135 with ZERO-DEPTH Pure-RGB wrist pixel closed-loop!
    z_table_est = float(debug["z_table"])
    reference = Rotation.from_quat(np.array([-0.3814, 0.3238, 0.66, 0.5604]))

    def _plan_mallet_grasp(mal_cur):
        pm = mal_cur["pos"].copy()
        Rm = mal_cur["rot"]
        ya = Rm.as_matrix()[:, 1].copy()
        ya[2] = 0.0
        ya /= np.linalg.norm(ya) + 1e-8
        xd = np.array([0.0, 0.0, -1.0])
        yp = np.cross(xd, ya)
        yp /= np.linalg.norm(yp) + 1e-8
        gpt = pm + Rm.apply([0.0, 0.135, 0.0])
        for tilt_deg in (10.0, 20.0, 0.0, 30.0):
            tilt = np.deg2rad(tilt_deg)
            xg = np.cos(tilt) * xd - np.sin(tilt) * ya
            xg /= np.linalg.norm(xg)
            cands = [Rotation.from_matrix(np.column_stack((xg, s * yp, np.cross(xg, s * yp)))) for s in (1, -1)]
            cands.sort(key=lambda rr: (rr.inv() * reference).magnitude())
            cg = gpt - 0.150 * xg
            cp = cg + np.array([0.0, 0.0, 0.09])
            cl = cg + np.array([0.0, 0.0, 0.10])
            for rr in cands:
                cq = rr.as_quat()[[3, 0, 1, 2]]
                if (env.robot_manager.solve_ik(target_pose=[*cp, *cq], env_idx=0, robot=robot)["status"] == "Success"
                    and env.robot_manager.solve_ik(target_pose=[*cg, *cq], env_idx=0, robot=robot)["status"] == "Success"
                    and env.robot_manager.solve_ik(target_pose=[*cl, *cq], env_idx=0, robot=robot)["status"] == "Success"):
                    return cq, cg, cp, cl, gpt
        return None, None, None, None, gpt

    p_m = mal["pos"].copy()
    R_m = mal["rot"]
    q_g, grasp_pos, pre_pos, lift_pos, grasp_pt = _plan_mallet_grasp(mal)
    if q_g is None:
        print("MALLET_GRASP_IK_FAILED", flush=True)
        return

    cur_pose, cur_g = _move_arm(env, side, other, other_pose, other_g, cur_pose, cur_g, np.r_[pre_pos, q_g], 1.0, 10, writers, preview_dir)

    # Zero-depth Pure-RGB wrist pixel closed-loop refinement of mallet handle (1-2 iters)
    for ibvs_it in range(2):
        ref = refine_mallet_wrist_rgb_closed_loop(env, side, mal, z_table_est, grasp_y_local=0.135)
        if ref is None:
            print(f"MALLET [WRIST-RGB-IBVS] it={ibvs_it} no_det", flush=True)
            break
        dyaw = float(np.rad2deg((ref["yaw"] - mal["yaw"] + np.pi) % (2.0 * np.pi) - np.pi))
        print(f"MALLET [WRIST-RGB-IBVS] it={ibvs_it} perp={ref['err_perp']*1000:+.1f}mm along={ref['err_along']*1000:+.1f}mm dyaw={dyaw:+.1f}deg crop={ref['cropped']}", flush=True)
        q2, g2, p2_pos, l2, gp2 = _plan_mallet_grasp(ref)
        if q2 is None:
            break
        mal = ref
        p_m, R_m = mal["pos"].copy(), mal["rot"]
        q_g, grasp_pos, pre_pos, lift_pos, grasp_pt = q2, g2, p2_pos, l2, gp2
        if abs(ref["err_perp"]) < 0.002 and abs(ref["err_along"]) < 0.003 and abs(dyaw) < 2.5:
            break
        cur_pose, cur_g = _move_arm(env, side, other, other_pose, other_g, cur_pose, cur_g, np.r_[pre_pos, q_g], 1.0, 5, writers, preview_dir)

    for xyz, gg, cnt in [(grasp_pos, 1.0, 9), (grasp_pos, 0.0, 12)]:
        cur_pose, cur_g = _move_arm(env, side, other, other_pose, other_g, cur_pose, cur_g, np.r_[xyz, q_g], gg, cnt, writers, preview_dir)

    # Record rigid transform from EE to mallet beat point ([0, -0.001, -0.01])
    st_g = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    print("GRASP_DEBUG ee0=", np.round(_val(st_g[f"{side}_ee_pose"])[:3], 4).tolist(), "g=", float(_val(st_g[f"{side}_ee_joint_state"]).reshape(-1)[0]), "grasp_pt=", np.round(grasp_pt, 4).tolist(), flush=True)
    try:
        from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry
        _f1 = capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]
        _resume_all_cameras(env)
        cv2.imwrite(str(preview_dir / "debug_grasp.png"), cv2.cvtColor(np.asarray(_f1["rgb"])[..., :3], cv2.COLOR_RGB2BGR))
    except Exception:
        pass
    ee0 = _val(st_g[f"{side}_ee_pose"])
    R_ee0 = Rotation.from_quat(ee0[3:][[1, 2, 3, 0]])
    beat_world0 = p_m + R_m.apply([0.0, -0.001, -0.01])
    t_ee_to_beat = R_ee0.inv().apply(beat_world0 - ee0[:3])
    R_ee_to_mal = R_ee0.inv() * R_m

    cur_pose, cur_g = _move_arm(env, side, other, other_pose, other_g, cur_pose, cur_g, np.r_[lift_pos, q_g], 0.0, 10, writers, preview_dir)
    try:
        from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry
        _f2 = capture_geometry(env, slot=0, cameras=["head"], depth_enabled=False, calibration_enabled=False)["head"]
        _resume_all_cameras(env)
        cv2.imwrite(str(preview_dir / "debug_lift.png"), cv2.cvtColor(np.asarray(_f2["rgb"])[..., :3], cv2.COLOR_RGB2BGR))
    except Exception:
        pass

    # Step 2: Plan per-key strike poses (prefer one shared yaw if all 8 reachable; else smoothly adapt yaw per key!)
    hits = xyl["hits"]
    yaw_cands = [105.0, 90.0, 120.0, 75.0, 135.0, 60.0, 150.0, 45.0, 165.0, 30.0, 180.0, 15.0, 0.0, -15.0, -30.0, -45.0]
    key_plans = None
    for yaw_deg in yaw_cands:
        R_m_try = Rotation.from_euler("z", np.deg2rad(yaw_deg))
        R_ee_try = R_m_try * R_ee_to_mal.inv()
        q_try = R_ee_try.as_quat()[[3, 0, 1, 2]]
        off_beat = R_ee_try.apply(t_ee_to_beat)
        plans = []
        ok = True
        for h in hits:
            p_hov = h + np.array([0.0, 0.0, 0.10]) - off_beat
            p_hit = h + np.array([0.0, 0.0, 0.000]) - off_beat
            if (env.robot_manager.solve_ik(target_pose=[*p_hov, *q_try], env_idx=0, robot=robot)["status"] != "Success"
                or env.robot_manager.solve_ik(target_pose=[*p_hit, *q_try], env_idx=0, robot=robot)["status"] != "Success"):
                ok = False
                break
            plans.append((p_hov, p_hit, q_try, yaw_deg))
        if ok:
            key_plans = plans
            print(f"STRIKE_ORIENTATION_OK shared yaw_deg={yaw_deg} stages={len(env.reward_manager.check_list[0])}", flush=True)
            break

    if key_plans is None:
        plans = []
        prev_yaw = 105.0
        for i, h in enumerate(hits):
            best = None
            for yaw_deg in sorted(yaw_cands, key=lambda y: abs(y - prev_yaw)):
                R_m_try = Rotation.from_euler("z", np.deg2rad(yaw_deg))
                R_ee_try = R_m_try * R_ee_to_mal.inv()
                q_try = R_ee_try.as_quat()[[3, 0, 1, 2]]
                off_beat = R_ee_try.apply(t_ee_to_beat)
                p_hit = h + np.array([0.0, 0.0, 0.000]) - off_beat
                if env.robot_manager.solve_ik(target_pose=[*p_hit, *q_try], env_idx=0, robot=robot)["status"] == "Success":
                    for hdz in (0.10, 0.08, 0.065):
                        p_hov = h + np.array([0.0, 0.0, hdz]) - off_beat
                        if env.robot_manager.solve_ik(target_pose=[*p_hov, *q_try], env_idx=0, robot=robot)["status"] == "Success":
                            best = (p_hov, p_hit, q_try, yaw_deg)
                            prev_yaw = yaw_deg
                            break
                if best is not None:
                    break
            if best is None:
                print(f"STRIKE_IK_FAILED at key {i}", flush=True)
                for w in writers.values():
                    if hasattr(w, "release"): w.release()
                return
            plans.append(best)
        key_plans = plans
        print(f"STRIKE_ORIENTATION_OK per_key yaws={[p[3] for p in key_plans]} stages={len(env.reward_manager.check_list[0])}", flush=True)

    # Step 3: Strike all 8 keys from left (hit_0) to right (hit_7) cleanly!
    for i, (p_hov, p_hit, q_st, _) in enumerate(key_plans):
        cur_pose, cur_g = _move_arm(env, side, other, other_pose, other_g, cur_pose, cur_g, np.r_[p_hov, q_st], 0.0, 12 if i == 0 else 10, writers, preview_dir)
        cur_pose, cur_g = _move_arm(env, side, other, other_pose, other_g, cur_pose, cur_g, np.r_[p_hit, q_st], 0.0, 10, writers, preview_dir)
        cur_pose, cur_g = _move_arm(env, side, other, other_pose, other_g, cur_pose, cur_g, np.r_[p_hit, q_st], 0.0, 2, writers, preview_dir)
        print(f"STRIKE_{i} remaining_stages={len(env.reward_manager.check_list[0])}", flush=True)
        cur_pose, cur_g = _move_arm(env, side, other, other_pose, other_g, cur_pose, cur_g, np.r_[p_hov, q_st], 0.0, 7, writers, preview_dir)

    for w in writers.values():
        if hasattr(w, "release"): w.release()
    print("XYLOPHONE_DONE", flush=True)


run_vision_play_xylophone(env, PREVIEW_DIR)
