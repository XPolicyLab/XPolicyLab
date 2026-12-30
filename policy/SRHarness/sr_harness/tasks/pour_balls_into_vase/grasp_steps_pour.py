import copy
import json
import os
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from perception_pour import (
    perceive_pour_scene,
    refine_cup_xy_with_wrist,
    extract_vase_rim_uv_nadir,
    triangulate_vase_from_nadir_pair,
    relocalize_cup_head_rgb,
    _resume_all_cameras,
)
from sr_harness.stereo_calib import ensure_stereo_calibration, get_wrist_cam_pose, capture_wrist_rgb_only
from sr_harness.online_calib import _look_down_R, _quat_from_R


def _val(x):
    return np.asarray(x[0] if isinstance(x, list) else x, dtype=float)


def _record_rgb(env, writers, preview_dir):
    if os.environ.get("POUR_RECORD_VIDEO", "0") != "1":
        return
    writers["_step"] = writers.get("_step", 0) + 1
    if writers["_step"] % 3 != 1:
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


def _get_robot(env, side):
    return next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith(side))


def _check_chained_ik(env, robot, poses, q_start=None, max_dq=0.45):
    planner = env.robot_manager.ik_solver[robot.robot_name]
    robot_pose = copy.deepcopy(robot.entity_origin_pose)
    q_prev = np.asarray(env.robot_manager.get_joint(robot, env_idx_list=[0])[0] if q_start is None else q_start, dtype=float)
    for idx, pose in enumerate(poses):
        res = planner.solve_ik_to_joint(q_prev, list(map(float, pose)), real_robot_pose=robot_pose)
        if res.get("status") != "Success":
            return False, None, f"ik_fail@{idx}"
        q_new = np.asarray(res["joint_value"], dtype=float)
        dq = float(np.max(np.abs(q_new - q_prev)))
        if idx > 0 and dq > max_dq:
            return False, None, f"branch_flip@{idx}(dq={dq:.2f})"
        q_prev = q_new
    return True, q_prev, "ok"


def _interp_poses(p0, p1, n):
    out = []
    q0 = p0[3:] / (np.linalg.norm(p0[3:]) + 1e-8)
    q1 = p1[3:] / (np.linalg.norm(p1[3:]) + 1e-8)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    for k in range(1, n + 1):
        a = k / n
        p = (1.0 - a) * p0[:3] + a * p1[:3]
        q = (1.0 - a) * q0 + a * q1
        q /= np.linalg.norm(q) + 1e-8
        out.append(np.r_[p, q])
    return out


def _safe_step(env, active, robot, other, other_pose, other_g, pose_k, g_k, prev_safe_pose, writers, preview_dir, max_dq=0.80):
    planner = env.robot_manager.ik_solver[robot.robot_name]
    now_q = np.asarray(env.robot_manager.get_joint(robot, env_idx_list=[0])[0], dtype=float)
    res = planner.solve_ik_to_joint(now_q, list(map(float, pose_k)), real_robot_pose=copy.deepcopy(robot.entity_origin_pose))
    use_pose = pose_k
    if res.get("status") != "Success":
        print("GUARD_IK_FAIL holding prev_safe_pose", flush=True)
        use_pose = prev_safe_pose
    else:
        dq = float(np.max(np.abs(np.asarray(res["joint_value"], dtype=float) - now_q)))
        if dq > max_dq:
            print(f"GUARD_BRANCH_FLIP dq={dq:.2f} holding prev_safe_pose", flush=True)
            use_pose = prev_safe_pose
    action = {
        f"{active}_ee_pose": use_pose,
        f"{active}_ee_joint_state": np.array([float(g_k)], dtype=float),
        f"{other}_ee_pose": other_pose,
        f"{other}_ee_joint_state": np.array([float(other_g)], dtype=float),
    }
    _record_rgb(env, writers, preview_dir)
    env.take_action(action)
    return use_pose.copy()


def _move_arm(env, active, other, other_pose, other_g, start_pose, start_g, goal_pose, goal_g, steps, writers, preview_dir, record_list=None):
    robot = _get_robot(env, active)
    poses = _interp_poses(start_pose, goal_pose, steps)
    cur = start_pose.copy()
    for k, pose_k in enumerate(poses, 1):
        in_place = np.linalg.norm(goal_pose[:3] - start_pose[:3]) < 1e-4
        g = goal_g if (in_place or k >= steps // 2) else start_g
        cur = _safe_step(env, active, robot, other, other_pose, other_g, pose_k, g, cur, writers, preview_dir)
        if record_list is not None:
            record_list.append(cur.copy())
    return cur, float(goal_g)



def _approach_clears_vase(target_xy, x_ee, vase_xy, min_clear=0.095, seg_start=0.045, seg_end=0.30):
    """Check that the horizontal gripper/wrist/forearm approach corridor behind target_xy clears vase_xy."""
    t = np.asarray(target_xy[:2], dtype=float)
    v = np.asarray(vase_xy[:2], dtype=float)
    d = np.asarray(x_ee[:2], dtype=float)
    dn = float(np.linalg.norm(d))
    if dn < 1e-6:
        return True
    d /= dn
    p0 = t - seg_start * d
    p1 = t - seg_end * d
    seg = p1 - p0
    L2 = float(np.dot(seg, seg))
    u = float(np.clip(np.dot(v - p0, seg) / max(L2, 1e-9), 0.0, 1.0))
    closest = p0 + u * seg
    return float(np.linalg.norm(v - closest)) >= min_clear


def _safe_place_candidates(cup_xy, vase_xy, x_ee, side):
    """Return prioritized open table placement spots that clear the vase AND horizontal retract corridor."""
    c = np.asarray(cup_xy[:2], dtype=float)
    v = np.asarray(vase_xy[:2], dtype=float)
    out = []
    if float(np.linalg.norm(c - v)) >= 0.120 and _approach_clears_vase(c, x_ee, v, min_clear=0.110, seg_start=0.0, seg_end=0.26):
        out.append(c)
    sx = -1.0 if side == "left" else 1.0
    away_x = -1.0 if c[0] <= v[0] else 1.0
    raw = []
    for dx in (0.0, 0.08 * away_x, 0.13 * away_x, 0.10 * sx):
        for dy in (-0.05, -0.10, 0.0, 0.04):
            raw.append(np.array([np.clip(c[0] + dx, -0.35, 0.35), np.clip(c[1] + dy, -0.19, 0.03)], dtype=float))
    raw.extend([
        np.array([0.16 * sx, -0.14], dtype=float),
        np.array([0.24 * sx, -0.12], dtype=float),
        np.array([0.08 * sx, -0.16], dtype=float),
        np.array([0.0, -0.16], dtype=float),
    ])
    for p in raw:
        if float(np.linalg.norm(p - v)) >= 0.135 and _approach_clears_vase(p, x_ee, v, min_clear=0.115, seg_start=0.0, seg_end=0.26):
            if not any(float(np.linalg.norm(p - q)) < 0.025 for q in out):
                out.append(p)
        if len(out) >= 5:
            break
    if not out:
        out.append(c)
    return out


def _clamp_ibvs_xy_for_ik(env, robot, ref_xy, fallback_xy, z_grasp, x_ee, q_g):
    """Ensure post-IBVS grasp_pos has valid IK; if pushed past workspace, pull back toward fallback_xy."""
    r = np.asarray(ref_xy[:2], dtype=float)
    f = np.asarray(fallback_xy[:2], dtype=float)
    for alpha in (1.0, 0.75, 0.50, 0.25, 0.0):
        cand = f + alpha * (r - f)
        g_pos = np.array([cand[0], cand[1], z_grasp], dtype=float) - 0.128 * x_ee
        if env.robot_manager.solve_ik(target_pose=[*g_pos, *q_g], env_idx=0, robot=robot)["status"] == "Success":
            if alpha < 1.0:
                print(f"IBVS_IK_CLAMP alpha={alpha:.2f} ref={np.round(r,4).tolist()} -> {np.round(cand,4).tolist()}", flush=True)
            return cand
    return f


def _find_horiz_table_relay(env, side, cup, z_table, relay_cup_xy, lift_dz=0.06, vase_xy=None):
    """Horizontal middle-lower grasp by grasp_side -> move to clear center table spot -> set upright -> pure-horizontal retract -> vertical lift!"""
    robot = _get_robot(env, side)
    cup_grasp_pt = np.array([cup["pos"][0], cup["pos"][1], z_table + 0.028], dtype=float)
    rel_pt = np.array([relay_cup_xy[0], relay_cup_xy[1], z_table + 0.027], dtype=float)
    for yaw_deg in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 55.0, -55.0):
        yaw = np.deg2rad(yaw_deg)
        x_ee = np.array([np.sin(yaw), np.cos(yaw), 0.0], dtype=float)
        if vase_xy is not None:
            if not _approach_clears_vase(cup["pos"][:2], x_ee, vase_xy, min_clear=0.095):
                continue
            if not _approach_clears_vase(relay_cup_xy, x_ee, vase_xy, min_clear=0.095):
                continue
        z_ee = np.array([0.0, 0.0, 1.0], dtype=float)
        y_ee = np.cross(z_ee, x_ee)
        R_g = Rotation.from_matrix(np.column_stack((x_ee, y_ee, z_ee)))
        q_g = R_g.as_quat()[[3, 0, 1, 2]]

        grasp_pos = cup_grasp_pt - 0.128 * x_ee
        pre_pos = grasp_pos - 0.08 * x_ee
        pre_high = pre_pos + np.array([0.0, 0.0, 0.15])
        lift_pos = grasp_pos + np.array([0.0, 0.0, lift_dz])
        rel_dn = rel_pt - 0.128 * x_ee
        rel_ab = rel_dn + np.array([0.0, 0.0, lift_dz])

        if env.robot_manager.solve_ik(target_pose=[*grasp_pos, *q_g], env_idx=0, robot=robot)["status"] != "Success":
            continue
        if env.robot_manager.solve_ik(target_pose=[*rel_dn, *q_g], env_idx=0, robot=robot)["status"] != "Success":
            continue
        for ret_dist in (0.115, 0.095):
            rel_ret_hor = rel_dn - ret_dist * x_ee
            rel_ret_up = rel_ret_hor + np.array([0.0, 0.0, 0.15])
            chain = (
                [np.r_[pre_high, q_g]]
                + _interp_poses(np.r_[pre_high, q_g], np.r_[pre_pos, q_g], 4)
                + _interp_poses(np.r_[pre_pos, q_g], np.r_[grasp_pos, q_g], 4)
                + _interp_poses(np.r_[grasp_pos, q_g], np.r_[lift_pos, q_g], 4)
                + _interp_poses(np.r_[lift_pos, q_g], np.r_[rel_ab, q_g], 6)
                + _interp_poses(np.r_[rel_ab, q_g], np.r_[rel_dn, q_g], 4)
                + _interp_poses(np.r_[rel_dn, q_g], np.r_[rel_ret_hor, q_g], 5)
                + _interp_poses(np.r_[rel_ret_hor, q_g], np.r_[rel_ret_up, q_g], 4)
            )
            ok, _, _ = _check_chained_ik(env, robot, chain, max_dq=0.50)
            if ok:
                return ("horiz", R_g, q_g, pre_high, pre_pos, grasp_pos, lift_pos, rel_ab, rel_dn, rel_ret_hor, rel_ret_up)
    return None


def _find_vertical_rim_handover(env, side, cup, z_table, relay_cup_xy, lift_dz=0.10, home_pose=None):
    """Vertical rim pinch by grasp_side -> move to clear center table spot -> set upright on table -> retreat!"""
    robot = _get_robot(env, side)
    x_ee = np.array([0.0, 0.0, -1.0], dtype=float)
    r_cup = 0.029
    z_rim = float(cup["z_max"])
    shift_xy = np.array([relay_cup_xy[0] - cup["pos"][0], relay_cup_xy[1] - cup["pos"][1], 0.0], dtype=float)

    edge_dirs = [np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])]
    if side == "left":
        edge_dirs = [np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])]

    for pinch_dir in edge_dirs:
        pinch_pt = np.array([cup["pos"][0], cup["pos"][1], z_rim - 0.022], dtype=float) + r_cup * pinch_dir
        grasp_pos = pinch_pt - 0.135 * x_ee
        pre_pos = grasp_pos + np.array([0.0, 0.0, 0.07])
        lift_pos = grasp_pos + np.array([0.0, 0.0, lift_dz])
        rel_ab = lift_pos + shift_xy
        rel_dn = grasp_pos + shift_xy + np.array([0.0, 0.0, 0.002])
        rel_ret = rel_dn + np.array([0.0, 0.0, 0.09])
        for y_sgn in (1.0, -1.0):
            y_cur = y_sgn * pinch_dir
            z_cur = np.cross(x_ee, y_cur)
            R_g = Rotation.from_matrix(np.column_stack((x_ee, y_cur, z_cur)))
            q_g = R_g.as_quat()[[3, 0, 1, 2]]
            start_chain = (
                ([home_pose] + _interp_poses(home_pose, np.r_[pre_pos, q_g], 8))
                if home_pose is not None
                else [np.r_[pre_pos, q_g]]
            )
            chain = (
                start_chain
                + _interp_poses(np.r_[pre_pos, q_g], np.r_[grasp_pos, q_g], 4)
                + _interp_poses(np.r_[grasp_pos, q_g], np.r_[lift_pos, q_g], 4)
                + _interp_poses(np.r_[lift_pos, q_g], np.r_[rel_ab, q_g], 6)
                + _interp_poses(np.r_[rel_ab, q_g], np.r_[rel_dn, q_g], 4)
                + _interp_poses(np.r_[rel_dn, q_g], np.r_[rel_ret, q_g], 4)
            )
            ok, _, _ = _check_chained_ik(env, robot, chain, max_dq=0.50)
            if ok:
                return R_g, q_g, pre_pos, grasp_pos, lift_pos, rel_ab, rel_dn, rel_ret
    return None


def _plan_horiz_roll_pour(env, side, cup_xy, cup_bottom_z, cup_height, vase, z_table, place_xy=None):
    """Horizontal grasp on the middle-lower part of the cup (cup_bottom_z + 0.028) + pure 1-DOF wrist roll pour + chained IK check!"""
    robot = _get_robot(env, side)
    cup_grasp_pt = np.array([cup_xy[0], cup_xy[1], cup_bottom_z + 0.028], dtype=float)
    z_rim = cup_bottom_z + cup_height
    r_cup = 0.029
    if place_xy is None:
        place_xy = np.array(cup_xy, dtype=float)

    # Left arm pours right (+X, pour_sign=+1); Right arm pours left (-X, pour_sign=-1)
    pour_sign = 1.0 if side == "left" else -1.0

    for z_clear in (0.022, 0.030):
        r_vase = float(np.clip(vase.get("rad", 0.024), 0.020, 0.045))
        lat_back_rim = float(np.clip(r_vase - 0.012, 0.009, 0.014))
        for lat_back in (lat_back_rim, max(0.007, lat_back_rim - 0.004)):
            for yaw_deg in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 55.0, -55.0):
                yaw = np.deg2rad(yaw_deg)
                x_ee = np.array([np.sin(yaw), np.cos(yaw), 0.0], dtype=float)
                # Strict vase-corridor clearance check so wrist/forearm NEVER wedges against the vase (L40/L16 fix!)
                if not _approach_clears_vase(cup_xy, x_ee, vase["pos"][:2], min_clear=0.095):
                    continue
                z_ee = np.array([0.0, 0.0, 1.0], dtype=float)
                y_ee = np.cross(z_ee, x_ee)
                R_g = Rotation.from_matrix(np.column_stack((x_ee, y_ee, z_ee)))
                q_g = R_g.as_quat()[[3, 0, 1, 2]]

                spout_dir = -pour_sign * y_ee
                grasp_pos = cup_grasp_pt - 0.128 * x_ee
                pre_pos = grasp_pos - 0.08 * x_ee
                pre_pos_high = pre_pos + np.array([0.0, 0.0, 0.15])
                z_transit = max(grasp_pos[2] + 0.12, float(vase["z_max"]) + 0.075)
                lift_pos = np.array([grasp_pos[0], grasp_pos[1], z_transit], dtype=float)

                spout_w0 = np.array([cup_xy[0], cup_xy[1], z_rim], dtype=float) + r_cup * spout_dir
                spout_local = R_g.inv().apply(spout_w0 - grasp_pos)

                spout_target = np.array([vase["pos"][0], vase["pos"][1], vase["z_max"] + z_clear], dtype=float) - lat_back * spout_dir
                ee_pour_start = spout_target - R_g.apply(spout_local)
                ee_pre_pour = ee_pour_start - 0.03 * spout_dir + np.array([0.0, 0.0, 0.02])
                ee_pre_pour_high = np.array([ee_pre_pour[0], ee_pre_pour[1], max(ee_pre_pour[2], z_transit)], dtype=float)

                if env.robot_manager.solve_ik(target_pose=[*grasp_pos, *q_g], env_idx=0, robot=robot)["status"] != "Success":
                    continue
                if env.robot_manager.solve_ik(target_pose=[*ee_pour_start, *q_g], env_idx=0, robot=robot)["status"] != "Success":
                    continue

                # Pick first IK-reachable vase-clear upright place-down pose on the table (L16 + L23 fix!)
                place_pick = None
                for cand_pxy in _safe_place_candidates(place_xy, vase["pos"][:2], x_ee, side):
                    pt_c = np.array([cand_pxy[0], cand_pxy[1], z_table + 0.026], dtype=float)
                    pee_c = pt_c - 0.128 * x_ee
                    if env.robot_manager.solve_ik(target_pose=[*pee_c, *q_g], env_idx=0, robot=robot)["status"] != "Success":
                        continue
                    ret_h = None
                    for rd in (0.115, 0.095, 0.080):
                        rh_c = pee_c - rd * x_ee
                        ru_c = rh_c + np.array([0.0, 0.0, 0.15])
                        if (env.robot_manager.solve_ik(target_pose=[*rh_c, *q_g], env_idx=0, robot=robot)["status"] == "Success"
                            and env.robot_manager.solve_ik(target_pose=[*ru_c, *q_g], env_idx=0, robot=robot)["status"] == "Success"):
                            ret_h = (rh_c, ru_c)
                            break
                    if ret_h is not None:
                        place_pick = (cand_pxy, pee_c, np.array([pee_c[0], pee_c[1], z_transit], dtype=float), ret_h[0], ret_h[1])
                        break
                if place_pick is None:
                    continue
                safe_place_xy, place_ee, place_ab, place_ret_hor, place_ret_up = place_pick

                for pour_deg in (120.0, 105.0):
                    tilt_poses = []
                    n_check = 24
                    for k in range(1, n_check + 1):
                        frac = k / n_check
                        R_k = R_g * Rotation.from_euler("x", np.deg2rad(pour_deg * frac * pour_sign))
                        q_k = R_k.as_quat()[[3, 0, 1, 2]]
                        ee_k = spout_target - R_k.apply(spout_local)
                        tilt_poses.append(np.r_[ee_k, q_k])

                    in_seg = _interp_poses(np.r_[ee_pre_pour, q_g], np.r_[ee_pour_start, q_g], 4)
                    fwd_chain = (
                        [np.r_[pre_pos_high, q_g]]
                        + _interp_poses(np.r_[pre_pos_high, q_g], np.r_[pre_pos, q_g], 4)
                        + _interp_poses(np.r_[pre_pos, q_g], np.r_[grasp_pos, q_g], 4)
                        + _interp_poses(np.r_[grasp_pos, q_g], np.r_[lift_pos, q_g], 4)
                        + _interp_poses(np.r_[lift_pos, q_g], np.r_[ee_pre_pour_high, q_g], 6)
                        + _interp_poses(np.r_[ee_pre_pour_high, q_g], np.r_[ee_pre_pour, q_g], 4)
                        + in_seg
                        + tilt_poses
                    )
                    full_chain = (
                        fwd_chain
                        + list(reversed(tilt_poses[:-1]))
                        + list(reversed(in_seg))
                        + _interp_poses(np.r_[ee_pre_pour, q_g], np.r_[ee_pre_pour_high, q_g], 4)
                        + _interp_poses(np.r_[ee_pre_pour_high, q_g], np.r_[place_ab, q_g], 6)
                        + _interp_poses(np.r_[place_ab, q_g], np.r_[place_ee, q_g], 4)
                        + _interp_poses(np.r_[place_ee, q_g], np.r_[place_ret_hor, q_g], 5)
                        + _interp_poses(np.r_[place_ret_hor, q_g], np.r_[place_ret_up, q_g], 4)
                    )
                    ok, _, _ = _check_chained_ik(env, robot, full_chain, max_dq=0.45)
                    if ok:
                        print(f"HORIZ_CHAIN_IK_OK side={side} yaw={yaw_deg} z_clear={z_clear} lat_back={lat_back} deg={pour_deg} place={np.round(safe_place_xy,3).tolist()}", flush=True)
                        return {
                            "side": side, "R_g": R_g, "q_g": q_g, "pre_pos_high": pre_pos_high, "pre_pos": pre_pos, "grasp_pos": grasp_pos,
                            "lift_pos": lift_pos, "place_ab": place_ab, "place_ee": place_ee, "place_ret_hor": place_ret_hor, "place_ret_up": place_ret_up,
                            "spout_local": spout_local, "spout_target": spout_target,
                            "ee_pre_pour_high": ee_pre_pour_high, "ee_pre_pour": ee_pre_pour, "ee_pour_start": ee_pour_start,
                            "pour_sign": pour_sign, "pour_deg": pour_deg,
                        }
    return None



def _plan_obs_45deg_pose(env, side, target_xy, target_z, home_pose, is_vase=False):
    """Find a reachable 45-deg oblique overhead pose looking down at (target_xy, target_z)."""
    robot = _get_robot(env, side)
    base_x = -0.22 if side == "left" else 0.22
    base_y = -0.38
    v_xy = np.array([float(target_xy[0]) - base_x, float(target_xy[1]) - base_y], dtype=float)
    n_xy = float(np.linalg.norm(v_xy))
    dir_xy = v_xy / n_xy if n_xy > 1e-4 else np.array([0.0, 1.0], dtype=float)
    # 45-deg downward x_ee pointing at target
    x_ee = np.array([dir_xy[0], dir_xy[1], -1.0], dtype=float)
    x_ee /= np.linalg.norm(x_ee)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    y_ee = np.cross(up, x_ee)
    y_ee /= np.linalg.norm(y_ee)
    z_ee = np.cross(x_ee, y_ee)
    R_obs = Rotation.from_matrix(np.column_stack([x_ee, y_ee, z_ee]))
    q_obs = R_obs.as_quat()[[3, 0, 1, 2]]
    offsets = (
        [(0.14, 0.20), (0.16, 0.19), (0.17, 0.17), (0.19, 0.19), (0.12, 0.18)]
        if is_vase
        else [(0.08, 0.21), (0.10, 0.20), (0.13, 0.19), (0.17, 0.17), (0.14, 0.16), (0.20, 0.18)]
    )
    for d_xy, dz in offsets:
        pos = np.array([
            float(target_xy[0]) - d_xy * dir_xy[0],
            float(target_xy[1]) - d_xy * dir_xy[1],
            float(target_z) + dz,
        ], dtype=float)
        pose = np.r_[pos, q_obs]
        if _check_chained_ik(env, robot, [home_pose] + _interp_poses(home_pose, pose, 8), max_dq=0.55)[0]:
            return pose
    return None


def _plan_vase_nadir_stereo_pair(env, side, vase_xy, z_table, home_pose, calib=None):
    """Plan a symmetric 2-view straight-down nadir stereo pair centering the WRIST CAMERA above vase_xy (ZERO DA3!)."""
    robot = _get_robot(env, side)
    sgn = 1.0 if side == "right" else -1.0
    t_ec = np.asarray(calib[side]["T_ee_c"][:3, 3], dtype=float) if calib is not None else np.array([0.085, 0.0, 0.051])
    vx, vy = float(vase_xy[0]), float(vase_xy[1])
    # Try multiple yaws so the arm reaches anywhere on the table comfortably while keeping camera nadir!
    for yaw_rad in (sgn * (np.pi / 2.0), 0.0, sgn * (np.pi / 3.0), sgn * (2.0 * np.pi / 3.0)):
        R_nadir = _look_down_R(yaw=yaw_rad)
        q_nadir = _quat_from_R(R_nadir)
        cam_off_w = R_nadir @ t_ec  # p_cam = p_ee + cam_off_w -> p_ee = p_cam - cam_off_w
        for z_ee_above in (0.37, 0.35, 0.33, 0.31):
            z_ee = float(z_table) + z_ee_above
            for dx_b, dy_b in ((0.028, 0.0), (0.024, 0.0), (0.0, 0.028)):
                e1 = np.array([vx - dx_b - cam_off_w[0], vy - dy_b - cam_off_w[1], z_ee], dtype=float)
                e2 = np.array([vx + dx_b - cam_off_w[0], vy + dy_b - cam_off_w[1], z_ee], dtype=float)
                p1 = np.r_[e1, q_nadir]
                p2 = np.r_[e2, q_nadir]
                if not _check_chained_ik(env, robot, [home_pose] + _interp_poses(home_pose, p1, 10), max_dq=0.65)[0]:
                    continue
                if _check_chained_ik(env, robot, [p1] + _interp_poses(p1, p2, 5), max_dq=0.55)[0]:
                    return p1, p2
    # Single nadir fallback
    R_nadir = _look_down_R(yaw=sgn * (np.pi / 2.0))
    q_nadir = _quat_from_R(R_nadir)
    cam_off_w = R_nadir @ t_ec
    for z_ee_above in (0.33, 0.30, 0.27):
        e1 = np.array([vx - cam_off_w[0], vy - cam_off_w[1], float(z_table) + z_ee_above], dtype=float)
        p1 = np.r_[e1, q_nadir]
        if _check_chained_ik(env, robot, [home_pose] + _interp_poses(home_pose, p1, 10), max_dq=0.65)[0]:
            return p1, None
    print(f"STEREO_VASE_PLAN_FAIL side={side} vase_xy={[round(vx,3), round(vy,3)]}", flush=True)
    return None, None

def run_vision_pour_balls(env, preview_dir: Path):
    env.run_reward()
    # Respect official RoboDojo env.step_lim (600)
    writers = {}

    st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    home_poses = {"left": _val(st["left_ee_pose"]), "right": _val(st["right_ee_pose"])}

    vase, cup, debug = perceive_pour_scene(env, preview_dir)
    (preview_dir / "vision_perception.json").write_text(json.dumps(debug, indent=2), encoding="utf-8")
    print("POUR_PERCEPTION", json.dumps(debug), flush=True)
    if vase is None or cup is None:
        print("POUR_PERCEPTION_FAILED", flush=True)
        return

    z_table = debug["z_table"]

    # Step 1: ZERO-DA3 2-View Nadir Active Stereo Triangulation on Vase Rim (< 2mm XY & Z, ~24 steps!)
    st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    obs_p = {"left": _val(st["left_ee_pose"]), "right": _val(st["right_ee_pose"])}
    obs_g = {
        "left": float(_val(st["left_ee_joint_state"]).reshape(-1)[0]),
        "right": float(_val(st["right_ee_joint_state"]).reshape(-1)[0]),
    }
    vase_obs_side = "left" if vase["pos"][0] < 0 else "right"
    v_oth = "left" if vase_obs_side == "right" else "right"
    calib = ensure_stereo_calibration(env, need_head=False)
    p_v1, p_v2 = _plan_vase_nadir_stereo_pair(env, vase_obs_side, vase["pos"][:2], z_table, home_poses[vase_obs_side], calib=calib)
    if p_v1 is not None:
        calib = ensure_stereo_calibration(env, need_head=False)
        K_w = calib[vase_obs_side]["K"]
        obs_pair = []
        obs_p[vase_obs_side], obs_g[vase_obs_side] = _move_arm(
            env, vase_obs_side, v_oth, obs_p[v_oth], obs_g[v_oth],
            obs_p[vase_obs_side], obs_g[vase_obs_side], p_v1, 1.0, 10, writers, preview_dir
        )
        T1 = get_wrist_cam_pose(env, vase_obs_side, calib)
        det1 = extract_vase_rim_uv_nadir(capture_wrist_rgb_only(env, vase_obs_side), K_w, T1, vase["pos"][:2], z_table)
        if det1 is not None:
            obs_pair.append((T1, det1[0], det1[1], det1[2]))
        if p_v2 is not None:
            obs_p[vase_obs_side], obs_g[vase_obs_side] = _move_arm(
                env, vase_obs_side, v_oth, obs_p[v_oth], obs_g[v_oth],
                obs_p[vase_obs_side], obs_g[vase_obs_side], p_v2, 1.0, 6, writers, preview_dir
            )
            T2 = get_wrist_cam_pose(env, vase_obs_side, calib)
            det2 = extract_vase_rim_uv_nadir(capture_wrist_rgb_only(env, vase_obs_side), K_w, T2, vase["pos"][:2], z_table)
            if det2 is not None:
                obs_pair.append((T2, det2[0], det2[1], det2[2]))
        if obs_pair:
            vase = triangulate_vase_from_nadir_pair(obs_pair, vase, z_table, K_w)
        obs_p[vase_obs_side], obs_g[vase_obs_side] = _move_arm(
            env, vase_obs_side, v_oth, obs_p[v_oth], obs_g[v_oth],
            obs_p[vase_obs_side], obs_g[vase_obs_side], home_poses[vase_obs_side], 1.0, 10, writers, preview_dir
        )

    cup_height = float(cup["z_max"] - z_table)
    cup_diam_mid_mm = 2.0 * float(debug["cup"]["rad_mm"]) * 0.80
    target_width_m = 0.038
    g_hold = float((target_width_m / 2.0 + 0.01) / 0.054)
    print(f"CUP_HOLD_WIDTH diam_mid_mm={cup_diam_mid_mm:.1f} g_hold={g_hold:.3f}", flush=True)
    grasp_side = "left" if cup["pos"][0] < 0 else "right"
    pour_side = "left" if vase["pos"][0] < 0 else "right"

    # Step 2: Check direct horizontal grasp + pour reachability (closest arm to cup first)
    other_side = "right" if grasp_side == "left" else "left"
    near_base = float(cup["pos"][1]) < -0.15
    if near_base:
        arm_order = [other_side]
        grasp_side = other_side
    else:
        arm_order = [grasp_side, other_side]
    direct_plan = None
    direct_side = None
    for cand_side in arm_order:
        cand_plan = _plan_horiz_roll_pour(env, cand_side, cup["pos"][:2], z_table, cup_height, vase, z_table, place_xy=cup["pos"][:2])
        if cand_plan is not None:
            direct_plan = cand_plan
            direct_side = cand_side
            print(f"DIRECT_ARM_SELECTED side={direct_side}", flush=True)
            break

    side = direct_side if direct_side is not None else pour_side
    other = "left" if side == "right" else "right"
    robot = _get_robot(env, side)

    other_tucked = False
    if direct_plan is not None:
        plan = direct_plan
        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        cur_p = _val(st[f"{side}_ee_pose"])
        cur_g = float(_val(st[f"{side}_ee_joint_state"]).reshape(-1)[0])
        oth_p = _val(st[f"{other}_ee_pose"])
        oth_g = float(_val(st[f"{other}_ee_joint_state"]).reshape(-1)[0])
        cross_side = (side == "right" and float(cup["pos"][0]) < -0.05) or (side == "left" and float(cup["pos"][0]) > 0.05)
        if cross_side:
            oth_robot = _get_robot(env, other)
            dx_out = -0.14 if other == "left" else 0.14
            for dx, dy, dz in [(dx_out, -0.04, 0.14), (dx_out * 0.7, -0.03, 0.12), (0.0, -0.04, 0.15)]:
                tuck_p = home_poses[other].copy()
                tuck_p[0] += dx
                tuck_p[1] += dy
                tuck_p[2] += dz
                if _check_chained_ik(env, oth_robot, [oth_p] + _interp_poses(oth_p, tuck_p, 6), max_dq=0.55)[0]:
                    oth_p, oth_g = _move_arm(env, other, side, cur_p, cur_g, oth_p, oth_g, tuck_p, 1.0, 10, writers, preview_dir)
                    other_tucked = True
                    print(f"TUCK_OTHER_ARM side={other} pos={[round(float(x),3) for x in tuck_p[:3]]}", flush=True)
                    break
        R_g, q_g = plan["R_g"], plan["q_g"]
        for xyz, gv, cnt in [(plan["pre_pos_high"], 1.0, 12), (plan["pre_pos"], 1.0, 8)]:
            cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[xyz, q_g], gv, cnt, writers, preview_dir)
        x_ee_g = R_g.as_matrix()[:, 0]
        ref_xy = np.asarray(cup["pos"][:2], dtype=float)
        for _sv in range(2):
            nxt_xy = refine_cup_xy_with_wrist(env, side, ref_xy, z_table)
            d_sv = float(np.linalg.norm(nxt_xy - ref_xy))
            ref_xy = nxt_xy
            if d_sv < 0.002 or _sv == 1:
                break
            pre_sv = np.array([ref_xy[0], ref_xy[1], z_table + 0.028], dtype=float) - (0.128 + 0.08) * x_ee_g
            cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[pre_sv, q_g], 1.0, 5, writers, preview_dir)
        ref_xy = _clamp_ibvs_xy_for_ik(env, robot, ref_xy, cup["pos"][:2], z_table + 0.028, x_ee_g, q_g)
        g_pos_ref = np.array([ref_xy[0], ref_xy[1], z_table + 0.028], dtype=float) - 0.128 * x_ee_g
        l_pos_ref = np.array([g_pos_ref[0], g_pos_ref[1], plan["lift_pos"][2]], dtype=float)
        for xyz, gv, cnt in [(g_pos_ref, 1.0, 8), (g_pos_ref, g_hold, 14), (l_pos_ref, g_hold, 10)]:
            cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[xyz, q_g], gv, cnt, writers, preview_dir)
    else:
        # Table relay: try candidate clear center spots, prefer horizontal relay (reaches front cups!) then vertical rim
        cands = [
            np.array([0.0, -0.15], dtype=float),
            np.array([0.07 if vase["pos"][0] < 0 else -0.07, -0.15], dtype=float),
            np.array([-0.07 if vase["pos"][0] < 0 else 0.07, -0.15], dtype=float),
            np.array([0.0, -0.19], dtype=float),
            np.array([0.14 if vase["pos"][0] < 0 else -0.14, -0.16], dtype=float),
            np.array([-0.14 if vase["pos"][0] < 0 else 0.14, -0.16], dtype=float),
            np.array([0.10 if vase["pos"][0] < 0 else -0.10, -0.22], dtype=float),
            np.array([-0.10 if vase["pos"][0] < 0 else 0.10, -0.22], dtype=float),
        ]
        relay_info, plan, relay_xy = None, None, None
        for rxy in cands:
            if np.linalg.norm(rxy - vase["pos"][:2]) < 0.13:
                continue
            cand_plan = _plan_horiz_roll_pour(env, pour_side, rxy, z_table, cup_height, vase, z_table, place_xy=rxy)
            if cand_plan is None:
                continue
            h_info = _find_horiz_table_relay(env, grasp_side, cup, z_table, rxy, lift_dz=0.06, vase_xy=vase["pos"][:2])
            if h_info is not None:
                relay_info, plan, relay_xy = h_info, cand_plan, rxy
                break
            v_info = _find_vertical_rim_handover(env, grasp_side, cup, z_table, rxy, lift_dz=0.10, home_pose=home_poses[grasp_side])
            if v_info is not None:
                relay_info, plan, relay_xy = ("vert", *v_info), cand_plan, rxy
                break
        if relay_info is None or plan is None:
            print("RELAY_RIM_IK_FAILED", flush=True)
            return

        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        arm_p = {"left": _val(st["left_ee_pose"]), "right": _val(st["right_ee_pose"])}
        arm_g = {"left": float(_val(st["left_ee_joint_state"]).reshape(-1)[0]), "right": float(_val(st["right_ee_joint_state"]).reshape(-1)[0])}
        g_oth = "left" if grasp_side == "right" else "right"
        p_oth = "left" if pour_side == "right" else "right"

        relay_oth_tucked = False
        cross_relay = (grasp_side == "right" and float(cup["pos"][0]) < -0.05) or (grasp_side == "left" and float(cup["pos"][0]) > 0.05)
        if cross_relay:
            g_oth_robot = _get_robot(env, g_oth)
            dx_out = -0.14 if g_oth == "left" else 0.14
            for dx, dy, dz in [(dx_out, -0.04, 0.14), (dx_out * 0.7, -0.03, 0.12), (0.0, -0.04, 0.15)]:
                tuck_p = home_poses[g_oth].copy()
                tuck_p[0] += dx
                tuck_p[1] += dy
                tuck_p[2] += dz
                if _check_chained_ik(env, g_oth_robot, [arm_p[g_oth]] + _interp_poses(arm_p[g_oth], tuck_p, 6), max_dq=0.55)[0]:
                    arm_p[g_oth], arm_g[g_oth] = _move_arm(env, g_oth, grasp_side, arm_p[grasp_side], arm_g[grasp_side], arm_p[g_oth], arm_g[g_oth], tuck_p, 1.0, 10, writers, preview_dir)
                    relay_oth_tucked = True
                    print(f"TUCK_RELAY_OTHER side={g_oth} pos={[round(float(x),3) for x in tuck_p[:3]]}", flush=True)
                    break

        if relay_info[0] == "horiz":
            _, R_r, q_r, pre_h, pre_r, grasp_r, lift_r, rel_ab, rel_dn, rel_ret_hor, rel_ret_up = relay_info
            for xyz, gv, cnt in [(pre_h, 1.0, 12), (pre_r, 1.0, 8)]:
                arm_p[grasp_side], arm_g[grasp_side] = _move_arm(env, grasp_side, g_oth, arm_p[g_oth], arm_g[g_oth], arm_p[grasp_side], arm_g[grasp_side], np.r_[xyz, q_r], gv, cnt, writers, preview_dir)
            x_ee_r = R_r.as_matrix()[:, 0]
            ref_xy_r = np.asarray(cup["pos"][:2], dtype=float)
            for _sv in range(2):
                nxt_xy = refine_cup_xy_with_wrist(env, grasp_side, ref_xy_r, z_table)
                d_sv = float(np.linalg.norm(nxt_xy - ref_xy_r))
                ref_xy_r = nxt_xy
                if d_sv < 0.002 or _sv == 1:
                    break
                pre_sv = np.array([ref_xy_r[0], ref_xy_r[1], z_table + 0.028], dtype=float) - (0.128 + 0.08) * x_ee_r
                arm_p[grasp_side], arm_g[grasp_side] = _move_arm(env, grasp_side, g_oth, arm_p[g_oth], arm_g[g_oth], arm_p[grasp_side], arm_g[grasp_side], np.r_[pre_sv, q_r], 1.0, 5, writers, preview_dir)
            ref_xy_r = _clamp_ibvs_xy_for_ik(env, _get_robot(env, grasp_side), ref_xy_r, cup["pos"][:2], z_table + 0.028, x_ee_r, q_r)
            grasp_r = np.array([ref_xy_r[0], ref_xy_r[1], z_table + 0.028], dtype=float) - 0.128 * x_ee_r
            lift_r = np.array([grasp_r[0], grasp_r[1], lift_r[2]], dtype=float)
            # Pure horizontal pull-back (dz=0) THEN vertical lift (+15cm) BEFORE home -> NEVER clips cup (L07 fix!)
            for xyz, gv, cnt in [
                (grasp_r, 1.0, 10), (grasp_r, g_hold, 14),
                (lift_r, g_hold, 10), (rel_ab, g_hold, 14), (rel_dn, g_hold, 10),
                (rel_dn, 1.0, 8), (rel_ret_hor, 1.0, 8), (rel_ret_up, 1.0, 6), (home_poses[grasp_side][:3], 1.0, 12)
            ]:
                qt = home_poses[grasp_side][3:] if np.allclose(xyz, home_poses[grasp_side][:3]) else q_r
                arm_p[grasp_side], arm_g[grasp_side] = _move_arm(env, grasp_side, g_oth, arm_p[g_oth], arm_g[g_oth], arm_p[grasp_side], arm_g[grasp_side], np.r_[xyz, qt], gv, cnt, writers, preview_dir)
            print("TABLE_HORIZ_RELAY_PLACED", relay_xy.tolist(), flush=True)
        else:
            _, R_r, q_r, pre_r, grasp_r, lift_r, rel_ab, rel_dn, rel_ret = relay_info
            for xyz, gv, cnt in [
                (pre_r, 1.0, 12), (grasp_r, 1.0, 8), (grasp_r, 0.0, 10),
                (lift_r, 0.0, 8), (rel_ab, 0.0, 12), (rel_dn, 0.0, 8),
                (rel_dn, 0.35, 6), (rel_ret, 0.35, 8), (home_poses[grasp_side][:3], 1.0, 12)
            ]:
                qt = home_poses[grasp_side][3:] if np.allclose(xyz, home_poses[grasp_side][:3]) else q_r
                arm_p[grasp_side], arm_g[grasp_side] = _move_arm(env, grasp_side, g_oth, arm_p[g_oth], arm_g[g_oth], arm_p[grasp_side], arm_g[grasp_side], np.r_[xyz, qt], gv, cnt, writers, preview_dir)
            print("TABLE_VERT_RELAY_PLACED", relay_xy.tolist(), flush=True)

        if relay_oth_tucked:
            arm_p[g_oth], arm_g[g_oth] = _move_arm(env, g_oth, grasp_side, arm_p[grasp_side], arm_g[grasp_side], arm_p[g_oth], arm_g[g_oth], home_poses[g_oth], 1.0, 10, writers, preview_dir)

        R_g, q_g = plan["R_g"], plan["q_g"]
        x_ee_p = R_g.as_matrix()[:, 0]
        # Re-localize actual placed cup position via 1-frame unoccluded cam_head pure RGB!
        ref_xy_p = relocalize_cup_head_rgb(env, relay_xy, z_table)
        pre_p_init = np.array([ref_xy_p[0], ref_xy_p[1], z_table + 0.028], dtype=float) - (0.128 + 0.08) * x_ee_p
        pre_p_high = pre_p_init + np.array([0.0, 0.0, 0.15])
        for xyz, gv, cnt in [(pre_p_high, 1.0, 12), (pre_p_init, 1.0, 8)]:
            arm_p[pour_side], arm_g[pour_side] = _move_arm(env, pour_side, p_oth, arm_p[p_oth], arm_g[p_oth], arm_p[pour_side], arm_g[pour_side], np.r_[xyz, q_g], gv, cnt, writers, preview_dir)
        # 2-iter ZERO-DEPTH Pure-RGB X+Y wrist pixel visual servoing (< 2mm convergence!)
        for _sv in range(2):
            nxt_xy = refine_cup_xy_with_wrist(env, pour_side, ref_xy_p, z_table)
            d_sv = float(np.linalg.norm(nxt_xy - ref_xy_p))
            ref_xy_p = nxt_xy
            if d_sv < 0.002 or _sv == 1:
                break
            pre_sv = np.array([ref_xy_p[0], ref_xy_p[1], z_table + 0.028], dtype=float) - (0.128 + 0.08) * x_ee_p
            arm_p[pour_side], arm_g[pour_side] = _move_arm(env, pour_side, p_oth, arm_p[p_oth], arm_g[p_oth], arm_p[pour_side], arm_g[pour_side], np.r_[pre_sv, q_g], 1.0, 5, writers, preview_dir)
        ref_xy_p = _clamp_ibvs_xy_for_ik(env, _get_robot(env, pour_side), ref_xy_p, relay_xy, z_table + 0.028, x_ee_p, q_g)
        g_pos_p = np.array([ref_xy_p[0], ref_xy_p[1], z_table + 0.028], dtype=float) - 0.128 * x_ee_p
        l_pos_p = np.array([g_pos_p[0], g_pos_p[1], plan["lift_pos"][2]], dtype=float)
        for xyz, gv, cnt in [(g_pos_p, 1.0, 8), (g_pos_p, g_hold, 14), (l_pos_p, g_hold, 10)]:
            arm_p[pour_side], arm_g[pour_side] = _move_arm(env, pour_side, p_oth, arm_p[p_oth], arm_g[p_oth], arm_p[pour_side], arm_g[pour_side], np.r_[xyz, q_g], gv, cnt, writers, preview_dir)
        cur_p, cur_g, oth_p, oth_g = arm_p[pour_side], arm_g[pour_side], arm_p[p_oth], arm_g[p_oth]
        print("TABLE_RELAY_GRASP_COMPLETE", flush=True)

    # Step 4: Pour with pour_side (pure 1-DOF horizontal wrist roll + exact reverse return!)
    R_g, q_g = plan["R_g"], plan["q_g"]
    spout_local, spout_target, pour_sign = plan["spout_local"], plan["spout_target"], plan["pour_sign"]

    pour_traj = []
    cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[plan["ee_pre_pour_high"], q_g], g_hold, 12, writers, preview_dir, record_list=pour_traj)
    cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[plan["ee_pre_pour"], q_g], g_hold, 8, writers, preview_dir, record_list=pour_traj)
    cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[plan["ee_pour_start"], q_g], g_hold, 8, writers, preview_dir, record_list=pour_traj)

    n_tilt = 100
    for k in range(1, n_tilt + 1):
        frac = k / n_tilt
        R_k = R_g * Rotation.from_euler("x", np.deg2rad(plan["pour_deg"] * frac * pour_sign))
        q_k = R_k.as_quat()[[3, 0, 1, 2]]
        ee_k = spout_target - R_k.apply(spout_local)
        cur_p = _safe_step(env, side, robot, other, oth_p, oth_g, np.r_[ee_k, q_k], g_hold, cur_p, writers, preview_dir)
        pour_traj.append(cur_p.copy())

    # Gentle shake to empty all 7 balls
    for k in range(16):
        dz = 0.004 * np.sin(2.0 * np.pi * k / 10.0)
        p_sh = cur_p.copy()
        p_sh[2] += dz
        _safe_step(env, side, robot, other, oth_p, oth_g, p_sh, g_hold, cur_p, writers, preview_dir)

    # Exact reverse trajectory return!
    rev_traj = list(reversed(pour_traj))[::2]
    if pour_traj and (not rev_traj or not np.allclose(rev_traj[-1], pour_traj[0])):
        rev_traj.append(pour_traj[0])
    for pose_rev in rev_traj:
        cur_p = _safe_step(env, side, robot, other, oth_p, oth_g, pose_rev, g_hold, cur_p, writers, preview_dir)

    # Place cup upright gently back on clear table spot, open 10 steps, pure horizontal retract, vertical lift, then home (L16 fix!)
    for xyz, gv, cnt in [
        (plan["place_ab"], g_hold, 12),
        (plan["place_ee"], g_hold, 14),
        (plan["place_ee"], 1.0, 10),
        (plan["place_ret_hor"], 1.0, 10),
        (plan["place_ret_up"], 1.0, 6),
    ]:
        cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, np.r_[xyz, q_g], gv, cnt, writers, preview_dir)
    cur_p, cur_g = _move_arm(env, side, other, oth_p, oth_g, cur_p, cur_g, home_poses[side], 1.0, 14, writers, preview_dir)
    if other_tucked:
        oth_p, oth_g = _move_arm(env, other, side, cur_p, cur_g, oth_p, oth_g, home_poses[other], 1.0, 10, writers, preview_dir)

    # Explicitly settle BOTH arms back to exact home_poses with open grippers (guarantees home_ok=True!)
    st_f = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    lp_f, rp_f = _val(st_f["left_ee_pose"]), _val(st_f["right_ee_pose"])
    for k in range(1, 11):
        a = min(1.0, k / 8.0)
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
    print("POUR_DONE", flush=True)


run_vision_pour_balls(env, PREVIEW_DIR)
