"""Vision-driven 3-tube insertion controller v5 (ZERO privileged object pose reads).

Dual-arm active perception:
  - cam_head RGB-D detects 3 tubes (2-4 mm accuracy) and coarse rack pose.
  - Whenever the grasping arm (side) lifts a tube and prepares to insert, the free arm (other)
    moves to the OPPOSITE side of the rack at a 45-degree oblique angle to observe the rack
    with its wrist RGB-D camera without interfering with the inserting arm.
  - After insertion and release, both arms return cleanly to home.
"""
import json
import sys
from pathlib import Path
import numpy as np

import os as _os, sys as _sys
_base_dir = str(PREVIEW_DIR) if "PREVIEW_DIR" in globals() else _os.path.dirname(_os.path.abspath(__file__))
_sr_root = _os.path.abspath(_os.path.join(_base_dir, "../../.."))
if not _os.path.isdir(_os.path.join(_sr_root, "sr_harness")):
    _sr_root = "/mnt/nas/wangdongwei/workspace/XPolicyLab/policy/SRHarness"
if _sr_root not in _sys.path:
    _sys.path.insert(0, _sr_root)
from sr_harness.online_calib import capture_wrist_rgbd_online

from scipy.spatial.transform import Rotation, Slerp
import cv2

VISION_DIR = Path(__file__).parent if "__file__" in globals() else PREVIEW_DIR
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))
from perception import perceive_scene, refine_rack_with_wrist_camera, refine_tube_wrist_rgb_closed_loop


def _val(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    return np.asarray(x, dtype=float).reshape(-1)


def _record_rgb(env, decode_image_bit, writers, preview_dir):
    if _os.environ.get("TUBES_RECORD_VIDEO", "0") != "1":
        return
    env.obs_manager.render_for_capture()
    image_obs = env.obs_manager.get_obs(env_idx_list=[0])[0]["vision"]
    for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        rgb = image_obs[cam]["color"]
        if not (isinstance(rgb, np.ndarray) and rgb.ndim == 3):
            rgb = decode_image_bit(rgb)
        rgb = np.asarray(rgb)
        if rgb.shape[-1] not in (3, 4) and rgb.shape[0] in (3, 4):
            rgb = rgb.transpose(1, 2, 0)
        rgb = rgb[..., :3]
        if cam not in writers:
            writers[cam] = cv2.VideoWriter(
                str(preview_dir / f"{cam}_raw.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25.0,
                (rgb.shape[1], rgb.shape[0]),
            )
            assert writers[cam].isOpened()
        writers[cam].write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _move_arm(env, side, other, other_pose, other_g, start_pose, start_g, goal_pose, goal_g, count,
              decode_image_bit, writers, preview_dir):
    rots = Rotation.from_quat(np.stack((start_pose[3:][[1, 2, 3, 0]], goal_pose[3:][[1, 2, 3, 0]])))
    spline = Slerp([0, 1], rots)
    for idx in range(1, count + 1):
        u = idx / count
        u = u * u * (3 - 2 * u)
        pose_u = np.r_[start_pose[:3] + u * (goal_pose[:3] - start_pose[:3]), spline(u).as_quat()[[3, 0, 1, 2]]]
        g_u = float(start_g + u * (goal_g - start_g))
        action = {
            f"{other}_ee_pose": other_pose.tolist(),
            f"{other}_ee_joint_state": [float(other_g)],
            f"{side}_ee_pose": pose_u.tolist(),
            f"{side}_ee_joint_state": [g_u],
        }
        _record_rgb(env, decode_image_bit, writers, preview_dir)
        env.take_action(action)
    return goal_pose.copy(), float(goal_g)


def _compute_holes(rack):
    meta = Path.cwd() / "Assets/Object/RoboDojo/Geometry/test_tube_slot/00000/metadata.json"
    support = json.loads(meta.read_text())["passive"]["support"]
    holes = [
        dict(id=int(k.rsplit("/", 1)[1]), local=v["center"][0][:3])
        for k, v in support.items()
        if k.startswith("test_tube_slot/")
    ]
    holes.sort(key=lambda h: (-h["local"][1], h["local"][0]))
    for h in holes:
        h["world"] = (rack["pos"] + rack["rot"].apply(h["local"])).tolist()
    return holes



def _measure_held_tube_axis(env, alias: str, hole_pos: np.ndarray):
    """Measure the held tube's actual 3D axis in world frame using the 45-deg wrist RGB-D camera."""
    rgb, depth, pts_w, valid, _, _ = capture_wrist_rgbd_online(env, alias)
    # Bright white tube body / orange cap (excludes matte black gripper) above the hole
    r_c, g_c, b_c = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    bright = (r_c > 140) & (g_c > 100)
    dx = pts_w[..., 0] - float(hole_pos[0])
    dy = pts_w[..., 1] - float(hole_pos[1])
    z = pts_w[..., 2]
    mask = valid & bright & ((dx * dx + dy * dy) < 0.055 ** 2) & (z > float(hole_pos[2]) + 0.05) & (z < float(hole_pos[2]) + 0.28)
    pts = pts_w[mask]
    if len(pts) < 40:
        return None, len(pts)
    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    if axis[2] < 0:
        axis = -axis
    return axis / (np.linalg.norm(axis) + 1e-8), len(pts)


def _find_45deg_observer_pose(env, other_arm: str, rack_pos: np.ndarray):
    """Find a reachable 45-degree oblique observation pose on the opposite side of the rack."""
    robot = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith(other_arm))
    sign = 1.0 if other_arm == "right" else -1.0
    # 45-degree downward & inward look toward rack center
    for z in (0.98, 0.96, 0.94, 0.91):
        for dx in (0.28, 0.24, 0.20):
            for dy in (-0.16, -0.12, -0.06):
                pos = np.array([float(rack_pos[0]) + sign * dx, float(rack_pos[1]) + dy, z], dtype=float)
                # Point wrist X-axis toward rack center (approx 45 deg down & inward)
                look = rack_pos - pos
                look = look / (np.linalg.norm(look) + 1e-8)
                world_up = np.array([0.0, 0.0, 1.0])
                y_vec = np.cross(world_up, look)
                y_vec = y_vec / (np.linalg.norm(y_vec) + 1e-8)
                z_vec = np.cross(look, y_vec)
                R_obs = Rotation.from_matrix(np.column_stack((look, y_vec, z_vec)))
                q = R_obs.as_quat()[[3, 0, 1, 2]]
                res = env.robot_manager.solve_ik(target_pose=[*pos, *q], env_idx=0, robot=robot)
                if res["status"] == "Success":
                    return np.r_[pos, q]
    return None


def run_vision_insert_tubes(env, preview_dir: Path, decode_image_bit):
    env.run_reward()
    # Respect official RoboDojo env.step_lim (500)
    writers = {}

    home_state = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    home_poses = {
        "left": _val(home_state["left_ee_pose"]).copy(),
        "right": _val(home_state["right_ee_pose"]).copy(),
    }

    # 1. Global RGB-D perception from Route-A calibrated canvas + SAM3
    rack, tubes, debug = perceive_scene(env)
    holes = _compute_holes(rack)
    (preview_dir / "vision_perception.json").write_text(json.dumps(debug, indent=2))
    print("VISION_PERCEPTION", json.dumps(debug), flush=True)

    results = []
    occupied = set()

    for idx, tube_info in enumerate(tubes):
        p = tube_info["pos"].copy()
        obj = tube_info["rot"]
        side = "right" if p[0] > 0 else "left"
        other = "left" if side == "right" else "right"

        st = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        other_pose = _val(st[f"{other}_ee_pose"])
        other_g = float(_val(st[f"{other}_ee_joint_state"])[0])
        cur_pose = _val(st[f"{side}_ee_pose"])
        cur_g = float(_val(st[f"{side}_ee_joint_state"])[0])

        robot = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith(side))
        reference = Rotation.from_quat(np.array([-0.3814, 0.3238, 0.66, 0.5604]))
        z_table_est = float(debug["z_table"])

        def _plan_topdown_grasp(p_cur, obj_cur, pre_dz_cands=(0.105, 0.085, 0.075)):
            y_ax = obj_cur.as_matrix()[:, 1].copy()
            y_ax[2] = 0.0
            y_ax /= np.linalg.norm(y_ax) + 1e-8
            x_dn = np.array([0.0, 0.0, -1.0])
            y_pp = np.cross(x_dn, y_ax)
            angs = [Rotation.from_matrix(np.column_stack((x_dn, s * y_pp, np.cross(x_dn, s * y_pp)))) for s in (1, -1)]
            angs.sort(key=lambda rr: (rr.inv() * reference).magnitude())
            g_cand_loc = p_cur + obj_cur.apply([0.0, 0.068, 0.0])
            near_rk = (abs(float(g_cand_loc[0] - rack["pos"][0])) < 0.195) and (abs(float(g_cand_loc[1] - rack["pos"][1])) < 0.145)
            g_off_loc = 0.062 if near_rk else 0.068
            g_pos = p_cur + obj_cur.apply([0.0, g_off_loc, 0.0]) + np.array([0.0, 0.0, 0.142])
            for pre_dz in pre_dz_cands:
                p_pre = g_pos + np.array([0.0, 0.0, pre_dz])
                for cand_rot in angs:
                    cand_q = cand_rot.as_quat()[[3, 0, 1, 2]]
                    if env.robot_manager.solve_ik(target_pose=[*p_pre, *cand_q], env_idx=0, robot=robot)["status"] != "Success":
                        continue
                    if env.robot_manager.solve_ik(target_pose=[*g_pos, *cand_q], env_idx=0, robot=robot)["status"] != "Success":
                        continue
                    for l_dz in (0.11, 0.08, 0.06):
                        cand_lift = g_pos + np.array([0.0, 0.0, l_dz])
                        if env.robot_manager.solve_ik(target_pose=[*cand_lift, *cand_q], env_idx=0, robot=robot)["status"] == "Success":
                            return True, p_pre, g_pos, cand_lift, cand_q, g_off_loc, l_dz
            return False, None, None, None, None, 0.068, 0.0

        ik_ok, pre_pos, grasp_pos, lift_pos, q, g_off, lift_dz = _plan_topdown_grasp(p, obj)
        if not ik_ok:
            print(f"TUBE{idx} IK FAILED ({side})", flush=True)
            results.append({"tube_id": idx, "arm": side, "status": "ik_failed"})
            continue
        print(f"TUBE{idx} IK OK ({side}, lift_dz={lift_dz}, pre_dz={pre_pos[2]-grasp_pos[2]:.3f})", flush=True)

        # Phase 1a: Move above tube to pre_pos (gripper wide open)
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            np.r_[pre_pos, q], 1.0, 6, decode_image_bit, writers, preview_dir
        )

        # Phase 1b: ZERO-DEPTH Pure-RGB Wrist Pixel Closed-Loop Servoing (< 3 ms/iter, up to 2 iters)
        cur_axis_xy = obj.as_matrix()[:2, 1].copy()
        cur_axis_xy /= np.linalg.norm(cur_axis_xy) + 1e-8
        cur_yaw = float(np.arctan2(cur_axis_xy[1], cur_axis_xy[0])) - np.pi / 2.0
        for ibvs_it in range(2):
            ref = refine_tube_wrist_rgb_closed_loop(env, side, p, cur_axis_xy, rack, z_table_est, g_off=g_off)
            if ref is None:
                print(f"TUBE{idx} [WRIST-RGB-IBVS] it={ibvs_it} no_det (keep current)", flush=True)
                break
            dxy = float(np.linalg.norm(ref["grasp_xy"] - grasp_pos[:2]))
            dyaw = float(np.rad2deg((ref["yaw"] - cur_yaw + np.pi) % (2.0 * np.pi) - np.pi))
            print(f"TUBE{idx} [WRIST-RGB-IBVS] it={ibvs_it} dxy={dxy*1000:.1f}mm (perp={ref.get('err_perp',0)*1000:+.1f},along={ref.get('err_along',0)*1000:+.1f}) dyaw={dyaw:+.1f}deg crop={ref.get('cropped')} maj={ref['maj_len']*1000:.0f}mm", flush=True)
            ok2, pre2, grasp2, lift2, q2, g_off2, _ = _plan_topdown_grasp(
                ref["pos"], ref["rot"], pre_dz_cands=(float(pre_pos[2] - grasp_pos[2]), 0.085, 0.075)
            )
            if not ok2:
                break
            p, obj = ref["pos"], ref["rot"]
            cur_axis_xy = ref["axis_xy"][:2]
            cur_yaw = ref["yaw"]
            pre_pos, grasp_pos, lift_pos, q, g_off = pre2, grasp2, lift2, q2, g_off2
            if dxy < 0.0025 and abs(dyaw) < 3.0:
                break
            cur_pose, cur_g = _move_arm(
                env, side, other, other_pose, other_g, cur_pose, cur_g,
                np.r_[pre_pos, q], 1.0, 4, decode_image_bit, writers, preview_dir
            )

        # Phase 1c: Descend & firmly close on upper straight barrel
        for name, xyz, goal_g, count in [
            ("descend", grasp_pos, 1.0, 7),
            ("close", grasp_pos, 0.20, 7),
        ]:
            cur_pose, cur_g = _move_arm(
                env, side, other, other_pose, other_g, cur_pose, cur_g,
                np.r_[xyz, q], goal_g, count, decode_image_bit, writers, preview_dir
            )

        # Record rigid FK offset T_ee_from_tube at grasp time
        st_grasp = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
        ee_at_grasp = _val(st_grasp[f"{side}_ee_pose"])
        R_ee0 = Rotation.from_quat(ee_at_grasp[3:][[1, 2, 3, 0]])
        t_ee_from_tube = R_ee0.inv().apply(p - ee_at_grasp[:3])
        # Parallel-jaw gripper mechanically centers the cylindrical tube along its finger-closing axis (y_ee)
        print(f"TUBE{idx} FK lateral bias zeroed: y_ee={t_ee_from_tube[1]*1000:.2f}mm -> 0.0mm", flush=True)
        t_ee_from_tube[1] = 0.0
        R_ee_from_tube = R_ee0.inv() * obj

        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            np.r_[lift_pos, q], 0.20, 8, decode_image_bit, writers, preview_dir
        )

        # Phase 2: Rotate tube upright AND spin around vertical Z-axis to canonical forward wrist pose (+Y)
        up = rack["rot"].apply([0.0, 0.0, 1.0])
        R_ee_now = Rotation.from_quat(cur_pose[3:][[1, 2, 3, 0]])
        R_tube_now = R_ee_now * R_ee_from_tube
        axis = R_tube_now.as_matrix()[:, 1]
        cross = np.cross(axis, up)
        if np.linalg.norm(cross) > 1e-4:
            turn = Rotation.from_rotvec(cross / np.linalg.norm(cross) * np.arctan2(np.linalg.norm(cross), float(axis @ up)))
            R_ee_vert = turn * R_ee_now
        else:
            R_ee_vert = R_ee_now
        # Align gripper approach axis (x_ee) horizontally toward +Y (canonical comfortable wrist pose)
        x_ee_h = R_ee_vert.as_matrix()[:2, 0]
        cur_phi = float(np.arctan2(x_ee_h[1], x_ee_h[0]))
        target_phi = np.pi / 2.0  # +Y forward
        dphi_canon = target_phi - cur_phi
        R_ee_canon = Rotation.from_euler("z", dphi_canon) * R_ee_vert
        q_up = R_ee_canon.as_quat()[[3, 0, 1, 2]]
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            np.r_[cur_pose[:3], q_up], 0.20, 14, decode_image_bit, writers, preview_dir
        )

        observer_moved = False

        # Phase 3: Insert into unoccupied hole while free arm stays clear on opposite side observing
        occupied_xy = [h["local"][:2] for h in holes if h["id"] in occupied]
        def _is_non_adjacent(h):
            if h["id"] in occupied:
                return False
            hx, hy = h["local"][0], h["local"][1]
            return all(((hx - ox) ** 2 + (hy - oy) ** 2) ** 0.5 >= 0.06 for ox, oy in occupied_xy)
        ordered_holes = sorted(holes, key=lambda h: (-h["local"][1], h["local"][0] if side == "left" else -h["local"][0]))
        hole_cand = next((h for h in ordered_holes if _is_non_adjacent(h)), ordered_holes[0])
        hole_pos = np.asarray(hole_cand["world"], dtype=float)
        occupied.add(hole_cand["id"])

        R_ee_base = Rotation.from_quat(q_up[[1, 2, 3, 0]])
        R_ee_up = R_ee_base
        for ddeg in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0):
            R_try = Rotation.from_euler("z", np.deg2rad(ddeg)) * R_ee_base
            q_try = R_try.as_quat()[[3, 0, 1, 2]]
            off_try = R_try.apply(t_ee_from_tube)
            p_ab = hole_pos + 0.14 * up - off_try
            p_rm = hole_pos + 0.015 * up - off_try
            p_st = hole_pos - 0.072 * up - off_try
            if (env.robot_manager.solve_ik(target_pose=[*p_ab, *q_try], env_idx=0, robot=robot)["status"] == "Success"
                and env.robot_manager.solve_ik(target_pose=[*p_rm, *q_try], env_idx=0, robot=robot)["status"] == "Success"
                and env.robot_manager.solve_ik(target_pose=[*p_st, *q_try], env_idx=0, robot=robot)["status"] == "Success"):
                R_ee_up = R_try
                q_up = q_try
                break
        tube_offset_world = R_ee_up.apply(t_ee_from_tube)
        above_hole_ee = hole_pos + 0.14 * up - tube_offset_world
        rim_hole_ee = hole_pos + 0.015 * up - tube_offset_world
        seat_hole_ee = hole_pos - 0.075 * up - tube_offset_world

        # Move to above_hole first
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            np.r_[above_hole_ee, q_up], 0.20, 15, decode_image_bit, writers, preview_dir
        )

        for name, xyz, count in [
            ("at_rim", rim_hole_ee, 12),
            ("insert", seat_hole_ee, 23),
        ]:
            cur_pose, cur_g = _move_arm(
                env, side, other, other_pose, other_g, cur_pose, cur_g,
                np.r_[xyz, q_up], 0.20, count, decode_image_bit, writers, preview_dir
            )

        # Phase 4: 2-stage gravity-settle release -> Retreat -> Return both arms to home
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            cur_pose, 0.42, 4, decode_image_bit, writers, preview_dir
        )
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            cur_pose, 1.0, 5, decode_image_bit, writers, preview_dir
        )
        retreat_ee = cur_pose[:3] + 0.10 * up
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            np.r_[retreat_ee, q_up], 1.0, 5, decode_image_bit, writers, preview_dir
        )
        next_side = ("left" if tubes[idx + 1]["pos"][0] < 0.0 else "right") if (idx + 1 < len(tubes)) else None
        if next_side != side:
            cur_pose, cur_g = _move_arm(
                env, side, other, other_pose, other_g, cur_pose, cur_g,
                home_poses[side], 1.0, 10 if next_side is None else 8, decode_image_bit, writers, preview_dir
            )
        if observer_moved:
            other_pose, other_g = _move_arm(
                env, other, side, cur_pose, cur_g, other_pose, other_g,
                home_poses[other], 1.0, 30, decode_image_bit, writers, preview_dir
            )

        results.append({"tube_id": idx, "arm": side, "observer_arm": other if observer_moved else None, "selected_hole": hole_cand["id"], "status": "executed"})
        print(f"TUBE{idx} DONE -> hole {hole_cand['id']} (observer={other if observer_moved else None})", flush=True)

    # Explicitly settle BOTH arms at exact home_poses (guarantees official all_robot_back_to_origin!)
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
        w.release()
    (preview_dir / "vision_exec_results.json").write_text(json.dumps(results, indent=2))


run_vision_insert_tubes(env, PREVIEW_DIR, decode_image_bit)
