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
from sr_harness.da3_depth import infer_da3_depth

from scipy.spatial.transform import Rotation, Slerp
import cv2

VISION_DIR = Path(__file__).parent if "__file__" in globals() else PREVIEW_DIR
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))
from perception import perceive_scene, refine_rack_with_wrist_camera


def _val(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    return np.asarray(x, dtype=float).reshape(-1)


def _record_rgb(env, decode_image_bit, writers, preview_dir):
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
    from perception import _resume_all_cameras, backproject_world_points
    from uni_robot_agent.integrations.robodojo.environment.geometry import capture_geometry
    res = capture_geometry(env, slot=0, cameras=[alias], depth_enabled=False, calibration_enabled=True)
    _resume_all_cameras(env)
    f = res[alias]
    rgb = np.asarray(f["rgb"])
    rgb_cam = np.asarray(f["rgb"], dtype=np.uint8)
    depth = infer_da3_depth(rgb_cam).astype(np.float64)
    K = np.asarray(f["intrinsic"], dtype=np.float64)
    T_w_c = np.asarray(f["extrinsic"], dtype=np.float64)
    pts_w, valid = backproject_world_points(depth, K, T_w_c)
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
    env.step_lim = 9000
    writers = {}

    # 1. Global RGB-D perception from cam_head (ZERO get_label_pose!)
    rack, tubes, debug = perceive_scene(env)
    holes = _compute_holes(rack)
    (preview_dir / "vision_perception.json").write_text(json.dumps(debug, indent=2))
    print("VISION_PERCEPTION", json.dumps(debug), flush=True)

    home_state = env.obs_manager.get_obs(env_idx_list=[0])[0]["state"]
    home_poses = {
        "left": _val(home_state["left_ee_pose"]),
        "right": _val(home_state["right_ee_pose"]),
    }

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

        # Top-down grasp pose aligned with tube axis
        y_axis = obj.as_matrix()[:, 1].copy()
        y_axis[2] = 0.0
        y_axis /= np.linalg.norm(y_axis)
        x_down = np.array([0.0, 0.0, -1.0])
        y_perp = np.cross(x_down, y_axis)
        angles = [Rotation.from_matrix(np.column_stack((x_down, s * y_perp, np.cross(x_down, s * y_perp)))) for s in (1, -1)]
        reference = Rotation.from_quat(np.array([-0.3814, 0.3238, 0.66, 0.5604]))
        angles_sorted = sorted(angles, key=lambda rr: (rr.inv() * reference).magnitude())
        g_cand = p + obj.apply([0.0, 0.068, 0.0])
        near_rack = (abs(float(g_cand[0] - rack["pos"][0])) < 0.195) and (abs(float(g_cand[1] - rack["pos"][1])) < 0.145)
        g_off = 0.058 if near_rack else 0.068
        grasp_pos = p + obj.apply([0.0, g_off, 0.0]) + np.array([0.0, 0.0, 0.142])
        pre_pos = grasp_pos + np.array([0.0, 0.0, 0.075])
        robot = next(r for r in env.robot_manager.robot_list if r.type == "target" and r.arm_name.startswith(side))
        ik_ok = False
        q = None
        lift_pos = None
        for cand_rot in angles_sorted:
            cand_q = cand_rot.as_quat()[[3, 0, 1, 2]]
            if env.robot_manager.solve_ik(target_pose=[*pre_pos, *cand_q], env_idx=0, robot=robot)["status"] != "Success":
                continue
            if env.robot_manager.solve_ik(target_pose=[*grasp_pos, *cand_q], env_idx=0, robot=robot)["status"] != "Success":
                continue
            for lift_dz in (0.11, 0.08, 0.06):
                cand_lift = grasp_pos + np.array([0.0, 0.0, lift_dz])
                if env.robot_manager.solve_ik(target_pose=[*cand_lift, *cand_q], env_idx=0, robot=robot)["status"] == "Success":
                    q = cand_q
                    lift_pos = cand_lift
                    ik_ok = True
                    print(f"TUBE{idx} IK OK ({side}, lift_dz={lift_dz})", flush=True)
                    break
            if ik_ok:
                break
        if not ik_ok:
            print(f"TUBE{idx} IK FAILED ({side})", flush=True)
            results.append({"tube_id": idx, "arm": side, "status": "ik_failed"})
            continue

        # Phase 1: Grasp tube
        for name, xyz, goal_g, count in [
            ("approach", pre_pos, 1.0, 30),
            ("descend", grasp_pos, 1.0, 22),
            ("close", grasp_pos, 0.25, 18),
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
            np.r_[lift_pos, q], 0.25, 25, decode_image_bit, writers, preview_dir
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
            np.r_[cur_pose[:3], q_up], 0.25, 40, decode_image_bit, writers, preview_dir
        )

        # Phase 2b: Move FREE arm (other) to opposite side of rack at 45-deg oblique angle to assist localization!
        obs_pose = _find_45deg_observer_pose(env, other, rack["pos"])
        observer_moved = False
        if obs_pose is not None:
            print(f"TUBE{idx} FREE_ARM ({other}) moving to 45-deg observe: {np.round(obs_pose[:3],3).tolist()}", flush=True)
            other_pose, other_g = _move_arm(
                env, other, side, cur_pose, cur_g, other_pose, other_g,
                obs_pose, 1.0, 30, decode_image_bit, writers, preview_dir
            )
            observer_moved = True
            # Refine rack pose using free arm's 45-deg wrist RGB-D view
            rack = refine_rack_with_wrist_camera(env, rack, debug["z_table"], alias=f"{other}_wrist")
            holes = _compute_holes(rack)
            up = rack["rot"].apply([0.0, 0.0, 1.0])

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
            p_st = hole_pos - 0.063 * up - off_try
            if (env.robot_manager.solve_ik(target_pose=[*p_ab, *q_try], env_idx=0, robot=robot)["status"] == "Success"
                and env.robot_manager.solve_ik(target_pose=[*p_rm, *q_try], env_idx=0, robot=robot)["status"] == "Success"
                and env.robot_manager.solve_ik(target_pose=[*p_st, *q_try], env_idx=0, robot=robot)["status"] == "Success"):
                R_ee_up = R_try
                q_up = q_try
                break
        tube_offset_world = R_ee_up.apply(t_ee_from_tube)
        above_hole_ee = hole_pos + 0.14 * up - tube_offset_world
        rim_hole_ee = hole_pos + 0.015 * up - tube_offset_world
        seat_hole_ee = hole_pos - 0.063 * up - tube_offset_world

        # Move to above_hole first
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            np.r_[above_hole_ee, q_up], 0.25, 55, decode_image_bit, writers, preview_dir
        )

        for name, xyz, count in [
            ("at_rim", rim_hole_ee, 40),
            ("insert", seat_hole_ee, 60),
        ]:
            cur_pose, cur_g = _move_arm(
                env, side, other, other_pose, other_g, cur_pose, cur_g,
                np.r_[xyz, q_up], 0.25, count, decode_image_bit, writers, preview_dir
            )

        # Phase 4: 2-stage gravity-settle release -> Retreat -> Return both arms to home
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            cur_pose, 0.42, 10, decode_image_bit, writers, preview_dir
        )
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            cur_pose, 1.0, 20, decode_image_bit, writers, preview_dir
        )
        retreat_ee = cur_pose[:3] + 0.10 * up
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            np.r_[retreat_ee, q_up], 1.0, 25, decode_image_bit, writers, preview_dir
        )
        cur_pose, cur_g = _move_arm(
            env, side, other, other_pose, other_g, cur_pose, cur_g,
            home_poses[side], 1.0, 40, decode_image_bit, writers, preview_dir
        )
        if observer_moved:
            other_pose, other_g = _move_arm(
                env, other, side, cur_pose, cur_g, other_pose, other_g,
                home_poses[other], 1.0, 30, decode_image_bit, writers, preview_dir
            )

        results.append({"tube_id": idx, "arm": side, "observer_arm": other if observer_moved else None, "selected_hole": hole_cand["id"], "status": "executed"})
        print(f"TUBE{idx} DONE -> hole {hole_cand['id']} (observer={other if observer_moved else None})", flush=True)

    for w in writers.values():
        w.release()
    (preview_dir / "vision_exec_results.json").write_text(json.dumps(results, indent=2))


run_vision_insert_tubes(env, PREVIEW_DIR, decode_image_bit)
