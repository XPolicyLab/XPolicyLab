import hashlib
import re
import tempfile
import threading
import time
from pathlib import Path

import curobo
import curobo.runtime
import numpy as np
import torch
import yaml
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Scene
from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose

from robo.kinematics import BASE_POS, BASE_QUAT, FINGER_MAX, LIMITS, mat_to_quat, quat_to_mat

REPO = Path(__file__).resolve().parent.parent
ROBODOJO = REPO.parents[2]
TABLE_Z = 0.765
FINGER_MARGIN = 0.004
ARM_MARGIN = 0.02
STEP_S = 0.04
MAX_JOINT_STEP = 0.05
JOINTS = [f"joint{i}" for i in range(1, 7)]
KIN_KEYS = {"format_version", "base_link", "tool_frames", "collision_link_names", "collision_spheres",
            "collision_sphere_buffer", "extra_collision_spheres", "self_collision_ignore", "self_collision_buffer",
            "asset_root_path", "mesh_link_names", "lock_joints", "extra_links", "cspace", "urdf_path",
            "use_global_cumul", "grasp_contact_link_names"}

curobo.runtime.cuda_graph_reset = True


def robot_model(robodojo=ROBODOJO, limits=LIMITS, max_vel=MAX_JOINT_STEP / STEP_S, table_clear=0.005):
    x5 = Path(robodojo) / "Assets" / "Robots" / "x5"
    urdf = (x5 / "X5A.urdf").read_text()
    for i, (lo, hi) in enumerate(limits, 1):
        urdf = re.sub(rf'(<joint name="joint{i}".*?)<limit [^>]*/>',
                      rf'\g<1><limit lower="{lo}" upper="{hi}" effort="100" velocity="{max_vel}" />',
                      urdf, count=1, flags=re.S)
    path = Path(tempfile.gettempdir()) / f"hpp-x5-{hashlib.sha1(urdf.encode()).hexdigest()[:10]}.urdf"
    path.write_text(urdf)

    kin = yaml.safe_load((x5 / "curobo_tmp.yml").read_text())["robot_cfg"]["kinematics"]
    kin = {k: v for k, v in kin.items() if k in KIN_KEYS}
    kin.update(urdf_path=str(path), asset_root_path=str(x5), format_version=2.0, tool_frames=["link6"])
    spheres = kin["collision_spheres"]
    base = []
    for s in spheres["base_link"]:
        r = min(s["radius"], s["center"][2] - table_clear)
        if r > 0.003:
            base.append({"center": s["center"], "radius": r})
    spheres["base_link"] = base
    fork = Path(curobo.__file__).parent / "content" / "configs" / "robot" / "magicsim_arx_x5.yml"
    fork_spheres = yaml.safe_load(fork.read_text())["robot_cfg"]["kinematics"]["collision_spheres"]
    for link in ("link7", "link8"):
        spheres[link] = fork_spheres[link]
        kin["collision_link_names"] = kin["collision_link_names"] + [link]
        kin["self_collision_buffer"][link] = -0.01
    hand = ["link6", "link7", "link8", "camera_base", "camera"]
    for link in ("link7", "link8"):
        kin["self_collision_ignore"][link] = [h for h in hand if h != link]
    for link in ("link6", "camera_base", "camera"):
        kin["self_collision_ignore"][link] = sorted(set(kin["self_collision_ignore"].get(link, [])) | {"link7", "link8"})
    kin["lock_joints"] = {"joint7": FINGER_MAX, "joint8": FINGER_MAX}
    cspace = kin["cspace"]
    cspace["default_joint_position"] = [0.0] * 6 + [FINGER_MAX, FINGER_MAX]
    kin["cspace"] = {k: v for k, v in cspace.items() if k in {
        "joint_names", "default_joint_position", "cspace_distance_weight", "null_space_weight",
        "null_space_maximum_distance", "max_acceleration", "max_jerk", "velocity_scale", "acceleration_scale",
        "jerk_scale", "position_limit_clip"}}
    return {"robot_cfg": {"kinematics": kin}}


def to_base(arm, pos, quat):
    Rb = quat_to_mat(BASE_QUAT)
    p = Rb.T @ (np.asarray(pos, float) - BASE_POS[arm])
    return p, mat_to_quat(Rb.T @ quat_to_mat(quat))


def angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1.0, 1.0))))


class CuroboIK:

    def __init__(self, robodojo=ROBODOJO, table_z=TABLE_Z - FINGER_MARGIN, device="cuda:0", plan=True,
                 num_seeds=32):
        t0 = time.perf_counter()
        self.lock = threading.RLock()
        self.device = torch.device(device)
        self.dev_cfg = DeviceCfg(device=self.device)
        self.robot = robot_model(robodojo)
        self.table_z = table_z
        n_spheres = sum(len(v) for v in self.robot["robot_cfg"]["kinematics"]["collision_spheres"].values())
        cache = {"cuboid": 1 + n_spheres}
        scene = self.scene_dict("left", None)
        self.ik_solver = InverseKinematics(InverseKinematicsCfg.create(
            robot=self.robot, scene_model=scene, collision_cache=cache, device_cfg=self.dev_cfg,
            num_seeds=num_seeds, seed_solver_num_seeds=num_seeds, position_tolerance=0.001,
            orientation_tolerance=0.02, self_collision_check=True, use_cuda_graph=True, max_batch_size=1))
        self.names = list(self.ik_solver.joint_names)
        assert self.names == JOINTS, self.names
        self.planner = None
        if plan:
            cfg = MotionPlannerCfg.create(
                robot=self.robot, scene_model=scene, collision_cache=cache, device_cfg=self.dev_cfg,
                num_ik_seeds=num_seeds, num_trajopt_seeds=4, position_tolerance=0.001, orientation_tolerance=0.02,
                self_collision_check=True, use_cuda_graph=True, max_batch_size=1)
            cfg.trajopt_solver_config.interpolation_dt = STEP_S
            cfg.graph_planner_config = None
            self.planner = MotionPlanner(cfg)
            self.planner.warmup(enable_graph=False, num_warmup_iterations=2)
        home = np.zeros(6)
        self.last = None
        self.ik("left", *self.fk("left", home), seed=home)
        if plan:
            self.plan_joints("left", home, home + 0.05)
        self.init_s = time.perf_counter() - t0


    def js(self, q):
        q = torch.as_tensor(np.asarray(q, np.float32).reshape(1, 6), device=self.device)
        return JointState.from_position(q, joint_names=self.names)

    def goal(self, arm, pos, quat):
        p, qb = to_base(arm, pos, quat)
        pose = Pose(position=torch.as_tensor(p, dtype=torch.float32, device=self.device).reshape(1, 3),
                    quaternion=torch.as_tensor(qb, dtype=torch.float32, device=self.device).reshape(1, 4))
        return GoalToolPose.from_poses({"link6": pose}, ordered_tool_frames=["link6"], num_goalset=1)

    def joints(self, js):
        pos = js.position.detach().reshape(-1, len(js.joint_names)).cpu().numpy()
        return pos[:, [list(js.joint_names).index(n) for n in JOINTS]]

    def base_kinematics(self, q):
        with self.lock:
            st = self.ik_solver.compute_kinematics(self.js(q))
            tool = st.tool_poses.to_dict()["link6"]
            p = tool.position.reshape(-1).cpu().numpy().astype(float)
            R = quat_to_mat(tool.quaternion.reshape(-1).cpu().numpy())
            spheres = st.robot_spheres.reshape(-1, 4).cpu().numpy().astype(float)
        return p, R, spheres

    def fk(self, arm, q):
        p, R, _ = self.base_kinematics(q)
        Rb = quat_to_mat(BASE_QUAT)
        return Rb @ p + BASE_POS[arm], mat_to_quat(Rb @ R)

    def scene_dict(self, arm, other_q):
        top = self.table_z - BASE_POS[arm][2]
        cuboids = {"table": {"dims": [3.0, 3.0, 0.2], "pose": [0.0, 0.0, top - 0.1, 1.0, 0.0, 0.0, 0.0]}}
        if other_q is not None:
            other = "right" if arm == "left" else "left"
            _, _, spheres = self.base_kinematics(other_q)
            Rb = quat_to_mat(BASE_QUAT)
            centers = (spheres[:, :3] @ Rb.T + BASE_POS[other] - BASE_POS[arm]) @ Rb
            for i, ((x, y, z), r) in enumerate(zip(centers, spheres[:, 3])):
                if r > 0:
                    cuboids[f"other{i}"] = {"dims": [2 * (r + ARM_MARGIN)] * 3, "pose": [x, y, z, 1.0, 0.0, 0.0, 0.0]}
        return {"cuboid": cuboids}

    def set_scene(self, arm, other_q):
        scene = Scene.create(self.scene_dict(arm, other_q))
        self.ik_solver.update_world(scene)
        if self.planner is not None:
            self.planner.update_world(scene)

    def report(self, arm, q, pos, quat):
        p, qq = self.fk(arm, q)
        return {"pos_err_mm": float(np.linalg.norm(p - np.asarray(pos)) * 1000),
                "rot_err_deg": angle_deg(quat_to_mat(qq), quat_to_mat(quat))}


    def ik(self, arm, pos, quat, seed=None, other_q=None):
        t0 = time.perf_counter()
        with self.lock:
            self.set_scene(arm, other_q)
            current = self.js(np.zeros(6) if seed is None else seed)
            res = self.ik_solver.solve_pose(goal_tool_poses=self.goal(arm, pos, quat), current_state=current,
                                            return_seeds=1)
            q = self.joints(res.js_solution)[0].astype(float)
            out = {"q": q, "ok": bool(res.success.reshape(-1)[0]), **self.report(arm, q, pos, quat)}
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out


    def solve(self, arm, pos, quat, seed=None, other_q=None):
        r = self.ik(arm, pos, quat, seed, other_q)
        self.last = (r["pos_err_mm"] / 1000, np.radians(r["rot_err_deg"]))
        return r["q"] if r["ok"] else None

    def solutions(self, arm, pos, quat, seed=None):
        q = self.solve(arm, pos, quat, seed)
        return [] if q is None else [q]

    def plan(self, arm, q_start, pos, quat, other_q=None, max_step=MAX_JOINT_STEP):
        t0 = time.perf_counter()
        with self.lock:
            self.set_scene(arm, other_q)
            res = self.planner.plan_pose(goal_tool_poses=self.goal(arm, pos, quat), current_state=self.js(q_start),
                                         max_attempts=5, enable_graph_attempt=5)
            return self.finish(res, arm, q_start, pos, quat, max_step, t0)

    def plan_joints(self, arm, q_start, q_goal, other_q=None, max_step=MAX_JOINT_STEP):
        t0 = time.perf_counter()
        with self.lock:
            self.set_scene(arm, other_q)
            res = self.planner.plan_cspace(goal_state=self.js(q_goal), current_state=self.js(q_start),
                                           max_attempts=5, enable_graph_attempt=5)
            return self.finish(res, arm, q_start, *self.fk(arm, q_goal), max_step, t0)

    def finish(self, res, arm, q_start, pos, quat, max_step, t0):
        ok = res is not None and bool(res.success.reshape(-1)[0])
        out = {"ok": ok, "path": np.zeros((0, 6)), "q": None}
        if ok:
            q0 = np.asarray(q_start, float)
            path = self.joints(res.get_interpolated_plan())
            if np.abs(path[0] - q0).max() < 1e-4:
                path = path[1:]
            path = densify(np.vstack([q0[None], path]), max_step)[1:]
            out.update(path=path, q=path[-1], **self.report(arm, path[-1], pos, quat))
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out


def densify(path, max_step):
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.abs(b - a).max() / max_step - 1e-9)))
        out += [a + (b - a) * (i / n) for i in range(1, n + 1)]
    return np.array(out)
