"""Cartesian planning using public ARX hardware and the current robot observation."""
from functools import lru_cache
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from ..model import pose_matrix


@lru_cache(maxsize=1)
def _chain(robot_dir):
    robot = ElementTree.parse(robot_dir / "X5A.urdf")
    chain = []
    for i in range(1, 7):
        joint = robot.find(f".//joint[@name='joint{i}']")
        origin = joint.find("origin")
        offset = np.eye(4)
        offset[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        offset[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        chain.append((offset, axis))
    return chain


def measured_base(robot_dir, joints, ee_pose):
    flange = np.eye(4)
    for (offset, axis), angle in zip(_chain(robot_dir), joints, strict=True):
        flange = flange @ offset
        flange[:3, :3] = flange[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
    return pose_matrix(ee_pose) @ np.linalg.inv(flange)


@lru_cache(maxsize=2)
def _solver(robot_dir, floor_z):
    import yaml
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from env.planner_manager.curobo_planner import CuroboPlanner

    class SingleArm(CuroboPlanner):
        def __init__(self):
            from curobo.types import DeviceCfg
            self.yml_path = robot_dir / "curobo.yml"
            hardware = yaml.safe_load(self.yml_path.read_text())
            kinematics = hardware["robot_cfg"]["kinematics"]
            kinematics.update(asset_root_path=str(robot_dir), urdf_path=str(robot_dir / "X5A.urdf"))
            self.active_joints_name = [f"joint{i}" for i in range(1, 7)]
            self.all_joints = self.active_joints_name
            self.frame_bias = hardware["planner"]["frame_bias"]
            self.robot_origin_pose = [0, 0, 0, 1, 0, 0, 0]
            robot, scene = self._build_robot_and_scene_cfg(hardware, floor_z)
            self.device_cfg = DeviceCfg()
            config = MotionPlannerCfg.create(robot=robot, scene_model=scene, device_cfg=self.device_cfg,
                                            num_ik_seeds=32, num_trajopt_seeds=4, self_collision_check=True)
            self.use_graph_planner = False
            config.graph_planner_config = None
            self.motion_planner = MotionPlanner(config)
            self.cspace_joint_names = list(self.motion_planner.joint_names)
            self.cspace_retract_config = self.motion_planner.default_joint_state.position.detach().cpu().numpy().reshape(-1)
            self._active_to_cspace_idx = [self.cspace_joint_names.index(n) for n in self.active_joints_name]
            self.tool_frames = self.motion_planner.tool_frames
            self.ee_link = self.tool_frames[0]
            self.motion_planner.warmup(enable_graph=False, num_warmup_iterations=1)

    return SingleArm()


def plan_from_observation(observation, arm, target_pose, surface_z, robot_dir):
    joints = np.asarray(observation.state[f"{arm}_arm_joint_state"]).reshape(6)
    base = measured_base(robot_dir, joints, observation.state[f"{arm}_ee_pose"])
    quat = Rotation.from_matrix(base[:3, :3]).as_quat()
    # Leave two centimetres for the mounting plate at the fixed robot base.
    floor = round(surface_z - base[2, 3] - 0.02, 2)
    solver = _solver(robot_dir, floor)
    return solver.plan_path(joints, target_pose, np.r_[base[:3, 3], np.roll(quat, 1)])
