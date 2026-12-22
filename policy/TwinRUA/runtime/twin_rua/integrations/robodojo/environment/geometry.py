"""Robot-only X5 calibration shared by both arms."""
import numpy as np
import yaml

from .camera_projection import wrist_mount
from .gripper_geometry import X5Gripper
from .ik.recovery import X5_JOINT_NAMES
from .robot_geometry import load_robot_geometry


class X5Geometry:
    def __init__(self, assets):
        config = yaml.safe_load((assets / "robot_config.yml").read_text())
        self.urdf_path = assets / "X5A.urdf"
        self.arm_joints_name = config["arm_joints_name"]
        self.base_link = config["base_link"]
        self.ee_link_name = config["ee_link"]
        if tuple(self.arm_joints_name) != X5_JOINT_NAMES or self.base_link != "base_link" or self.ee_link_name != "link6":
            raise ValueError("Expected X5 base_link to link6 calibration")
        self.meshes = []
        self.model = load_robot_geometry(self.urdf_path, collision_meshes=self.meshes)
        joints = {joint["name"]: joint for joint in self.model["joints"]}

        def limits(names):
            return np.array([[joints[name]["limits"][bound] for bound in ("lower", "upper")] for name in names])

        self.arm_limits = limits(self.arm_joints_name)
        self.gripper_limits = limits(config["gripper_joints_name"])
        self.gripper_scale = tuple(config["gripper_scale"])
        move = config["gripper_move"]
        self.gripper = X5Gripper(self.model, scale=self.gripper_scale, limits=self.gripper_limits,
                                 mimic=move["mimic"], sign=move["sign"])
        self.gripper.summary["measurement"] = "Pad gap estimated from the public gripper command and slew limits"
        self.link6_from_optical = wrist_mount(joints, config["camera"][0])
