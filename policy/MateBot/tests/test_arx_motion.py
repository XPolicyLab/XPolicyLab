"""Regression for the 2 mm position bound at approaches and contact."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from XPolicyLab.policy.MateBot.arx_motion import _robot, compile_graph, tool_rotation
from XPolicyLab.policy.Opencc_Agent.controller.robot_geometry import GRASP_POINT_OFFSET_M


class MotionAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.geometry, _, self.collision = _robot()
        self.base = np.eye(4)
        self.base[:3, :3] = Rotation.from_euler("z", np.pi / 2).as_matrix()
        self.base[:3, 3] = [0.3, -0.45, 0.765]
        home = np.zeros(6)
        flange = self.base @ self.geometry.frames(home)["link6"]
        pose = [*flange[:3, 3], *Rotation.from_matrix(flange[:3, :3]).as_quat(scalar_first=True)]
        self.obs = {
            "step": 1,
            "state": {f"{arm}_{key}": value for arm in ("left", "right")
                      for key, value in (("arm_joint_state", home.tolist()), ("ee_joint_state", [1.0]))},
            "observed_ee_poses_xyz_wxyz": {"left_ee_pose": pose, "right_ee_pose": pose},
        }

    def waypoint(self, z, yaw, mode=None):
        node = {"arm": "right", "xyz": [0.3899, -0.0305, z], "yaw": yaw, "steps": 8}
        if mode:
            node["mode"] = mode
        return node

    def test_four_yaws_keep_position_and_contact_orientation(self):
        for yaw in (0, np.pi / 2, -np.pi / 2, np.pi):
            with self.subTest(yaw=yaw):
                nodes = [self.waypoint(0.947, yaw, "transit"), self.waypoint(0.767, yaw),
                         self.waypoint(0.947, yaw, "transit")]
                steps = compile_graph({"step": 1, "nodes": nodes}, self.obs)["steps"]
                self.assertEqual(len(steps), 24)
                for index, (node, step) in enumerate(zip(nodes, steps[7::8], strict=True)):
                    q = step["right_arm_joint_state"]
                    flange = self.base @ self.geometry.frames(q)["link6"]
                    tip = flange[:3, 3] + GRASP_POINT_OFFSET_M * flange[:3, 0]
                    self.assertLess(np.linalg.norm(tip - node["xyz"]), 0.002)
                    delta = Rotation.from_matrix(tool_rotation(yaw).T @ flange[:3, :3]).magnitude()
                    self.assertLess(np.rad2deg(delta), 0.6 if index == 1 else 2.0)
                for row in steps:
                    self.assertGreaterEqual(self.collision.clearance(row["right_arm_joint_state"])[0], -1e-5)

    def test_contact_rejects_a_target_that_needs_relaxation(self):
        with self.assertRaisesRegex(ValueError, "IK limits exceeded"):
            compile_graph({"step": 1, "nodes": [self.waypoint(0.947, 0)]}, self.obs)

    def test_transit_cannot_close_the_gripper(self):
        node = {**self.waypoint(0.947, 0, "transit"), "grip": 0}
        with self.assertRaisesRegex(ValueError, "preserve"):
            compile_graph({"step": 1, "nodes": [node]}, self.obs)
