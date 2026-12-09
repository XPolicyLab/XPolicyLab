"""Regression checks for the fixed online policy on the current XPolicyLab client."""
import unittest

import numpy as np
from omegaconf import OmegaConf
from XPolicyLab.policy.XX_WAM_MEM.deploy import eval_one_episode


class Environment:
    robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}

    def __init__(self):
        self.deploy_cfg = OmegaConf.create({"protocol": "ws"})
        self.steps = 0

    def is_episode_end(self):
        return self.steps >= 3

    def get_obs(self):
        return {"seq": self.steps, "env_idx": 0}

    def take_action(self, action):
        self.steps += 1

    @property
    def env_seeds(self):
        raise AssertionError("Online conditioning accessed layout IDs")


class Client:
    def __init__(self):
        self.observed = []
        self.requests = []
        self.action = {}
        for side in ("left", "right"):
            self.action[f"{side}_ee_pose"] = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
            self.action[f"{side}_ee_joint_state"] = np.zeros(1, dtype=np.float32)

    def call(self, func_name, obs=None):
        if func_name == "reset_client":
            return False
        if func_name == "update_obs":
            self.observed.append(obs["seq"])
        if func_name == "get_action":
            self.requests.append(obs)
            return [self.action] * 2


class DeploymentTest(unittest.TestCase):
    def test_ee_history_on_a_simulator_without_declared_action_type(self):
        env, client = Environment(), Client()
        eval_one_episode(env, client)
        self.assertEqual(env.action_type, "ee")
        self.assertEqual(env.steps, 3)
        self.assertEqual(client.observed, [0, 1, 2])
        self.assertEqual(len(client.requests), 2)
        self.assertTrue(all("rynnbrain_layout" not in request for request in client.requests))

    def test_explicit_conflicting_action_space_fails_before_execution(self):
        env = Environment()
        env.deploy_cfg["action_type"] = "joint"
        with self.assertRaises((ValueError, KeyError)):
            eval_one_episode(env, Client())
        self.assertEqual(env.steps, 0)
