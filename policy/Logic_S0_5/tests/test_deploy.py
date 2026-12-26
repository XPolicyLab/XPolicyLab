"""Check action validation and observation history without a simulator."""
import unittest

import numpy as np

from XPolicyLab.policy.Logic_S0_5.deploy import eval_one_episode
from XPolicyLab.utils.process_data import unpack_robot_state


class Environment:
    action_type = "ee"
    robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}

    def __init__(self):
        self.steps = []

    def is_episode_end(self):
        return len(self.steps) >= 24

    def get_obs(self):
        return {"step": len(self.steps)}

    def take_action(self, action):
        self.steps.append(action)


class Client:
    def __init__(self, chunk):
        self.responses = iter([chunk])
        self.history = []

    def call(self, func_name, obs=None):
        if func_name == "update_obs":
            self.history.append(obs["step"])
        if func_name == "get_action":
            return next(self.responses)


class DeployTest(unittest.TestCase):
    def setUp(self):
        self.env = Environment()
        self.chunk = unpack_robot_state(
            np.zeros((24, 16), dtype=np.float32), "ee", self.env.robot_action_dim_info
        )

    def test_valid_chunk_preserves_order_and_history(self):
        client = Client(self.chunk)
        eval_one_episode(self.env, client)
        self.assertEqual(client.history, list(range(24)))
        self.assertEqual(len(self.env.steps), 24)
        for actual, expected in zip(self.env.steps, self.chunk):
            self.assertIs(actual, expected)

    def test_empty_chunk_does_not_repoll(self):
        with self.assertRaises(ValueError):
            eval_one_episode(self.env, Client([]))
        self.assertEqual(self.env.steps, [])

    def test_invalid_last_action_prevents_every_step(self):
        for value in ([np.nan], [np.inf], [0, 1], None):
            with self.subTest(value=value):
                last = self.chunk[-1].copy()
                if value is None:
                    del last["right_ee_joint_state"]
                else:
                    last["right_ee_joint_state"] = value
                with self.assertRaises((KeyError, ValueError)):
                    eval_one_episode(self.env, Client(self.chunk[:-1] + [last]))
                self.assertEqual(self.env.steps, [])
