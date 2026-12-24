"""Exercise the Uni-MapX poll protocol without the optional policy runtime."""

import unittest
from unittest.mock import Mock, call

from XPolicyLab.policy.uni_mapx.deploy import eval_one_episode, eval_one_episode_batch


class UniMapXTests(unittest.TestCase):
    def setUp(self):
        self.env = Mock(action_type="joint", robot_action_dim_info={"arm_dim": [2], "ee_dim": [1]})
        self.env.is_episode_end.side_effect = [False, True]
        self.obs = {"vision": {}}
        self.env.get_obs.return_value = self.obs
        self.action = {"arm_joint_state": [0.1, 0.2], "ee_joint_state": [0.5]}
        self.client = Mock()

    def test_pending_does_not_step_or_refresh_observations(self):
        pending = {"ready": False}
        ready = {"ready": True, "actions": [self.action]}
        self.client.call.side_effect = [None, None, pending, pending, ready, None]
        eval_one_episode(TASK_ENV=self.env, model_client=self.client)
        self.env.get_obs.assert_called_once_with()
        self.env.take_action.assert_called_once_with(self.action)
        self.assertEqual(self.client.call.call_args_list, [
            call(func_name="reset"),
            call(func_name="update_obs", obs=self.obs),
            *[call(func_name="poll_action")] * 3,
            call(func_name="trial_end", obs={}),
        ])

    def test_invalid_responses_do_not_advance_the_simulator(self):
        invalid = dict(self.action, arm_joint_state=[0, float("nan")])
        for reply in (None, {}, {"ready": "false"}, {"ready": True},
                      {"ready": True, "actions": []},
                      {"ready": True, "actions": [invalid]},
                      {"ready": True, "actions": [self.action, self.action]}):
            with self.subTest(reply=reply):
                self.env.is_episode_end.side_effect = [False, True]
                self.client.call.side_effect = [None, None, reply, None]
                with self.assertRaises(ValueError):
                    eval_one_episode(self.env, self.client)
                self.env.take_action.assert_not_called()
                self.client.call.assert_called_with(func_name="trial_end", obs={})

    def test_preserve_failure_when_cleanup_also_fails(self):
        self.client.call.side_effect = [None, None, TimeoutError("poll"), OSError("cleanup")]
        with self.assertRaisesRegex(TimeoutError, "poll"):
            eval_one_episode(self.env, self.client)
        self.env.take_action.assert_not_called()
        self.client.call.assert_called_with(func_name="trial_end", obs={})

    def test_batch_is_unsupported(self):
        with self.assertRaises(NotImplementedError):
            eval_one_episode_batch(self.env, self.client)
        self.client.call.assert_not_called()
