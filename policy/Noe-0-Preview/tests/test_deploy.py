import unittest
from unittest.mock import Mock

import numpy as np

from deploy import eval_one_episode, eval_one_episode_batch


def valid_action():
    return {
        "left_ee_pose": np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
        "left_ee_joint_state": np.array([0.1], dtype=np.float32),
        "right_ee_pose": np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
        "right_ee_joint_state": np.array([0.1], dtype=np.float32),
    }


class DeployTests(unittest.TestCase):
    def test_single_executes_valid_actions(self):
        environment = Mock()
        environment.is_episode_end.side_effect = [False, False, False, True]
        client = Mock()
        client.call.side_effect = lambda **kwargs: (
            [valid_action(), valid_action()]
            if kwargs["func_name"] == "get_action"
            else None
        )
        eval_one_episode(environment, client)
        self.assertEqual(environment.take_action.call_count, 2)

    def test_batch_executes_valid_actions(self):
        environment = Mock()
        environment.is_episode_end.side_effect = [False, False, True]
        environment.get_running_env_idx_list.return_value = [2, 7]
        client = Mock()
        client.call.side_effect = lambda **kwargs: (
            [[valid_action()], [valid_action()]]
            if kwargs["func_name"] == "get_action_batch"
            else None
        )
        eval_one_episode_batch(environment, client)
        environment.take_action_batch.assert_called_once()

    def test_single_rejects_invalid_later_action_before_execution(self):
        environment = Mock()
        environment.is_episode_end.return_value = False
        client = Mock()
        invalid = valid_action()
        invalid["right_ee_joint_state"][0] = np.nan
        client.call.side_effect = lambda **kwargs: (
            [valid_action(), invalid] if kwargs["func_name"] == "get_action" else None
        )
        with self.assertRaisesRegex(ValueError, "right_ee_joint_state"):
            eval_one_episode(environment, client)
        environment.take_action.assert_not_called()

    def test_batch_rejects_invalid_later_environment_before_execution(self):
        environment = Mock()
        environment.is_episode_end.return_value = False
        environment.get_running_env_idx_list.return_value = [2, 7]
        client = Mock()
        invalid = valid_action()
        invalid["left_ee_pose"] = np.zeros(6, dtype=np.float32)
        client.call.side_effect = lambda **kwargs: (
            [[valid_action()], [invalid]]
            if kwargs["func_name"] == "get_action_batch"
            else None
        )
        with self.assertRaisesRegex(ValueError, "left_ee_pose"):
            eval_one_episode_batch(environment, client)
        environment.take_action_batch.assert_not_called()

    def test_empty_chunks_fail_before_execution(self):
        environment = Mock()
        environment.is_episode_end.return_value = False
        environment.get_running_env_idx_list.return_value = [2]
        client = Mock()
        client.call.side_effect = lambda **kwargs: (
            [] if kwargs["func_name"] in {"get_action", "get_action_batch"} else None
        )
        with self.assertRaisesRegex(ValueError, "nonempty"):
            eval_one_episode(environment, client)
        with self.assertRaisesRegex(ValueError, "one action chunk"):
            eval_one_episode_batch(environment, client)
        environment.take_action.assert_not_called()
        environment.take_action_batch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
