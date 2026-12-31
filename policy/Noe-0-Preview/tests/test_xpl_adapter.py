import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


HAS_XPL = importlib.util.find_spec("XPolicyLab") is not None


@unittest.skipUnless(HAS_XPL, "Requires an installed XPolicyLab checkout")
class AdapterTests(unittest.TestCase):
    def setUp(self):
        import model

        self.adapter = model
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        root = Path(self.scratch.name)
        (root / "READY").write_text(
            json.dumps({"contract": {"format": "open_wam_model_weights_v1"}})
        )
        (root / "model.pt").write_bytes(b"test fixture; never loaded")
        self.model_cfg = {
            "action_type": "ee",
            "env_cfg_type": "agilex",
            "checkpoint_path": str(root),
            "seed": 0,
            "replan_steps": 24,
        }
        environment = patch.dict(os.environ, {"NOE_WAN21_ASSETS": str(root)})
        environment.start()
        self.addCleanup(environment.stop)
        dims = patch.object(
            model,
            "get_robot_action_dim_info",
            return_value={"arm_dim": [6, 6], "ee_dim": [1, 1]},
        )
        dims.start()
        self.addCleanup(dims.stop)
        factory = patch.object(model, "NativePolicy")
        self.native = factory.start().return_value
        self.addCleanup(factory.stop)
        self.native.infer.side_effect = lambda images, state, prompt, seed: np.tile(
            state, (32, 1)
        )
        self.policy = model.Model(self.model_cfg)

    def observation(self, index=0):
        return {
            "env_idx": index,
            "instruction": "Pick up the bottle.",
            "vision": {
                "cam_head": {"color": np.full((240, 320, 3), 53, np.uint8)},
                "cam_left_wrist": {"color": np.full((240, 320, 3), 137, np.uint8)},
                "cam_right_wrist": {"color": np.full((240, 320, 3), 214, np.uint8)},
            },
            "state": {
                "left_ee_pose": np.array([0.2, 0.1, 0.3, 1, 0, 0, 0], np.float32),
                "left_ee_joint_state": np.array([0.03], np.float32),
                "right_ee_pose": np.array([0.2, -0.1, 0.3, 1, 0, 0, 0], np.float32),
                "right_ee_joint_state": np.array([0.03], np.float32),
            },
        }

    def test_camera_pose_and_action_roundtrip_with_real_xpl_helpers(self):
        obs = self.observation()
        self.policy.update_obs(obs)
        actions = self.policy.get_action()
        self.assertEqual(len(actions), 24)
        images, state, prompt, seed = self.native.infer.call_args.args
        self.assertEqual(set(images), {"head_camera", "left_camera", "right_camera"})
        self.assertEqual(int(images["head_camera"][0, 0, 0]), 53)
        self.assertEqual(int(images["left_camera"][0, 0, 0]), 137)
        self.assertEqual(int(images["right_camera"][0, 0, 0]), 214)
        np.testing.assert_array_equal(state[3:7], [1, 0, 0, 0])
        self.assertEqual(prompt, obs["instruction"])
        self.assertEqual(seed, 0)
        self.assertEqual(set(actions[0]), set(obs["state"]))
        for key in obs["state"]:
            np.testing.assert_array_equal(actions[0][key], obs["state"][key])

    def test_output_preserves_predicted_wxyz(self):
        obs = self.observation()

        def scaled_action(images, state, prompt, seed):
            action = np.tile(state, (32, 1))
            action[:, 3:7] *= 2
            action[:, 11:15] *= 3
            return action

        self.native.infer.side_effect = scaled_action
        self.policy.update_obs(obs)
        result = self.policy.get_action()[0]
        np.testing.assert_array_equal(result["left_ee_pose"][3:7], [2, 0, 0, 0])
        np.testing.assert_array_equal(result["right_ee_pose"][3:7], [3, 0, 0, 0])

    def test_invalid_predictions_fail_before_unpacked_actions(self):
        observation = self.observation()
        state = np.concatenate(list(observation["state"].values()))
        for shape in ((31, 16), (32, 15)):
            with self.subTest(shape=shape):
                self.native.infer.return_value = np.zeros(shape, dtype=np.float32)
                self.native.infer.side_effect = None
                self.policy.update_obs(observation)
                with self.assertRaisesRegex(ValueError, "finite EEF16 action chunk"):
                    self.policy.get_action()
        invalid = np.tile(state, (32, 1))
        invalid[-1, 0] = np.nan
        self.native.infer.return_value = invalid
        with self.assertRaisesRegex(ValueError, "finite EEF16 action chunk"):
            self.policy.get_action()

    def test_batch_order_and_reset(self):
        first, second = self.observation(7), self.observation(2)
        second["instruction"] = "Place the cup."
        self.policy.update_obs_batch([first, second])
        actions = self.policy.get_action_batch([2, 7])
        self.assertEqual([len(chunk) for chunk in actions], [24, 24])
        self.assertEqual(self.native.infer.call_args_list[0].args[2], "Place the cup.")
        self.policy.reset()
        self.assertEqual(self.policy.get_action_batch(), [])
        with self.assertRaisesRegex(RuntimeError, "update_obs"):
            self.policy.get_action()

    def test_missing_camera_and_invalid_replan_fail(self):
        obs = self.observation()
        del obs["vision"]["cam_head"]
        with self.assertRaisesRegex(ValueError, "cam_head"):
            self.policy._prepare(obs)
        with self.assertRaisesRegex(ValueError, "replan_steps"):
            self.adapter.Model(dict(self.model_cfg, replan_steps=33))

    def test_missing_explicit_checkpoint_does_not_fallback(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.adapter.Model(
                dict(self.model_cfg, checkpoint_path="/missing/noe/checkpoint")
            )


if __name__ == "__main__":
    unittest.main()
