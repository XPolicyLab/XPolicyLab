import hashlib
import json
import unittest
from pathlib import Path

import torch

from noe_robotwin.config import load_config, relocated_split_manifest
from noe_wam.dataloader.wam_datasets.wam_video_space_aug import (
    SpaceAugContext,
    WAMSpaceAugmentation,
)


PROJECT = Path(__file__).resolve().parents[1]


class SpaceAugTests(unittest.TestCase):
    def test_disabled_does_not_consume_randomness(self):
        augmentation = WAMSpaceAugmentation()
        torch.manual_seed(123)
        state_before = torch.random.get_rng_state()
        self.assertFalse(augmentation.sample_context(training=True).selected)
        self.assertTrue(torch.equal(state_before, torch.random.get_rng_state()))
        active = WAMSpaceAugmentation({"enabled": True, "probability": 1.0})
        self.assertFalse(active.sample_context(training=False).selected)
        self.assertTrue(torch.equal(state_before, torch.random.get_rng_state()))

    def test_one_context_for_actions_states_and_head_only(self):
        augmentation = WAMSpaceAugmentation({"enabled": True})
        context = SpaceAugContext(True, 0.03)
        home = torch.zeros(16)
        action = torch.zeros(2, 16)
        action[1, 0] = 0.1
        action[1, 8] = 0.025
        moved_action = augmentation.apply_eef(action, home, context)
        moved_state = augmentation.apply_eef(action.clone(), home, context)
        self.assertTrue(torch.equal(moved_action, moved_state))
        self.assertEqual(moved_action[0, 2].item(), 0.0)
        self.assertAlmostEqual(moved_action[1, 2].item(), -0.03, places=6)
        self.assertAlmostEqual(moved_action[1, 10].item(), -0.015, places=6)
        self.assertTrue(
            torch.equal(
                augmentation.apply_eef(action, home, SpaceAugContext(False)), action
            )
        )

        video = torch.arange(240 * 320, dtype=torch.float32).reshape(1, 1, 240, 320) / (
            240 * 320
        )
        self.assertTrue(
            torch.equal(
                augmentation.apply_video(
                    video, camera_key="cam_left_wrist", context=context
                ),
                video,
            )
        )
        self.assertTrue(
            torch.equal(
                augmentation.apply_video(
                    video, camera_key="cam_high", context=SpaceAugContext(True, 0)
                ),
                video,
            )
        )
        warped = augmentation.apply_video(
            video, camera_key="observation.images.cam_high", context=context
        )
        self.assertEqual(warped.shape, video.shape)
        self.assertFalse(torch.equal(warped, video))

    def test_isolated_stats_and_frozen_split(self):
        config = load_config(PROJECT / "configs/spaceaug_global.yaml")
        baseline = load_config(PROJECT / "configs/reference.yaml")
        stats = Path(config["runtime"]["inference_norm_stats"])
        source_stats = PROJECT / "artifacts/normalization/training_q01_q99.json"
        self.assertEqual(
            Path(config["datasets"]["vla_data"]["pretrained_norm_stats"]), source_stats
        )
        self.assertNotEqual(
            stats, Path(baseline["datasets"]["vla_data"]["pretrained_norm_stats"])
        )
        self.assertEqual(
            config["datasets"]["vla_data"]["space_aug"]["drop_m"], [0.0, 0.03]
        )
        self.assertEqual(
            hashlib.sha256(stats.read_bytes()).hexdigest(),
            "b5824594a8f8b82b208463a77295f82e51849ef2daac7c63df643cbab4be4452",
        )
        self.assertEqual(
            hashlib.sha256(source_stats.read_bytes()).hexdigest(),
            "0c4ec4083a698e4d8abfe73558c0451fc1904b29626ec8796e0f4cef870bab36",
        )
        values = json.loads(stats.read_text())
        self.assertEqual(values["num_episodes"], 2419)
        for field in ("state", "action"):
            self.assertEqual(len(values[field]["default"]["stepwise_min"][0]), 16)
        manifest = relocated_split_manifest(config)
        self.assertEqual(manifest["train"]["sample_count"], 528998)
        self.assertEqual(manifest["validation_split"]["sample_count"], 10753)


if __name__ == "__main__":
    unittest.main()
