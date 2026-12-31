import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from omegaconf import OmegaConf

from noe_wam.noe.optimization import OptimizerRecipe
from noe_wam.training.train_wam import DeterministicEpochSampler, _load_episode_ids


class TrainingContractTests(unittest.TestCase):
    def test_preupdate_schedule_preserves_warmup(self):
        recipe = OptimizerRecipe(
            total_updates=10,
            lr=1e-4,
            min_lr=1e-6,
            warmup_fraction=0.2,
            convention="preupdate",
        )
        self.assertEqual(recipe.warmup_updates, 2)
        self.assertAlmostEqual(recipe.lr_for_update(1), 5e-5)
        self.assertAlmostEqual(recipe.lr_for_update(2), 7.5e-5)
        self.assertAlmostEqual(recipe.lr_for_update(3), 1e-4)

    def test_reference_parameters(self):
        config = OmegaConf.load("configs/reference.yaml")
        self.assertEqual(config.training.updates, 10580)
        self.assertEqual(config.training.microbatch, 8)
        self.assertEqual(config.training.global_batch, 1024)
        self.assertEqual(config.training.seed, 42)
        self.assertEqual(config.training.backend, "deepspeed_zero2_bf16")
        self.assertEqual(config.model.action_layout, "eef16")
        self.assertTrue(config.training.compile_blocks)

    def test_default_recipe_uses_pooled_global_stats(self):
        from noe_robotwin.config import load_config
        import hashlib

        config = load_config("configs/spaceaug_global.yaml")
        self.assertTrue(config["datasets"]["vla_data"]["space_aug"]["enabled"])
        self.assertNotIn("dataset_stats", config["data"])
        training_stats = Path(config["datasets"]["vla_data"]["pretrained_norm_stats"])
        inference_stats = Path(config["runtime"]["inference_norm_stats"])
        self.assertEqual(training_stats.name, "training_q01_q99.json")
        self.assertEqual(inference_stats.name, "inference_q01_q99.json")
        self.assertEqual(
            hashlib.sha256(training_stats.read_bytes()).hexdigest(),
            "0c4ec4083a698e4d8abfe73558c0451fc1904b29626ec8796e0f4cef870bab36",
        )
        self.assertEqual(
            hashlib.sha256(inference_stats.read_bytes()).hexdigest(),
            "b5824594a8f8b82b208463a77295f82e51849ef2daac7c63df643cbab4be4452",
        )
        self.assertEqual(
            OmegaConf.load("deploy.yml").config_path, "configs/spaceaug_global.yaml"
        )
        self.assertIn("configs/spaceaug_global.yaml", Path("train.sh").read_text())
        self.assertIn(
            "configs/spaceaug_global.yaml",
            Path("launch_distributed_posttrain.sh").read_text(),
        )

    def test_inference_processor_uses_inference_stats(self):
        from noe_robotwin.config import load_config
        from noe_robotwin.inference import _build_processor

        config = load_config("configs/spaceaug_global.yaml")
        module = "noe_wam.dataloader.wam_datasets.wam_processor"
        with (
            patch(f"{module}.WAMProcessor") as processor,
            patch(
                f"{module}.load_dataset_stats_from_json", return_value={}
            ) as load_stats,
        ):
            _build_processor(config, Path.cwd())
        load_stats.assert_called_once_with(config["runtime"]["inference_norm_stats"])
        processor.return_value.set_normalizer_from_stats.assert_called_once_with({})

    def test_missing_parent_model_settings_are_rejected(self):
        from noe_robotwin.config import load_config, require_contract

        config = load_config("configs/spaceaug_global.yaml")
        config["model"]["parent"].pop("attention_backend")
        with self.assertRaisesRegex(ValueError, "model.parent"):
            require_contract(config)

    def test_model_loader_uses_yaml_without_parent_intent(self):
        from noe_robotwin.config import load_config
        from noe_robotwin.native16_engine import load_model

        config = load_config("configs/spaceaug_global.yaml")
        with tempfile.TemporaryDirectory() as scratch:
            (Path(scratch) / "READY").write_text("{}")
            with patch(
                "noe_robotwin.native16_engine.parent_model_config",
                side_effect=RuntimeError("model config read from YAML"),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "model config read from YAML"
                ):
                    load_model(scratch, "cpu", config=config, verify_only=True)

    def test_portable_dataset_contract(self):
        from noe_robotwin.config import load_config, relocated_split_manifest

        config = load_config("configs/reference.yaml")
        dataset = config["datasets"]["vla_data"]
        self.assertEqual(len(dataset["dataset_dirs"]), 50)
        self.assertTrue(
            all(
                Path(path).parent == Path(dataset["dataroot_dir"])
                for path in dataset["dataset_dirs"]
            )
        )
        self.assertIsNone(dataset["text_embedding_cache_dir"])
        self.assertFalse(dataset["visual_augmentation"]["enabled"])
        manifest = relocated_split_manifest(config)
        self.assertEqual(manifest["train"]["selected_episode_count"], 2419)
        self.assertEqual(manifest["train"]["sample_count"], 528998)
        self.assertEqual(manifest["validation_split"]["sample_count"], 10753)

    def test_frozen_episode_filter_removes_31(self):
        selected = _load_episode_ids("noe_robotwin/episode_ids.json")
        self.assertEqual(len(selected), 50)
        self.assertEqual(sum(map(len, selected.values())), 2469)

    def test_sampler_is_deterministic_per_epoch(self):
        dataset = tuple(range(23))
        first = DeterministicEpochSampler(dataset, seed=42)
        second = DeterministicEpochSampler(dataset, seed=42)
        self.assertEqual(list(first), list(second))
        first.set_epoch(1)
        self.assertNotEqual(list(first), list(second))


if __name__ == "__main__":
    unittest.main()
