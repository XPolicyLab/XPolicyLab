"""Check the standalone Sandbox configuration and coordinator input guards."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_code/src"))


@unittest.skipUnless(all(importlib.util.find_spec(mod) for mod in
                        ("torch", "hydra", "pandas", "pyarrow", "av", "accelerate")),
                     "needs the training libraries")
class RecursiveTest(unittest.TestCase):
    def setUp(self):
        from logic_s0_5 import recursive_trainer as rt
        self.rt = rt
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "run"
        self.args = ["train", f"init_checkpoint={self.root}/init.pt", f"output_dir={self.out}",
                     f"inputs_dir={self.root}", "training.max_steps=2"]

    def invoke(self, *args):
        with patch.object(sys, "argv", list(args)):
            self.rt.main()

    @staticmethod
    def checkpoint(path, step):
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        t = torch.ones(1)
        torch.save(dict(step=step, mot={"mixtures.action.x": t, "mixtures.video.x": t},
                        proprio_encoder={"x": t}), path)

    def test_dry_run_is_read_only(self):
        result = subprocess.check_output(
            ["bash", str(ROOT / "train.sh"), "self_distill", "--dry-run", *self.args[1:]],
            env=dict(os.environ, PYTHON_BIN=sys.executable), text=True,
        )
        self.assertIn("round_002: " + str(self.out / "round_001/train/checkpoints/weights/step_000002.pt"), result)
        self.assertNotIn("RoboDojo fine-tuning", result)
        self.assertFalse(self.out.exists())

    def test_unknown_settings_fail_before_launch(self):
        for entry in ("self_distill", "pipeline"):
            result = subprocess.run(
                ["bash", ROOT / "train.sh", entry, "--dry-run", *self.args[1:], "rollout.unknown=true"],
                env=dict(os.environ, PYTHON_BIN=sys.executable), capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unknown Sandbox settings: rollout.unknown", result.stderr)
        self.assertFalse(self.out.exists())

    def test_standalone_recipe(self):
        from omegaconf import OmegaConf
        from vpp2.cli import load_config

        directory = ROOT / "model_code/configs/logic_s0_5"
        initial = self.root / "init.pt"
        initial.touch()
        with patch.object(self.rt, "run") as run, patch.object(OmegaConf, "load", wraps=OmegaConf.load) as read:
            self.invoke(*self.args, "training.joint_learning_rates.video=3.0e-06", "--dry-run")
            read.assert_called_once_with(directory / "self_distill.yaml")
        cfg = run.call_args.args[0]
        self.assertEqual(Path(cfg.dataset.stats), directory / "normalization_ee16.json")
        self.assertTrue(Path(cfg.dataset.stats).is_file())
        with patch("subprocess.run") as launch:
            self.rt.train(cfg, self.root, initial, 2)
        accelerator = Path(launch.call_args.kwargs["env"]["LOGIC_ACCELERATE_CONFIG"])
        self.assertEqual(accelerator, directory / "accelerate.yaml")
        ds = OmegaConf.load(accelerator).deepspeed_config.deepspeed_config_file
        self.assertEqual(ROOT / "model_code" / ds, directory / "deepspeed_zero1.json")
        self.assertEqual(json.loads((ROOT / "model_code" / ds).read_text())["zero_optimization"]["stage"], 1)
        path = self.root / "recipe.yaml"
        self.assertNotIn("_base_", path.read_text())
        self.assertNotIn("${", path.read_text())
        recipe = load_config(path)
        self.assertEqual(recipe.seed, cfg.seed + 1)
        self.assertEqual(recipe.data.train.seed, recipe.seed)
        self.assertEqual(recipe.joint_learning_rates.video, 3e-6)
        self.assertEqual(recipe.joint_learning_rates.action, 1e-4)
        self.assertEqual(recipe.model.loss.action_prefix_steps, 24)
        self.assertEqual(recipe.data.train.segment_sampling_mode, "step_uniform")
        self.assertTrue(recipe.data.train.allow_terminal_observation)
        self.assertEqual(recipe.data.train.video_trim_end_column, "video_trim_end")
        self.assertEqual(Path(recipe.paths.media), Path(recipe.paths.data) / "media")
        self.assertNotIn("critical_phase", path.read_text())
        self.assertEqual(recipe.model.model_id, cfg.wan)

    def test_bad_joint_checkpoint_and_incomplete_rollout(self):
        import torch
        initial = self.root / "init.pt"
        torch.save(dict(step=1, mot={}), initial)
        with self.assertRaisesRegex(ValueError, "full joint"):
            self.rt.check_checkpoint(initial)
        self.checkpoint(initial, 1)
        with self.assertRaisesRegex(ValueError, "Wrong checkpoint step"):
            self.rt.check_checkpoint(initial, step=2)
        folder = self.root / "round_001"
        folder.mkdir()
        failed = dict(episode_id="e", policy_id="p", task_id="t", scene_id="s",
                      instruction="Stack", video="failed.mp4", success=False)
        (folder / "rollouts.jsonl").write_text(json.dumps(failed))
        with patch.dict(os.environ, NNODES="1", NODE_RANK="0", LOGIC_S0_5_WAN_ROOT=str(self.root)):
            with self.assertRaisesRegex(ValueError, "success and a failure"):
                self.invoke(*self.args, "num_rounds=1", "vlm.backend=served")
        self.assertFalse((self.out / "round_001/round.json").exists())
        self.assertFalse((self.out / "round_002").exists())
