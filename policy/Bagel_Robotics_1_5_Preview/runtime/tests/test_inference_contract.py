"""Offline deployment and compatibility checks for the inference adapter."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bagel_robotics.inference.download import download_and_verify_assets
from bagel_robotics.inference.server import MANIFEST, load_manifest

POLICY = Path(__file__).resolve().parents[2]
PIN = "0dd9386af03d25bc8d7073ef7ae1a45b46c62e12"


class TestInferenceContract(unittest.TestCase):
    def test_adapter_and_runtime_pin_same_assets(self):
        manifest = load_manifest(POLICY / "artifact_manifest.json")
        self.assertEqual(MANIFEST, manifest)
        self.assertEqual(manifest["schema"], "bagel-submission-v1")
        self.assertEqual(manifest["revision"], PIN)
        self.assertEqual(manifest["subfolder"], f"update_{manifest['update']:06d}")
        self.assertEqual(manifest["checkpoint_identity"],
                         "0e12b8559e3dabcdb5364dcd623a8f54e61f4f5cb459eaa64e7e61fe833d8680")
        self.assertEqual(set(manifest["files"]), {
            "action.pt", "video.pt", "compact_architecture.json", "dataset_stats.json", "COMPLETE.json",
        })
        self.assertEqual(len(manifest["wan"]["files"]), 9)

    def test_deployment_defaults(self):
        import yaml
        from bagel_robotics.inference.server import validate_settings

        cfg = validate_settings(yaml.safe_load((POLICY / "deploy.yml").read_text()))
        self.assertEqual(cfg["policy_name"], POLICY.name)
        self.assertEqual(load_manifest(POLICY / cfg["artifact_manifest"]), MANIFEST)
        self.assertEqual((cfg["seed"], cfg["eval_batch"], cfg["protocol"]), (0, False, "ws"))
        self.assertEqual((cfg["env_cfg_type"], cfg["action_type"]), ("arx_x5", "ee"))
        self.assertEqual((cfg["action_horizon"], cfg["replan_steps"]), (32, 16))
        self.assertEqual((cfg["num_inference_steps"], cfg["sigma_shift"]), (10, 1.0))
        self.assertEqual((cfg["clip_condition_mode"], cfg["mixed_precision"]), ("anchor", "bf16"))
        self.assertEqual(cfg["temporal_ensemble"], {
            "enabled": True, "mode": "two_chunk", "new_weight": 0.9, "old_weight": 0.1,
        })

    def test_invalid_deployment_settings_are_rejected(self):
        from bagel_robotics.inference.server import validate_settings

        for key, bad in (("eval_batch", True), ("action_type", "joint"), ("action_horizon", 16),
                         ("replan_steps", 7), ("seed", -1), ("seed", True)):
            with self.subTest(key=key, value=bad), self.assertRaisesRegex(ValueError, key):
                validate_settings({key: bad})

    @patch.dict("os.environ", {"BAGEL_LOAD_ASSIGN": "0"})
    def test_meta_weights_materialize_when_copy_is_preferred(self):
        import torch
        from bagel_robotics.model.loader import load_state_dict_assign

        weights = {"weight": torch.tensor([[1.0, 2.0]])}
        layer = torch.nn.Linear(2, 1, bias=False, device="meta")
        load_state_dict_assign(layer, weights)
        self.assertFalse(layer.weight.is_meta)
        torch.testing.assert_close(layer.weight, weights["weight"])

        allocated = torch.nn.Linear(2, 1, bias=False)
        previous = allocated.weight
        load_state_dict_assign(allocated, weights)
        self.assertIs(allocated.weight, previous)
        torch.testing.assert_close(allocated.weight, weights["weight"])

    def test_serialized_processors_instantiate_public_class(self):
        from hydra.utils import instantiate
        from bagel_robotics.data import BagelProcessor
        from bagel_robotics.model.loader import action_config

        for fmt, target in (
            ("fastwam_wan21_action_v1", "fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor"),
            ("vpp2_wan21_action_v1", "vpp2.datasets.lerobot.processors.vpp2_processor.VPP2Processor"),
            ("vpp2_wan21_action_v1", "bagel_robotics.data.normalizer.VPP2Processor"),
            ("vpp2_wan21_action_v1", "bagel_robotics.data.normalizer.BagelProcessor"),
        ):
            with self.subTest(fmt=fmt, target=target):
                config = action_config({"format": fmt, "resolved_config": {
                    "_target_": target,
                    "shape_meta": {"action": [], "state": []},
                    "action_output_dim": 16, "proprio_output_dim": 16,
                    "action_state_transforms": None, "use_stepwise_action_norm": False,
                    "norm_default_mode": "min/max", "norm_exception_mode": None,
                    "action_state_merger": {
                        "_target_": "vpp2.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign",
                    },
                }})
                self.assertEqual(config["_target_"], "bagel_robotics.data.normalizer.BagelProcessor")
                processor = instantiate(config)
                self.assertIs(type(processor), BagelProcessor)
                self.assertIs(processor.eval(), processor)

    def test_policy_factory_forwards_seed_zero(self):
        from bagel_robotics.inference import RoboDojoPolicy, get_model

        with patch.object(RoboDojoPolicy, "__init__", autospec=True, return_value=None) as init:
            model = get_model({"wan_model_dir": "encoders", "ckpt_setting": "bundle", "seed": 0})
        self.assertIs(type(model), RoboDojoPolicy)
        self.assertEqual(init.call_args.kwargs["checkpoint_path"], "bundle")
        self.assertEqual(init.call_args.kwargs["seed"], 0)

    def test_vae_graph_cache_belongs_to_one_model(self):
        from bagel_robotics.inference import FastExactGraphEngine, encode_vae_9frames_cached

        first, second = [SimpleNamespace(_restore_auxiliary_component_dtypes=Mock()) for _ in range(2)]
        frames, steps, cache = object(), list(range(9)), {}
        with patch.object(FastExactGraphEngine, "encode_vae_9frames", autospec=True) as encode:
            for model in (first, second, first):
                encode_vae_9frames_cached(model=model, condition_video=frames,
                                          selected_steps=steps, vae_env_cache=cache)
                engine = model._fast_graph_engine
                self.assertIs(engine.model, model)
                encode.assert_called_with(engine, frames, steps, cache)
                model._restore_auxiliary_component_dtypes.assert_called_once_with()
        self.assertIs(encode.call_args_list[0].args[0], first._fast_graph_engine)
        self.assertIsNot(first._fast_graph_engine, second._fast_graph_engine)


class TestCheckpointDownload(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.metadata = self.root / "manifest.json"
        self.keys = ["COMPLETE.json", "compact_architecture.json", "dataset_stats.json"]
        files = {k: dict(size=len(k), sha256=hashlib.sha256(k.encode()).hexdigest()) for k in self.keys}
        files.update({"video.pt": {}, "action.pt": {}})
        self.metadata.write_text(json.dumps(dict(repo_id="test/release", revision=PIN,
                                                 subfolder="update_002500", files=files, update=2500)))
        env = patch.dict("os.environ", BAGEL_HF_REVISION="", BAGEL_HF_REPO="")
        env.start()
        self.addCleanup(env.stop)
        self.bundle = self.root / "bundle"

    def fetch(self, repo, *, filename, revision, local_dir):
        self.assertEqual((repo, revision), ("test/release", PIN))
        self.assertEqual(Path(filename).parent.as_posix(), "update_002500")
        self.assertIn(Path(filename).name, self.keys)
        path = Path(local_dir) / filename
        path.parent.mkdir(exist_ok=True)
        path.write_text(path.name)
        return path

    def run_download(self, **kwargs):
        return download_and_verify_assets(bundle_dir=self.bundle, wan_root=self.root / "wan",
                                          manifest_path=self.metadata, metadata_only=True, **kwargs)

    def test_flat_verified_metadata_and_reuse(self):
        with patch("huggingface_hub.hf_hub_download", side_effect=self.fetch) as download:
            self.assertEqual(self.run_download()["status"], "metadata_verified")
            self.assertEqual({p.name for p in self.bundle.iterdir()}, set(self.keys))
            self.run_download()
            self.assertEqual(download.call_count, 3)

    def test_floating_revision_rejected_before_download(self):
        with patch("huggingface_hub.hf_hub_download") as download:
            with self.assertRaisesRegex(ValueError, "immutable"):
                self.run_download(revision="main")
            download.assert_not_called()
        self.assertFalse(self.bundle.exists())

    def test_stale_metadata_is_never_overwritten(self):
        self.bundle.mkdir()
        stale = self.bundle / "dataset_stats.json"
        stale.write_text("stale")
        with patch("huggingface_hub.hf_hub_download", side_effect=self.fetch):
            with self.assertRaisesRegex(ValueError, "Wrong dataset_stats"):
                self.run_download()
        self.assertEqual(list(self.bundle.iterdir()), [stale])
        self.assertEqual(stale.read_text(), "stale")

    def test_interrupted_download_publishes_no_partial_bundle(self):
        def interrupt(repo, **kwargs):
            if Path(kwargs["filename"]).name == "dataset_stats.json":
                raise OSError("offline")
            return self.fetch(repo, **kwargs)

        with patch("huggingface_hub.hf_hub_download", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "offline"):
                self.run_download()
        self.assertEqual(list(self.bundle.iterdir()), [])
