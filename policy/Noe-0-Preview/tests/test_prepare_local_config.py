import hashlib
import json
from pathlib import Path
import unittest

from noe_robotwin.config import load_config, relocated_split_manifest
from tools.prepare_local_config import relocate


PROJECT = Path(__file__).resolve().parents[1]


class LocalConfigTests(unittest.TestCase):
    def test_preserves_frozen_normalization_roles(self):
        source = PROJECT / "configs/spaceaug_global.yaml"
        prepared = relocate(
            load_config(source),
            Path("/shared/robotwin-data"),
            source.parent,
            Path("/shared/parent-checkpoint"),
            Path("/shared/wan-components"),
        )
        runtime = prepared["runtime"]
        dataset = prepared["datasets"]["vla_data"]
        self.assertEqual(
            Path(runtime["inference_norm_stats"]).name, "inference_q01_q99.json"
        )
        self.assertEqual(
            Path(dataset["pretrained_norm_stats"]).name, "training_q01_q99.json"
        )
        self.assertEqual(runtime["parent_checkpoint"], "/shared/parent-checkpoint")
        self.assertEqual(len(dataset["dataset_dirs"]), 50)

    def test_frozen_manifest_is_task_relative_without_membership_changes(self):
        source = PROJECT / "noe_robotwin/validation_split_manifest.json"
        raw = json.loads(source.read_text())
        roots = [
            row["root"]
            for split in ("train", "validation_split")
            for key in ("val_episodes", "roots")
            for row in raw[split].get(key, [])
            if isinstance(row, dict) and "root" in row
        ]
        self.assertEqual(len(roots), 100)
        self.assertTrue(all(root == Path(root).name for root in roots))
        resolved = relocated_split_manifest(
            load_config(PROJECT / "configs/spaceaug_global.yaml")
        )
        self.assertEqual(resolved["train"]["selected_episode_count"], 2419)
        self.assertEqual(resolved["validation_split"]["selected_episode_count"], 50)
        self.assertEqual(resolved["train"]["sample_count"], 528998)
        self.assertEqual(resolved["validation_split"]["sample_count"], 10753)

    def test_normalization_files_retain_source_hashes(self):
        assets = PROJECT / "artifacts/normalization"
        expected = {
            "training_q01_q99.json": "0c4ec4083a698e4d8abfe73558c0451fc1904b29626ec8796e0f4cef870bab36",
            "inference_q01_q99.json": "b5824594a8f8b82b208463a77295f82e51849ef2daac7c63df643cbab4be4452",
        }
        for filename, digest in expected.items():
            self.assertEqual(
                hashlib.sha256((assets / filename).read_bytes()).hexdigest(), digest
            )
