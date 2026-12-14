import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from noe_wam.dataloader.wam_datasets.wam_video_dataset import (
    _MultiDatasetIndex,
    WAMVideoDataset,
    resolve_instruction_with_source,
)
from noe_wam.noe.compile import configure_compiler


class PrunedRuntimeTests(unittest.TestCase):
    def test_training_and_inference_import_without_lance(self):
        code = """
import importlib.abc
import sys
class RejectLance(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'lance', 'pylance'} or fullname.startswith('noe_wam.dataloader.lance_dataloader'):
            raise ImportError(fullname)
        return None
sys.meta_path.insert(0, RejectLance())
import noe_robotwin.native16_train
import noe_robotwin.native16_engine
import noe_robotwin.inference
from noe_wam.noe.training import Zero2Engine
"""
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=environment,
            text=True,
            capture_output=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_english_sidecar_priority_survives_cleanup(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "episode.json").write_text(
                json.dumps(
                    {
                        "instruction_annotation_en": "Pick up the cup.",
                    }
                )
            )
            metadata = {
                "episode_uuid": "episode",
                "task_annotation": "Fallback",
                "tasks": ["Last fallback"],
            }
            result = resolve_instruction_with_source(root, metadata, {})
            self.assertEqual(result["text"], "Pick up the cup.")
            (root / "episode.json").unlink()
            self.assertEqual(
                resolve_instruction_with_source(root, metadata, {})["text"], "Fallback"
            )

    def test_removed_frame_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "split_unit=episode"):
            _MultiDatasetIndex([], 33, 0.02, True, split_unit="frame")

    def test_disabled_patchwam_rejects_enable(self):
        with self.assertRaisesRegex(ValueError, "visual_augmentation disabled"):
            WAMVideoDataset([], {}, visual_augmentation={"enabled": True})

    def test_compiler_cache_rank_suffix_is_idempotent(self):
        with (
            tempfile.TemporaryDirectory() as scratch,
            patch.dict(
                os.environ,
                {"TRITON_CACHE_DIR": scratch, "TORCHINDUCTOR_COMPILE_THREADS": "1"},
            ),
        ):
            first = configure_compiler(7)
            second = configure_compiler(7)
            self.assertEqual(first, second)
            self.assertEqual(first["triton_cache"], str(Path(scratch) / "rank_00007"))


if __name__ == "__main__":
    unittest.main()
