import json
from pathlib import Path
import tempfile
import unittest

import torch

from noe_robotwin.config import load_config, validate_runtime_paths
from noe_robotwin.inference import denormalize_action_on_cpu
from tools.eval_fleet import plan, summarize


class EvalFleetTests(unittest.TestCase):
    def test_seed_partition_and_denominator(self):
        shards = plan(["host1", "host2"], [0, 1], 42, 32)
        self.assertEqual(
            [(item["start"], item["stop"]) for item in shards],
            [
                (4300000, 4300032),
                (4300032, 4300064),
                (4300064, 4300096),
                (4300096, 4300128),
            ],
        )

    def test_summary_rejects_incomplete_or_duplicate_workers(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            shards = plan(["host1"], [0, 1], 42, 64)
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "shards": shards,
                        "test_num": 100,
                        "task": "adjust_bottle",
                        "setting": "clean",
                    }
                )
            )
            for index, shard in enumerate(shards):
                job = root / f"host-00-gpu-{index}"
                job.mkdir()
                lines = [
                    f"Success rate: {episode + 1}/{episode + 1} current seed: {shard['start'] + episode}"
                    for episode in range(64)
                ]
                (job / "launcher.log").write_text(
                    "\n".join(lines) + "\n[MAIN] eval finished\n"
                )
            report = summarize(root)
            self.assertEqual(
                (
                    report["status"],
                    report["first_100_successes"],
                    report["first_100_last_seed"],
                ),
                ("PASS", 100, 4300099),
            )
            (root / "host-00-gpu-1/launcher.log").write_text("Traceback\n")
            self.assertEqual(summarize(root)["status"], "INCOMPLETE")

    def test_inference_accepts_native_file_without_ready(self):
        config = load_config("configs/spaceaug_global.yaml")
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "native").mkdir()
            weights = root / "native/mp_rank_00_model_states.pt"
            weights.write_bytes(b"test fixture")
            config["runtime"]["video_assets"] = config["runtime"]["text_assets"] = str(
                root
            )
            validate_runtime_paths(config, checkpoint=weights)
            validate_runtime_paths(config, checkpoint=root)
            (root / "other.pt").write_bytes(b"test fixture")
            with self.assertRaisesRegex(ValueError, "native model-state"):
                validate_runtime_paths(config, checkpoint=root / "other.pt")

    @unittest.skipUnless(torch.cuda.is_available(), "Needs a CUDA device")
    def test_denormalize_moves_gpu_action_before_cpu_statistics(self):
        class CpuNormalizer:
            def postprocess_action(self, action):
                self.assert_device(action)
                return action + torch.ones_like(action)

            @staticmethod
            def assert_device(action):
                if action.device.type != "cpu":
                    raise AssertionError("Statistics are on CPU")

        result = denormalize_action_on_cpu(
            CpuNormalizer(), torch.zeros((32, 16), device="cuda")
        )
        self.assertEqual(result.shape, (32, 16))
        self.assertEqual(result[0, 0], 1)


if __name__ == "__main__":
    unittest.main()
