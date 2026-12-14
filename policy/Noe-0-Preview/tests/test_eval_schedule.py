import tempfile
import unittest
from pathlib import Path

import yaml

from tools.prepare_eval_schedule import build_schedule
from noe_robotwin.config import load_config


PROJECT = Path(__file__).resolve().parents[1]


class EvalScheduleTests(unittest.TestCase):
    def test_all_frozen_tasks_once(self):
        recipe = PROJECT / "configs/spaceaug_global.yaml"
        schedule = build_schedule(recipe, gpu_ids="0,1")
        names = [
            Path(entry).name.split("-", 1)[0]
            for entry in load_config(recipe)["datasets"]["vla_data"]["dataset_dirs"]
        ]
        self.assertEqual(schedule["tasks"], names)
        self.assertEqual(len(schedule["tasks"]), 50)
        self.assertEqual(schedule["gpu_ids"], [0, 1])
        self.assertEqual(schedule["jobs_per_gpu"], 1)
        self.assertEqual(schedule["num_workers"], 1)

    def test_single_task_and_invalid_inputs(self):
        recipe = PROJECT / "configs/spaceaug_global.yaml"
        self.assertEqual(
            build_schedule(recipe, gpu_ids="3", task="adjust_bottle")["tasks"],
            ["adjust_bottle"],
        )
        self.assertEqual(
            build_schedule(recipe, gpu_ids="3", task="valid_other_task")["tasks"],
            ["valid_other_task"],
        )
        with self.assertRaises(ValueError):
            build_schedule(recipe, gpu_ids="0", task="../not_a_task")
        with self.assertRaises(ValueError):
            build_schedule(recipe, gpu_ids="0,0")

    def test_training_snapshot_supports_training_and_evaluation(self):
        recipe = PROJECT / "configs/spaceaug_global.yaml"
        resolved = load_config(recipe)
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "config.resolved.yaml"
            snapshot.write_text(yaml.safe_dump(resolved, sort_keys=False))
            self.assertIn(
                "dataset_dirs",
                yaml.safe_load(snapshot.read_text())["datasets"]["vla_data"],
            )
            self.assertEqual(
                load_config(snapshot)["datasets"]["vla_data"]["dataset_dirs"],
                resolved["datasets"]["vla_data"]["dataset_dirs"],
            )
            self.assertEqual(
                build_schedule(snapshot, gpu_ids="0")["tasks"],
                build_schedule(recipe, gpu_ids="0")["tasks"],
            )


if __name__ == "__main__":
    unittest.main()
