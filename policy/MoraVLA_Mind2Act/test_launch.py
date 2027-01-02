"""Check the standalone policy entry point without loading any private assets."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from .launch import parse
from .model import Model, check_robot
from .profiles import HERE, resolve


class EntryTests(unittest.TestCase):
    def test_defaults_and_cli(self):
        _, cfg = parse(["Mind2Act", "--checkpoint", "/tmp/model", "--pitch", "35"])
        self.assertEqual((cfg["control_hz"], cfg["execution_horizon"]), (30, 50))
        self.assertEqual(cfg["ckpt_name"], "/tmp/model")
        self.assertEqual(cfg["pitch"], "35")
        self.assertEqual(cfg["policy_name"], HERE.name)

    def test_invalid_profile(self):
        for bad in (dict(bench_name="RoboDojo"), dict(eval_batch=True), dict(action_type="joint"),
                    dict(control_hz=25), dict(execution_horizon=20), dict(pitch="45"), dict(protocol="tcp")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve(bad)

    def test_standalone_and_registered_schema(self):
        with patch("XPolicyLab.utils.process_data.get_robot_action_dim_info") as info:
            info.side_effect = FileNotFoundError(2, "missing", "/workspace/env_cfg/arx_x5.yml")
            check_robot("arx_x5")
            info.side_effect = None
            info.return_value = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
            check_robot("arx_x5")
            info.return_value = {"arm_dim": [6], "ee_dim": [1]}
            with self.assertRaises(ValueError):
                check_robot("arx_x5")

    def test_eval_entry(self):
        out = subprocess.check_output(["bash", str(HERE / "eval.sh"), "--dry-run"], text=True)
        self.assertEqual(json.loads(out)["bench_name"], "Mind2Act")

    def test_control_plane(self):
        with patch(f"{__package__}.checkpoint.build_policy") as build:
            model = Model({"bench_name": "Mind2Act"})
            model.reset()
            model.update_obs({"task": "test"})
            model.get_action()
            model.get_metadata()
            for method in ("reset", "update_obs", "get_action", "get_metadata"):
                getattr(build.return_value, method).assert_called_once()
            with self.assertRaises(ValueError):
                model.get_action_batch()
            with self.assertRaises(ValueError):
                model.update_obs_batch([])

    def test_client_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim = Path(tmp) / "python.sh"
            sim.write_text('#!/bin/sh\nprintf "%s\\n" "$PYTHONPATH" "$@"\n')
            sim.chmod(0o700)
            client = HERE / "setup_eval_env_client.sh"
            out = subprocess.check_output(
                ["bash", str(client), str(sim), "spec", "assets", "run", "0"],
                env={"PATH": "/bin:/usr/bin", "PYTHONPATH": "/server", "MIND2ACT_CLIENT_ROOT": "/client"},
                text=True,
            ).splitlines()
            self.assertEqual(out[:4], ["/client", "-m", "mind2act_eval.cli", "run"])
            self.assertIn("run/config/e2e.json", out)
