import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import deploy, download_checkpoint, model
from .observations import CAMERAS, ENV_TO_CAMERA, head_pose


class FakePolicy:
    def __init__(self, root):
        self.requests = []

    def predict(self, history, generator):
        self.requests.append(history.step)
        return torch.rand(50, history.joints.size, generator=generator).numpy()


def observation(slot=0):
    return dict(
        env_idx=slot,
        instruction="Use the blocks.",
        vision={name: {"color": np.zeros((480, 640, 3), np.uint8)} for name in CAMERAS},
        state={
            f"{side}_{key}": value
            for side in ("left", "right")
            for key, value in (
                ("ee_pose", [0, 0, 1, 1, 0, 0, 0]),
                ("arm_joint_state", np.zeros(6)),
                ("ee_joint_state", [0.5]),
            )
        },
    )


def make(seed):
    with patch.object(model, "Policy", FakePolicy):
        return model.Model(
            dict(
                bench_name="RoboDojo",
                env_cfg_type="arx_x5",
                seed=seed,
                action_type="joint",
                ckpt_name=str(Path(__file__).resolve().parent),
            )
        )


def first(policy, obs):
    policy.update_obs(obs)
    return policy.get_action()[0]["left_arm_joint_state"]


class Contract(unittest.TestCase):
    def test_seed_and_metadata_independence(self):
        for seed in (0, 1, 2):
            obs = observation()
            a = first(make(seed), obs)
            obs.update(
                layout_id=81,
                task_name="unused",
                extra_info={"detailed_instruction": "ignored"},
                additional_info={"env_origin": [5, 6, 7]},
            )
            np.testing.assert_array_equal(a, first(make(seed), obs))
            self.assertFalse(np.array_equal(a, first(make((seed + 1) % 3), obs)))
        for seed in (-1, 3, True, None):
            with self.assertRaises(ValueError):
                make(seed)

    def test_independent_slots_and_reset(self):
        p = make(1)
        p.update_obs_batch([observation(4), observation(1)])
        chunks = p.get_action_batch([1, 4])
        self.assertEqual([len(c) for c in chunks], [20, 20])
        one = chunks[0][0]["left_arm_joint_state"]
        np.testing.assert_array_equal(one, first(make(1), observation(1)))
        np.testing.assert_array_equal(one, p.get_action_batch([1])[0][0]["left_arm_joint_state"])
        self.assertEqual(p.model.requests, [0, 0])
        for _ in range(20):
            p.update_obs_batch([observation(4)])
        p.get_action_batch()
        self.assertEqual(p.model.requests, [0, 0, 20])
        self.assertEqual(p.history[1].step, 0)
        with self.assertRaises(ValueError):
            p.get_action_batch([1])
        p.reset()
        self.assertFalse(p.pending or p.history)
        with self.assertRaises(ValueError):
            p.get_action()
        self.assertFalse(np.array_equal(one, first(p, observation(1))))
        self.assertEqual(p.model.requests[-1], 0)

    def test_rejected_batch_does_not_shift_history_or_return_previous_actions(self):
        p = make(0)
        a, b = observation(0), observation(1)
        p.update_obs_batch([a, b])
        p.get_action_batch()
        a["instruction"] = "New observation"
        b["vision"]["cam_head"]["color"] = b"invalid"
        with self.assertRaises(ValueError):
            p.update_obs_batch([a, b])
        with self.assertRaises(ValueError):
            p.get_action_batch([0])
        self.assertEqual([h.step for h in p.history.values()], [0, 0])
        self.assertEqual(p.history[0].instruction, "Use the blocks.")
        p.update_obs_batch([a, observation(1)])
        self.assertEqual([h.step for h in p.history.values()], [1, 1])

    def test_snapshot_and_slot_validation(self):
        p = make(2)
        obs = observation()
        p.update_obs(obs)
        for camera in obs["vision"].values():
            camera["color"].fill(191)
        self.assertFalse(any(v.any() for v in p.history[0].current))
        for invalid in (False, -1, 0.1, "0"):
            with self.assertRaises(ValueError):
                p.get_action_batch([invalid])
            with self.assertRaises(ValueError):
                p.update_obs(observation(invalid))
        obs.pop("env_idx")
        with self.assertRaises(ValueError):
            p.update_obs_batch([obs, observation(1)])

    def test_camera_frame(self):
        position = [0, -0.41 + 0.5, 1.308 - np.sqrt(0.75)]
        pose = head_pose([*position, 1, 0, 0, 0])
        torch.testing.assert_close(pose[:3], torch.tensor([0.0, 0.0, 1.0]))
        torch.testing.assert_close(ENV_TO_CAMERA[:3, :3].det(), torch.tensor(1.0))

    def test_invalid_input_and_response(self):
        p = make(2)
        with self.assertRaises(ValueError):
            p.update_obs_batch([observation(), observation()])
        obs = observation()
        obs["state"]["left_ee_pose"] = [0] * 7
        with self.assertRaises(ValueError):
            p.update_obs(obs)
        obs = observation()
        obs["vision"]["cam_head"]["color"] = b"invalid"
        with self.assertRaises(ValueError):
            p.update_obs(obs)
        p.update_obs(observation())
        p.model.predict = lambda h, g: np.full((50, h.joints.size), np.nan)
        with self.assertRaises(ValueError):
            p.get_action()

    def test_failure_propagates_before_execution(self):
        class Client:
            def call(self, func_name, obs=None):
                if func_name == "get_action":
                    raise RuntimeError("inference error")

        class Environment:
            def is_episode_end(self):
                return False

            def get_obs(self):
                return observation()

        with self.assertRaisesRegex(RuntimeError, "inference error"):
            deploy.eval_one_episode(Environment(), Client())


class CheckpointTransfer(unittest.TestCase):
    def test_checked_alias_and_explicit_override(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            release = base / "checkpoints" / "MoraVLA"
            other = release.with_name("RoboDojo-MoraVLA-arx_x5-joint")
            other.mkdir(parents=True)
            cfg = dict(bench_name="RoboDojo", ckpt_name="MoraVLA", env_cfg_type="arx_x5", action_type="joint", seed=1)
            with self.assertRaises(FileNotFoundError):
                model.checkpoint_root(cfg, base)
            release.mkdir()
            self.assertEqual(model.checkpoint_root(cfg, base), release.resolve())
            self.assertEqual(model.checkpoint_root(dict(cfg, checkpoint_path=str(other)), base), other.resolve())
            with self.assertRaises(FileNotFoundError):
                model.checkpoint_root(dict(cfg, checkpoint_path="missing"), base)

    def test_runtime_rejects_wrong_artifacts_before_deserializing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = next(iter(download_checkpoint.FILES))
            (root / first).write_bytes(b"wrong artifact")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                model.Policy(root)

    def test_rejects_credentials_in_source_urls(self):
        with TemporaryDirectory() as directory, patch.object(download_checkpoint, "urlopen") as get:
            for source in ("https://example.invalid/path?param=1", "https://example.invalid/path#fragment"):
                with self.assertRaises(ValueError):
                    download_checkpoint.stage(source, Path(directory) / "installed")
            get.assert_not_called()

    def test_pinned_snapshot_only(self):
        with TemporaryDirectory() as tmp, patch("huggingface_hub.snapshot_download") as get:
            dest = Path(tmp) / "installed"
            for revision in (None, "main", "1234", "x" * 40):
                with self.assertRaises(ValueError):
                    download_checkpoint.stage(None, dest, repo_id="example/MoraVLA-RoboDojo", revision=revision)
            get.assert_not_called()
            self.assertFalse(dest.exists())

    def test_allowlist_integrity_and_existing_directory(self):
        files = {"config.json": hashlib.sha256(b"reference").hexdigest()}
        with TemporaryDirectory() as tmp, patch.object(download_checkpoint, "FILES", files):
            src = Path(tmp)
            dest = src / "installed"
            config = src / "config.json"
            config.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                download_checkpoint.stage(tmp, dest)
            self.assertFalse(dest.exists())
            config.write_bytes(b"reference")
            with patch("huggingface_hub.snapshot_download", return_value=tmp) as get:
                download_checkpoint.stage(
                    None, dest, repo_id="example/MoraVLA-RoboDojo", revision="a" * 40, local_files_only=True
                )
                get.assert_called_once_with(
                    repo_id="example/MoraVLA-RoboDojo",
                    repo_type="model",
                    revision="a" * 40,
                    allow_patterns=["config.json"],
                    local_files_only=True,
                )
            (dest / "config.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                download_checkpoint.stage(tmp, dest)
            self.assertEqual((dest / "config.json").read_bytes(), b"changed")


if __name__ == "__main__":
    unittest.main()
