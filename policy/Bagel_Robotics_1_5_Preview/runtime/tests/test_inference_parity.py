"""Tests for Hydra `_target_` rewriting, modular reachability filter, TemporalEnsemble, and XPolicyLab entrypoints."""
from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec, patch
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bagel_robotics.inference.temporal_ensemble import TemporalEnsemble  # noqa: E402


def _ee_step(i):
    return {
        "left_ee_pose": [0., 0., 0., 1., 0., 0., 0.],
        "left_ee_joint_state": [i],
        "right_ee_pose": [1., 0., 0., 1., 0., 0., 0.],
        "right_ee_joint_state": [0.],
    }


class TestInferenceParity(unittest.TestCase):
    def test_temporal_ensemble_two_chunk_and_exp_multi(self) -> None:
        te = TemporalEnsemble(horizon=32, replan_steps=16, mode="two_chunk", new_weight=0.9, old_weight=0.1)
        chunk0 = np.zeros((32, 16), dtype=np.float32)
        chunk0[:, 0] = 1.0
        chunk0[:, 3] = 1.0
        chunk0[:, 11] = 1.0
        out0 = te.apply(chunk0)
        self.assertEqual(out0.shape, (16, 16))
        np.testing.assert_allclose(out0[:, 0], 1.0)

        chunk1 = chunk0.copy()
        chunk1[:, 0] = 2.0
        out1 = te.apply(chunk1)
        # 0.9 * 2.0 + 0.1 * 1.0 = 1.9
        np.testing.assert_allclose(out1[:, 0], 1.9, atol=1e-6)

        te_exp = TemporalEnsemble(horizon=32, replan_steps=8, mode="exp_multi")
        e0 = te_exp.apply(chunk0)
        e1 = te_exp.apply(chunk1)
        self.assertEqual(e0.shape, (8, 16))
        self.assertEqual(e1.shape, (8, 16))

    def test_hydra_target_rewriting_and_reachability_filter(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch required to import bagel_robotics.model.loader / fast_exact")

        from bagel_robotics.inference.fast_exact import is_history_step_reachable
        from bagel_robotics.model.loader import action_config

        legacy_payload = {
            "format": "vpp2_wan21_action_v1",
            "resolved_config": {
                "model": {"_target_": "vpp2.runtime.create_vpp2_wan21_14b"},
                "data": {
                    "train": {
                        "processor": {
                            "_target_": "fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor",
                            "action_state_transform": {
                                "_target_": "vpp2.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign"
                            },
                            "image_transform": {
                                "_target_": "vpp2.datasets.lerobot.transforms.image.ToTensor"
                            },
                        }
                    }
                },
            },
        }
        rewritten = action_config(legacy_payload)
        self.assertEqual(rewritten["model"]["_target_"], "bagel_robotics.model.loader.create_world_action_model")
        proc = rewritten["data"]["train"]["processor"]
        self.assertEqual(proc["_target_"], "bagel_robotics.data.normalizer.BagelProcessor")
        self.assertEqual(
            proc["action_state_transform"]["_target_"],
            "bagel_robotics.data.normalizer.ConcatLeftAlign",
        )
        self.assertEqual(proc["image_transform"]["_target_"], "bagel_robotics.data.normalizer.ToTensor")

        # Verify exact modular reachability: every step ever requested by R*k - 25*m must return True
        R = 16
        reachable = {step for step in range(400) if is_history_step_reachable(step, R, 25, 8)}
        for k in range(1, 25):
            replan_step = R * k
            self.assertIn(replan_step, reachable)
            for m in range(8):
                req = replan_step - 25 * m
                if req > 0:
                    self.assertIn(req, reachable)

    def test_legacy_client_fields_and_bagel_precedence(self) -> None:
        from bagel_robotics.episode import client_id_from, observation_history_from, skips_vision

        previous = [{"env_idx": 0}]
        obs = {"_vpp2_client_id": "old", "_vpp2_skip_vision": True, "_vpp2_observation_history": previous}
        self.assertEqual(client_id_from(obs), "old")
        self.assertTrue(skips_vision(obs))
        self.assertIs(observation_history_from(obs), previous)

        current = [{"env_idx": 1}]
        obs.update(_bagel_client_id="new", _bagel_skip_vision=False, _bagel_observation_history=current)
        self.assertEqual(client_id_from(obs), "new")
        self.assertFalse(skips_vision(obs))
        self.assertIs(observation_history_from(obs), current)

    @patch.dict(os.environ, {"BAGEL_DISABLE_FAST_EXACT": "0"})
    def test_episode_packets_resets_and_early_termination(self) -> None:
        policy_dir = _REPO_ROOT.parent
        if policy_dir.parent.parent.name != "XPolicyLab":
            self.skipTest("XPolicyLab adapter checkout required")
        with patch.object(sys, "path", [str(policy_dir.parents[2]), *sys.path]):
            deploy = import_module(f"XPolicyLab.policy.{policy_dir.name}.deploy")
            from XPolicyLab.utils.process_data import decode_obs_images, encode_image_bit

            class Episode:
                step = 0
                robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
                deploy_cfg = {"protocol": "ws"}

                def get_obs(self):
                    return {
                        "state": _ee_step(self.step),
                        "vision": {camera: {"color": image} for camera in (
                            "cam_head", "cam_left_wrist", "cam_right_wrist"
                        )},
                    }

                def is_episode_end(self):
                    return self.step == 35

                def take_action(self, action):
                    self.step += 1

            def call(func_name, obs=None):
                calls.append((func_name, obs))
                if func_name == "get_action":
                    return [_ee_step(i) for i in range(16)]

            rgb = np.full((8, 8, 3), [210, 80, 11], np.uint8)
            for image, field in [(rgb, "_bagel_observation_history"),
                                 (encode_image_bit(rgb), "__xpolicylab_batch_observations__")]:
                calls = []
                episode = Episode()
                deploy.eval_one_episode(episode, SimpleNamespace(call=call))
                self.assertEqual(episode.step, 35)
                self.assertEqual(episode.deploy_cfg, {"protocol": "ws"})
                self.assertFalse(hasattr(episode, "action_type"))
                self.assertEqual([name for name, _ in calls], ["reset", "reset_client"] + ["get_action"] * 3)
                client_id = calls[1][1]["_bagel_client_id"]
                self.assertTrue(all(payload["_bagel_client_id"] == client_id for _, payload in calls[2:]))
                packets = [decode_obs_images(payload)[field] for _, payload in calls[2:]]
                self.assertEqual(list(map(len, packets)), [1, 16, 16])
                for tick, obs in enumerate(item for packet in packets for item in packet):
                    self.assertEqual(obs["_bagel_client_id"], client_id)
                    self.assertEqual(obs["state"]["left_ee_joint_state"], [tick])
                    keep = any((tick + 25 * lag) % 16 == 0 for lag in range(8))
                    self.assertEqual("vision" in obs, keep)
                    self.assertEqual(obs.get("_bagel_skip_vision", False), not keep)
                    if keep:
                        np.testing.assert_allclose(obs["vision"]["cam_head"]["color"], rgb, atol=3)

    def test_native_client_validates_whole_ee_response_before_execution(self) -> None:
        policy_dir = _REPO_ROOT.parent
        if policy_dir.parent.parent.name != "XPolicyLab":
            self.skipTest("XPolicyLab adapter checkout required")
        with patch.object(sys, "path", [str(policy_dir.parents[2]), *sys.path]):
            deploy = import_module(f"XPolicyLab.policy.{policy_dir.name}.deploy")
            rgb = np.zeros((8, 8, 3), np.uint8)
            obs = {"state": _ee_step(0), "vision": {k: {"color": rgb} for k in (
                "cam_head", "cam_left_wrist", "cam_right_wrist"
            )}}
            # The stock simulator supplies real robot dimensions but no action_type.
            for batch in (False, True):
                for case in ("valid", "missing", "mixed", "width", "nan", "conflict"):
                    with self.subTest(batch=batch, case=case):
                        steps = []
                        env = SimpleNamespace(
                            robot_action_dim_info={"arm_dim": [6, 6], "ee_dim": [1, 1]},
                            deploy_cfg={"protocol": "ws"}, is_episode_end=lambda: len(steps) == 16,
                            get_obs=lambda: obs, take_action=steps.append,
                            get_running_env_idx_list=lambda: [3, 7], get_obs_batch=lambda ids: [obs] * len(ids),
                            take_action_batch=lambda actions, ids: steps.append(actions),
                        )
                        chunks = [[_ee_step(i + 16 * j) for i in range(16)] for j in range(2 if batch else 1)]
                        last = chunks[-1][-1]
                        if case == "missing":
                            del last["left_ee_pose"]
                        elif case == "mixed":
                            last["left_arm_joint_state"] = [0.] * 6
                        elif case == "width":
                            last["right_ee_pose"].pop()
                        elif case == "nan":
                            last["right_ee_joint_state"] = [np.nan]
                        elif case == "conflict":
                            env.deploy_cfg["action_type"] = "joint"
                        config = env.deploy_cfg.copy()

                        def call(func_name, obs=None):
                            if func_name in ("get_action", "get_action_batch"):
                                return chunks if batch else chunks[0]

                        loop = deploy.eval_one_episode_batch if batch else deploy.eval_one_episode
                        if case == "valid":
                            loop(env, SimpleNamespace(call=call))
                            self.assertEqual(steps, [[_ee_step(i), _ee_step(i+16)] if batch else _ee_step(i)
                                                     for i in range(16)])
                        else:
                            with self.assertRaises((KeyError, ValueError)):
                                loop(env, SimpleNamespace(call=call))
                            self.assertEqual(steps, [])
                        self.assertEqual(env.deploy_cfg, config)
                        self.assertFalse(hasattr(env, "action_type"))

    @patch.dict(os.environ, {"BAGEL_DISABLE_FAST_EXACT": "0"})
    def test_policy_calls_the_real_solver_signature_and_resets_history(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required for model signature test")
        from bagel_robotics.inference.policy import RoboDojoPolicy
        from bagel_robotics.model.world_action_model import WorldActionModel

        # Avoid loading a GPU checkpoint. Autospec rejects stale solver keywords.
        solver = create_autospec(WorldActionModel.infer_action, return_value={"action": torch.zeros(32, 16)})
        policy = RoboDojoPolicy.__new__(RoboDojoPolicy)
        policy.__dict__.update(
            model=SimpleNamespace(infer_action=lambda **kw: solver(None, **kw)),
            base_seed=0, video_seed_offset=1_000_003, history_buffer_size=177,
            history_condition_frames=8, history_stride=25, history_include_episode_first=True,
            action_horizon=32, output_action_dim=16, num_inference_steps=10,
            num_video_frames=17, sigma_shift=1.0, tiled=False, negative_prompt="",
            text_cfg_scale=1.0, rand_device="cpu", clip_condition_mode="anchor", clip_current_weight=0.0,
            _normalize_state=lambda v: torch.from_numpy(v)[None],
            _denormalize_action=lambda x: x.numpy()[None],
        )
        for field in policy._PER_ENV_STATE:
            setattr(policy, field, {})
        for length in (193, 1):
            policy.reset()
            self.assertTrue(all(not getattr(policy, f) for f in policy._PER_ENV_STATE))
            for t in range(length):
                image = torch.full((1, 3, 2, 2), t / 255.0 * 2.0 - 1.0)
                policy._latest_image_by_env[0] = image
                policy._record_history_frame(image, 0)
                if t % 16:
                    continue
                policy._infer_action_chunk({"joint_action": {"vector": [t] * 16}}, "stack bowls")
                kw = solver.call_args.kwargs
                steps = [0] + [max(0, t - 25 * n) for n in reversed(range(8))]
                self.assertEqual(kw["_fast_selected_steps"], steps)
                self.assertEqual(kw["condition_video"].shape, (1, 3, 9, 2, 2))
                pixels = (kw["condition_video"][0, 0, :, 0, 0] + 1.0).mul(127.5).round().tolist()
                self.assertEqual(pixels, steps)
                self.assertEqual(kw["proprio"].tolist(), [[t] * 16])
                self.assertEqual((kw["seed"], kw["video_seed"]), (t // 16, t // 16 + 1_000_003))

    def test_adapter_entrypoints_are_self_contained(self) -> None:
        policy = _REPO_ROOT.parent
        for name in (
            "README.md", "__init__.py", "install.sh", "model.py", "deploy.py", "deploy.yml",
            "eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh",
            "download_checkpoint.sh", "download_checkpoint.py", "artifact_manifest.json",
            "runtime/pyproject.toml", "runtime/bagel_robotics/resources/artifacts.json",
        ):
            with self.subTest(name=name):
                path = policy / name
                self.assertTrue(path.is_file())
                self.assertEqual(path.resolve(), path)


if __name__ == "__main__":
    unittest.main()
