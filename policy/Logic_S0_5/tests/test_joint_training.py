"""CPU checks for the 36-step training path. No remote files or simulator required."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_code/src"))
CONFIG = ROOT / "model_code/configs/robodojo"
RECIPE = CONFIG / "train_100k.yaml"


def launch(name, *args, **env):
    return subprocess.check_output(
        ["bash", str(ROOT / name), *map(str, args)], text=True,
        env=dict(os.environ, PYTHON_BIN=sys.executable, **env),
    )


class RecipeTest(unittest.TestCase):
    def test_evaluation_alignment(self):
        data = yaml.safe_load(RECIPE.read_text())
        deploy = yaml.safe_load((ROOT / "deploy.yml").read_text())
        video, model = data["data"]["train"], data["model"]
        self.assertEqual(video["action_horizon"], deploy["action_horizon"])
        self.assertEqual(model["loss"]["action_prefix_steps"], deploy["replan_steps"])
        self.assertEqual(video["condition_history_stride"], deploy["history_stride"])
        self.assertEqual(model["action_dit_config"]["action_dim"], deploy["action_dim"])
        self.assertEqual(model["proprio_dim"], deploy["action_dim"])
        self.assertFalse(model["action_dit_config"]["use_gradient_checkpointing"])
        self.assertTrue(model["video_dit_config"]["use_gradient_checkpointing"])

    @unittest.skipUnless(importlib.util.find_spec("omegaconf"), "needs OmegaConf")
    def test_dry_run(self):
        for nodes, accumulation in [(1, 12), (12, 1)]:
            plan = json.loads(launch("train.sh", "--dry-run",
                                     f"gradient_accumulation_steps={accumulation}",
                                     NNODES=str(nodes), NPROC_PER_NODE="8", NODE_RANK="0"))
            self.assertEqual(plan["global_batch_size"], 288)
            self.assertEqual(plan["action_horizon"], 36)
            self.assertEqual(plan["loss"]["action_prefix_weight"], 2.0)
            self.assertEqual(plan["validation_action_shift"], 3.0)
            self.assertEqual(plan["benchmark_action_shift"], 1)


@unittest.skipUnless(all(importlib.util.find_spec(mod) for mod in
                        ("torch", "hydra", "pandas", "pyarrow", "av", "accelerate")),
                     "needs the training libraries")
class JointTrainingTest(unittest.TestCase):
    def test_action_loss_and_padding(self):
        import torch
        from vpp2.models.wan21_14b.vpp2 import VPP2

        losses = torch.ones(3, 36, requires_grad=True)
        pad = torch.zeros_like(losses, dtype=torch.bool)
        pad[1, 23:] = True
        pad[2] = True
        result = VPP2._action_loss_mean(losses, pad, 24, 2.0)
        torch.testing.assert_close(result, torch.tensor([1., 1., 0.]))
        result.sum().backward()
        self.assertEqual(losses.grad[0, 0], 2 * losses.grad[0, 24])
        self.assertTrue((losses.grad[pad] == 0).all())

    def test_joint_backward(self):
        """Keep the actual DiT and MoT computation, with a small latent grid and synthetic encodings."""
        import torch
        from omegaconf import OmegaConf
        from torch import nn
        from vpp2.cli import load_config
        from vpp2.models.wan21_14b.action_dit import ActionDiT
        from vpp2.models.wan21_14b.mot import MoT
        from vpp2.models.wan21_14b.vpp2 import VPP2
        from vpp2.models.wan21_14b.wan_video_dit import WanVideoDiT

        class TinyVAE(nn.Module):
            temporal_downsample_factor = 4

            def encode(self, videos, **kwargs):
                return [torch.randn(16, 1 + (x.shape[1] - 1) // 4, 4, 4) for x in videos]

        cfg = load_config(RECIPE).model
        tiny = dict(hidden_dim=32, ffn_dim=64, num_layers=1, num_heads=2,
                    attn_head_dim=16, text_dim=32, freq_dim=16)
        video = WanVideoDiT(**{**OmegaConf.to_container(cfg.video_dit_config), **tiny, "dim": 32})
        action = ActionDiT(**{**OmegaConf.to_container(cfg.action_dit_config), **tiny})
        model = VPP2(video, action, MoT(dict(video=video, action=action)), TinyVAE(),
                     text_dim=32, proprio_dim=16, action_visible_video_frames=5,
                     video_train_sampling_strategy=cfg.video_scheduler.train_sampling_strategy,
                     action_prefix_steps=cfg.loss.action_prefix_steps,
                     action_prefix_weight=cfg.loss.action_prefix_weight)
        batch = dict(video=torch.zeros(1, 3, 17, 32, 32), condition_video=torch.zeros(1, 3, 9, 32, 32),
                     action=torch.randn(1, 36, 16), proprio=torch.randn(1, 1, 16),
                     context=torch.randn(1, 128, 32), context_mask=torch.ones(1, 128, dtype=torch.bool),
                     clip_fea=torch.randn(1, 257, 1280), action_is_pad=torch.zeros(1, 36, dtype=torch.bool),
                     image_is_pad=torch.zeros(1, 17, dtype=torch.bool))
        loss, metrics = model(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(metrics), {"loss_video", "loss_action"})
        loss.backward()
        for branch in [video, action, model.proprio_encoder]:
            self.assertGreater(sum(p.grad.norm().item() for p in branch.parameters()
                                   if p.grad is not None), 0)

    def test_export_and_reuse(self):
        import torch
        from torch import nn
        from types import SimpleNamespace
        from vpp2.cli import load_config
        from vpp2.weights import load_paired_heads

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = root / "step_000020.pt"
            model = SimpleNamespace(action_expert=nn.Linear(2, 2), proprio_encoder=nn.Linear(2, 2))
            heads = {k: torch.ones_like(v) for k, v in model.action_expert.state_dict().items()}
            mot = {"mixtures.action." + k: v for k, v in heads.items()}
            mot["mixtures.video.weight"] = torch.zeros(2, 2)
            torch.save(dict(step=20, mot=mot, proprio_encoder=heads), saved)
            stats = CONFIG / "normalization_ee16.json"
            out = root / "local-probe"
            launch("export.sh", "--config", RECIPE, "--checkpoint", saved, "--stats", stats,
                   "--step", 20, "--output", out)
            cfg = load_config(RECIPE, [f"init_bundle={out}"])
            self.assertEqual(Path(cfg.model.dit_checkpoint_path).resolve(), (out / "video.pt").resolve())
            self.assertIsNone(cfg.model.action_dit_pretrained_path)
            load_paired_heads(model, out, stats)
            self.assertTrue((model.action_expert.weight == 1).all())
            self.assertTrue((model.proprio_encoder.weight == 1).all())
            wan = root / "wan"
            for filename in ("Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
                             "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                             "google/umt5-xxl/tokenizer_config.json"):
                (wan / filename).parent.mkdir(exist_ok=True, parents=True)
                (wan / filename).touch()
            cmd = [sys.executable, str(ROOT / "launch_policy.py"), "--dry-run", "--wan", str(wan),
                   "--bundle", str(out), "--ckpt"]
            settings = json.loads(subprocess.check_output(cmd + [out.name]))["settings"]
            self.assertEqual(settings["checkpoint_step"], 20)
            self.assertEqual(settings["action_horizon"], 36)
            self.assertNotEqual(subprocess.run(cmd + ["Logic-S0.5"], capture_output=True).returncode, 0)
            with self.assertRaisesRegex(ValueError, "horizon36"):
                load_config(RECIPE, ["data.train.action_horizon=32"])

    def test_prepared_index_and_real_dataloader(self):
        import av
        import numpy as np
        import pandas as pd
        import torch
        from torch.utils.data import default_collate
        from vpp2.cli import load_config
        from vpp2.preflight import validate_batch_contract, validate_preflight_config
        from vpp2.runtime import build_datasets

        with tempfile.TemporaryDirectory() as tmp:
            root, prepared = Path(tmp), Path(tmp) / "prepared"
            n = 80
            with av.open(str(root / "test.mp4"), "w") as output:
                stream = output.add_stream("mpeg4", rate=25)
                stream.width, stream.height = 880, 480
                frame = np.zeros((480, 880, 3), dtype=np.uint8)
                for i in range(n):
                    frame[:, :, 0] = i
                    output.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
                output.mux(stream.encode())
            state = np.zeros((n, 16), dtype=np.float32)
            state[:, [3, 11]] = 1
            state[30:, 7] = 1
            pd.DataFrame({"frame_index": range(n), "raw_frame_index": range(n),
                          "action": list(state), "observation.state": list(state)}).to_parquet(root/"data.parquet")
            pd.DataFrame([dict(episode_index=i, task_name="cover_blocks", dimension="memory",
                               video_path="test.mp4", parquet_path="data.parquet", fps=25,
                               trim_start=0, trim_end=n, training_prompt="Cover blocks") for i in range(2)]
                         ).to_csv(root/"metadata.csv", index=False)
            split = dict(held_out=[dict(episode_index=1, task_name="cover_blocks")],
                         train_episodes=1, val_episodes=1)
            (root/"split.json").write_text(json.dumps(split))
            launch("process_data.sh", "prepare", "--metadata", root/"metadata.csv",
                   "--media-root", root, "--output", prepared, "--holdout", root/"split.json")
            embed = prepared/"text_embeds/prompt_00000.pt"
            embed.parent.mkdir()
            torch.save(dict(context=torch.zeros(128, 4096), mask=torch.ones(128)), embed)
            cfg = load_config(RECIPE, [f"paths.data={prepared}", f"paths.media={root}",
                                       "data.train.balance_weight_overrides=null", "preflight.enabled=true"])
            with patch("vpp2.utils.misc.get_work_dir", return_value=tmp):
                ds, _ = build_datasets(cfg.data)
            self.assertTrue(ds._critical_phase.active)
            self.assertTrue(ds._critical_phase.core.any())
            check = validate_preflight_config(cfg)
            shapes = validate_batch_contract(default_collate([ds[0]]), "joint",
                                            video_size=check["video_size"], **check["contract_kwargs"])
            self.assertEqual(shapes["action"], [36, 16])
            self.assertEqual(shapes["video"], [3, 17, 240, 416])
