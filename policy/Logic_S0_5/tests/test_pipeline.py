"""Exercise the Sandbox → RoboDojo handoff without a simulator or GPU."""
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


class Annotations:
    name = model_id = annotation_source = "test"

    def __init__(self):
        self.calls = []

    def annotate(self, messages, schema):
        properties = schema["properties"]
        frames = [int(item["text"].split()[2].rstrip(",")) for item in messages[1]["content"]
                  if item.get("text", "").startswith("Source frame ")]
        if "candidates" in properties:
            self.calls.append("proposals")
            return dict(candidates=[], visibility_limit="")
        first, last = (frames[1], frames[-2]) if len(self.calls) % 4 == 3 else (frames[0], frames[-1])
        span = dict(window=dict(first_frame=first, last_frame=last),
                    evidence=[dict(frame=i, observation="visible") for i in (first, last)])
        if "failure_frame" in properties:
            self.calls.append("failure")
            return dict(**span, status="localized", operation="lift", summary="missed",
                        first_cue="open", last_cue="closed", completion_cue="raised",
                        phase="grasp", mode="wrong_state", failure_frame=last, observed_cause="slipped")
        self.calls.append("success")
        return dict(**span, status="matched", rationale="lifted", completion_visible=True, completion_frame=last)


def recording(root):
    """A 101-frame recording and a tiny public split with an indexed trajectory."""
    import av
    import numpy as np
    import pandas as pd
    from vpp2.data import prepare

    n = 101
    for name, color in [("success", 0), ("failure", 1)]:
        with av.open(str(root / f"{name}.mp4"), "w") as out:
            stream = out.add_stream("mpeg4", rate=25)
            stream.width, stream.height = 880, 480
            frame = np.zeros((480, 880, 3), dtype=np.uint8)
            for i in range(n):
                frame[:, :, color] = i
                out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            out.mux(stream.encode())
    state = np.zeros((n, 16), dtype=np.float32)
    state[:, [3, 11]] = 1
    state[:, 0] = np.arange(n)
    state[30:, 7] = 1
    columns = [f"{kind}_{i}" for kind in ("action", "state") for i in range(16)]
    pd.DataFrame(np.tile(state[:-1], (1, 2)), columns=columns).to_csv(root / "actions.csv", index_label="frame")
    pd.DataFrame({"frame_index": range(n), "raw_frame_index": range(n), "action": list(state),
                  "observation.state": list(state)}).to_parquet(root / "table.parquet")
    pd.DataFrame([dict(episode_index=i, task_name="cover_blocks", dimension="memory",
                       video_path="success.mp4", parquet_path="table.parquet", fps=25,
                       trim_start=0, trim_end=n, training_prompt="Cover blocks") for i in range(2)]
                 ).to_csv(root / "metadata.csv", index=False)
    split = dict(held_out=[dict(episode_index=1, task_name="cover_blocks")], train_episodes=1, val_episodes=1)
    (root / "split.json").write_text(json.dumps(split))
    prepare(root / "metadata.csv", root, ROOT / "model_code/configs/robodojo/normalization_ee16.json",
            root / "public", root / "split.json")
    (root / "fixture_sandbox.py").write_text("""
from pathlib import Path
import json

def collect(*, checkpoint, output, seed):
    root = Path(__file__).parent
    with (root / 'used').open('a') as f:
        print(checkpoint, seed, file=f)
    row = dict(task_id='cover_blocks', scene_id='test', instruction='Cover blocks', policy_id=str(checkpoint))
    good = dict(row, episode_id='a', success=True, video=str(root / 'success.mp4'),
                fps=25, actions=str(root / 'actions.csv'), action_columns=[f'action_{i}' for i in range(16)],
                state_columns=[f'state_{i}' for i in range(16)])
    bad = dict(row, episode_id='b', success=False, video=str(root / 'failure.mp4'))
    (output / 'rollouts.jsonl').write_text(json.dumps(good) + '\\n' + json.dumps(bad))
    return 'rollouts.jsonl'
""")


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in
                         ("torch", "hydra", "pandas", "pyarrow", "av", "accelerate", "imageio_ffmpeg")),
                     "needs the training libraries")
class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "run"
        env = patch.dict(os.environ, PYTHON_BIN=sys.executable, NNODES="1", NODE_RANK="0",
                         NPROC_PER_NODE="8", LOGIC_POLICY_DIR=str(ROOT),
                         LOGIC_S0_5_WAN_ROOT=str(self.root), VPP2_PREPARED=str(self.root / "public"),
                         VPP2_MEDIA_ROOT=str(self.root),
                         PYTHONPATH=os.pathsep.join([str(self.root), str(ROOT / "model_code/src"),
                                                     os.environ.get("PYTHONPATH", "")]))
        env.start()
        self.addCleanup(env.stop)

    def test_dry_run(self):
        plan = subprocess.check_output(
            ["bash", "policy/Logic_S0_5/train.sh", "pipeline", "--dry-run", "init_checkpoint=base.pt",
             f"output_dir={self.out}"], cwd=ROOT.parents[1], text=True)
        self.assertIn("RoboDojo fine-tuning: " + str(self.out / "round_002/train/checkpoints/weights/step_001000.pt"), plan)
        self.assertIn("robodojo_finetune/checkpoints/weights/step_100000.pt", plan)
        self.assertFalse(self.out.exists())

    def test_missing_recording_is_reported_before_annotation(self):
        folder = self.root / "round_001"
        folder.mkdir()
        (folder / "rollouts.jsonl").touch()
        result = subprocess.run(
            ["bash", ROOT / "train.sh", "pipeline", "init_checkpoint=base.pt", f"inputs_dir={self.root}",
             f"output_dir={self.out}"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("round_002/rollouts.jsonl", result.stderr)
        self.assertFalse(self.out.exists())

    def test_milk_replay(self):
        from logic_s0_5.self_distill.data.vpp2 import prepare

        milk = ROOT / "examples/milk"
        subprocess.check_output(["bash", ROOT / "process_data.sh", "self-distill", "--backend", "replay",
                                 "--rollouts", milk / "rollouts.jsonl", "--annotations", milk / "expected",
                                 "--output", self.out])
        pairs = self.out / "review/pairs.jsonl"
        pair = json.loads(pairs.read_text())
        self.assertEqual((pair["first_frame"], pair["last_frame"], pair["action_count"]), (66, 125, 59))
        self.assertEqual(len(json.loads((pairs.parent / pair["frame_map"]).read_text())), 60)
        with self.assertRaisesRegex(ValueError, "EE16"):
            prepare(pairs, ROOT / "model_code/configs/logic_s0_5/normalization_ee16.json", self.root / "invalid")

    def test_public_preparation_retries_only_missing_stages(self):
        from omegaconf import OmegaConf
        from logic_s0_5.posttrain import prepare_public

        source = self.root / "raw"
        media, data = self.root / "media", self.root / "data"
        (source / "meta").mkdir(parents=True)
        (source / "meta/info.json").touch()
        cfg = OmegaConf.create(dict(source=str(source), wan=str(self.root),
                                    finetune=dict(paths=dict(media=str(media), data=str(data)))))
        calls = []

        def prepare(cmd, **kwargs):
            if Path(cmd[1]).name == "text_cache.sh":
                calls.append("cache")
                self.assertEqual(cmd[3], data)
                (data / "cache.pt").write_bytes(b"embedded")
                return
            self.assertEqual(Path(cmd[1]).name, "process_data.sh")
            calls.append(cmd[2])
            target = cmd[cmd.index("--output") + 1]
            target.mkdir()
            if cmd[2] == "convert":
                (target / "full_episode_metadata.csv").touch()
            elif calls.count("prepare") == 1:
                raise RuntimeError("interrupted")
            else:
                (target / "train.csv").touch()
                (target / "prompts.json").write_text('{"task": "cache.pt"}')

        with patch("subprocess.run", side_effect=prepare):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                prepare_public(cfg)
            self.assertFalse(data.exists())
            prepare_public(cfg)
            prepare_public(cfg)
        self.assertEqual(calls, ["convert", "prepare", "prepare", "cache"])

    def test_two_rounds_and_finetune(self):
        self.exercise_rounds(pipeline=True)

    def test_standalone_resume_and_mix(self):
        self.exercise_rounds(pipeline=False)

    def exercise_rounds(self, pipeline):
        import torch
        from logic_s0_5 import recursive_trainer, sandbox
        from vpp2.cli import load_config
        from vpp2.runtime import build_datasets

        recording(self.root)
        (self.root / "config.json").write_text("{}")
        parents = [self.root / "base.pt"]
        backend = Annotations()
        real = subprocess.run

        def save(path, step):
            path.parent.mkdir(parents=True, exist_ok=True)
            t = torch.ones(1)
            torch.save(dict(step=step, mot={"mixtures.action.x": t, "mixtures.video.x": t},
                            proprio_encoder={"x": t}), path)

        def run(cmd, **kwargs):
            if cmd[1] == "-m" and cmd[3] == "self-distill":
                with patch.object(sys, "argv", list(map(str, cmd[2:]))), \
                        patch("logic_s0_5.self_distill.vlm.LocalVLLM", return_value=backend):
                    sandbox.main()
            elif Path(cmd[1]).name == "text_cache.sh":
                path = cmd[3] / "text_embeds/prompt_00000.pt"
                path.parent.mkdir()
                torch.save(dict(context=torch.zeros(128, 4096), mask=torch.ones(128)), path)
            elif Path(cmd[1]).name == "train.sh":
                cfg = load_config(cmd[3])
                plan = json.loads(real([*cmd, "--dry-run"], **kwargs, capture_output=True).stdout)
                for key in ("video_initializer", "action_initializer"):
                    self.assertEqual(plan[key], str(parents[-1]))
                self.assertEqual(plan["global_batch_size"], 288)
                self.assertIsNone(cfg.resume)
                self.assertTrue(cfg.resume_ckpt_load_video)
                with patch("vpp2.utils.misc.get_work_dir", return_value=cfg.output_dir):
                    ds, _ = build_datasets(cfg.data)
                self.assertEqual(tuple(ds[0]["action"].shape), (36, 16))
                if len(parents) < 3:
                    self.assertTrue(ds.allow_terminal_observation)
                    data = Path(cfg.paths.data)
                    self.assertEqual(Path(cfg.paths.media), data / "media")
                    self.assertEqual(cfg.model.action_dit_config.action_dim, 16)
                    self.assertEqual(cfg.data.train.action_horizon, 36)
                    self.assertEqual(cfg.model.loss.action_prefix_steps, 24)
                    self.assertEqual(cfg.model.loss.action_prefix_weight, 2.0)
                    self.assertEqual(ds.metadata.iloc[0]["video_path"], "episode_000000.mp4")
                    self.assertEqual(ds.metadata.iloc[0]["video_trim_end"], 81)
                    self.assertEqual(ds.metadata.iloc[0]["trim_end"], 80)
                    episodes = 1 if pipeline else len(parents)
                    self.assertFalse((data / "critical_index").exists())
                    self.assertEqual(ds.video_start_steps.tolist(), [0] * episodes)
                    self.assertTrue(ds._build_raw_sample(0, step_idx=0)["condition_image_is_pad"][1:-1].all())
                    self.assertEqual(ds.segment_sampling_mode, "step_uniform")
                    self.assertEqual(ds.trajectory_lengths.tolist(), [80] * episodes)
                    self.assertEqual(ds._build_raw_sample(0, step_idx=0)["action"]["default"][0, 0], 10)
                    end = ds._build_raw_sample(0, step_idx=79)
                    self.assertEqual(end["action"]["default"][0, 0], 89)
                    self.assertEqual(int(end["action_is_pad"].sum()), 35)
                    self.assertEqual(end["image_is_pad"].tolist(), [False, False] + [True] * 15)
                else:
                    self.assertTrue(pipeline)
                    self.assertFalse(ds.allow_terminal_observation)
                    self.assertTrue(ds._critical_phase.active)
                    self.assertEqual(cfg.paths.data, str(self.root / "public"))
                    self.assertEqual(cfg.max_steps, 100000)
                parents.append(Path(cfg.output_dir) / f"checkpoints/weights/step_{cfg.max_steps:06d}.pt")
                save(parents[-1], cfg.max_steps)
            else:
                return real(cmd, **kwargs)

        save(parents[0], 7)
        command = ["train", "--pipeline"] if pipeline else ["train"]
        args = [*command, f"init_checkpoint={parents[0]}", f"output_dir={self.out}",
                "rollout.collector=fixture_sandbox:collect", "vlm.samples=11", f"vlm.model_path={self.root}"]
        args.append("finetune.data.train.balance_weight_overrides=null" if pipeline
                    else "dataset.mix_previous_rounds=true")
        resume = [*command, "--resume", str(self.out)]

        def invoke(argv):
            with patch.object(sys, "argv", argv):
                recursive_trainer.main()

        with patch("subprocess.run", side_effect=run):
            if pipeline:
                invoke(args)
            else:
                invoke([*args, "--stage", "rollout"])
                with patch.object(recursive_trainer, "train", side_effect=RuntimeError("interrupted")):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        invoke(resume)
                state = json.loads((self.out / "round_001/round.json").read_text())
                self.assertEqual(state["completed"], ["rollout", "alignment", "prepare"])
                self.assertFalse((self.out / "round_002").exists())
                invoke(resume)
                self.assertTrue(list((self.out / "round_001").glob("train.incomplete-*")))
            invoke(resume)
        self.assertEqual(backend.calls, ["proposals", "failure", "success", "success"] * 2)
        self.assertEqual((self.root / "used").read_text().splitlines(), [f"{parents[i]} {100008+i}" for i in range(2)])
        if not pipeline:
            self.assertEqual(len(parents), 3)
            self.assertFalse((self.out / "robodojo_finetune").exists())
            (self.out / "round_001/alignment/annotations/review/pairs.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed training pairs"):
                invoke(resume)
            return
        self.assertEqual(len(parents), 4)
        from logic_s0_5.self_distill.data.vpp2 import prepare

        aligned = self.out / "round_002/alignment"
        stats = ROOT / "model_code/configs/logic_s0_5/normalization_ee16.json"
        self.assertEqual(prepare(aligned / "annotations/review/pairs.jsonl", stats, self.root / "clips"), 1)
        # The one-click route must publish exactly the standalone converter's dataset.
        prepared = self.out / "round_002/prepare/dataset"
        for path in (self.root / "clips").rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (prepared / path.relative_to(self.root / "clips")).read_bytes())
        status = json.loads((self.out / "robodojo_finetune/complete.json").read_text())
        self.assertEqual(status, dict(initial=str(parents[2]), checkpoint=str(parents[3])))
