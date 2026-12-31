"""One coordinator, one native VPP2 training launch per self-distillation round."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

from omegaconf import OmegaConf

from vpp2.cli import validate_config
from .posttrain import annotate, collect, configure_sandbox
from .self_distill.data.vpp2 import prepare as prepare_vpp2

POLICY = Path(__file__).resolve().parents[3]
DISTILL_CONFIG = POLICY / "model_code/configs/logic_s0_5/self_distill.yaml"
STAGES = ("rollout", "alignment", "prepare", "train")


def check_checkpoint(path, step=None, stats=None):
    """Inspect metadata without materializing large tensors."""
    import torch

    if path.is_dir() and step is None:
        from vpp2.weights import read_paired_heads

        read_paired_heads(path, stats or path / "dataset_stats.json")
        return
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if step is not None and payload.get("step") != step:
        raise ValueError(f"Wrong checkpoint step: {path}")
    if not payload.get("proprio_encoder") or not all(
        any(k.startswith(f"mixtures.{branch}.") for k in payload.get("mot", {}))
        for branch in ("video", "action")
    ):
        raise ValueError(f"Expected full joint weights: {path}")


def train(cfg, work, initial, number):
    prepared = work.parent / "prepare/dataset"
    if not initial.exists():
        raise FileNotFoundError(initial)
    paired = initial.is_dir()
    recipe = OmegaConf.merge(cfg.training, {
        "paths": {"data": str(prepared), "media": str(prepared / "media"), "wan": cfg.wan},
        "output_dir": str(work), "seed": cfg.seed + number - 1,
        "data": {"train": {"seed": cfg.seed + number - 1}},
        "evaluation": None, "eval_at_start": False, "eval_every": 0,
        "resume": None, "save_final_checkpoint": True,
        "init_bundle": str(initial) if paired else None,
        "resume_ckpt": None if paired else str(initial),
        "model": {"skip_dit_load_from_pretrain": not paired},
    })
    path = work / "recipe.yaml"
    OmegaConf.save(validate_config(recipe), path, resolve=True)
    env = dict(os.environ, NNODES="1", NODE_RANK="0", REQUIRE_RDMA="0",
               LOGIC_ACCELERATE_CONFIG=str(DISTILL_CONFIG.with_name("accelerate.yaml")))
    subprocess.run(["bash", POLICY / "train.sh", "--config", path], env=env, check=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cfg, stage=None, dry_run=False):
    root, initial = Path(cfg.output_dir), Path(cfg.init_checkpoint)
    steps = cfg.training.max_steps
    manifests = []
    if not dry_run:
        check_checkpoint(initial, stats=cfg.dataset.stats)
    for number in range(1, cfg.num_rounds + 1):
        folder = root / f"round_{number:03d}"
        source = Path(cfg.inputs_dir) / folder.name if cfg.inputs_dir else None
        pairs = folder / "alignment/annotations/review/pairs.jsonl"
        manifests.append(pairs)
        output = folder / f"train/checkpoints/weights/step_{steps:06d}.pt"
        state_path = folder / "round.json"
        state = dict(initial=str(initial), completed=[])
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state["initial"] != str(initial) or state["completed"] != list(STAGES[:len(state["completed"])]):
                raise ValueError(f"Inconsistent round state: {state_path}")
        print(f"{folder.name}: {initial} -> {output}", flush=True)
        for name in STAGES:
            if name in state["completed"]:
                if name == "rollout" and digest(folder / "rollout/rollouts.jsonl") != state["rollouts_sha256"]:
                    raise ValueError(f"Changed rollout manifest: {folder}")
                if name == "alignment" and digest(pairs) != state["pairs_sha256"]:
                    raise ValueError(f"Changed training pairs: {pairs}")
                if name == "train" and not dry_run:
                    check_checkpoint(output, steps)
                continue
            if stage and name != stage:
                raise ValueError(f"Run {folder.name} stage '{name}' before '{stage}'")
            print(f"  {name}", flush=True)
            if dry_run:
                if stage:
                    return
                continue
            work = folder / name
            if work.exists():
                # Preserve interrupted stages, including partial checkpoints.
                work.rename(folder / f"{name}.incomplete-{uuid4().hex[:8]}")
            work.mkdir(parents=True)
            if name == "rollout":
                collect(cfg, work, initial, number, source)
                state["rollouts_sha256"] = digest(work / "rollouts.jsonl")
            elif name == "alignment":
                annotate(cfg, work, source)
                state["pairs_sha256"] = digest(pairs)
            elif name == "prepare":
                selected = manifests if cfg.dataset.mix_previous_rounds else [pairs]
                state["segments"] = prepare_vpp2(selected, Path(cfg.dataset.stats), work / "dataset")
                subprocess.run(["bash", POLICY / "text_cache.sh", "--data", work / "dataset",
                                "--wan", cfg.wan], check=True)
            else:
                train(cfg, work, initial, number)
                check_checkpoint(output, steps)
                state["checkpoint"] = str(output)
            state["completed"].append(name)
            temporary = state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, indent=2) + "\n")
            temporary.replace(state_path)
            if stage:
                return
        initial = output
    if cfg.get("pipeline") and stage is None:
        from .posttrain import finetune

        return finetune(cfg, initial, dry_run, check_checkpoint)
    return initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", action="store_true", help="Run Sandbox rounds and then RoboDojo fine-tuning")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    parser.add_argument("--stage", choices=STAGES, help="Run just the next stage")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without running hooks or training")
    parser.add_argument("overrides", nargs="*", help="OmegaConf key=value overrides")
    args = parser.parse_args()
    if args.resume:
        if args.config or args.overrides:
            parser.error("--resume uses the saved configuration; omit --config and overrides")
        root = args.resume.resolve()
        cfg = OmegaConf.load(root / "self_distill.yaml")
        if bool(cfg.get("pipeline")) != args.pipeline:
            parser.error("Resume with the original train.sh subcommand (pipeline or self_distill)")
        if root != Path(cfg.output_dir):
            parser.error("Resume the original run directory")
        if "vlm" not in cfg or not cfg.training.data.train.get("allow_terminal_observation"):
            parser.error("Incompatible run format. Start a new run with init_checkpoint=<last joint .pt>")
    else:
        base = OmegaConf.load(DISTILL_CONFIG)
        if args.pipeline:
            base = OmegaConf.merge(base, OmegaConf.load(DISTILL_CONFIG.with_name("pipeline.yaml")))
        if args.config == Path(DISTILL_CONFIG.name) and not args.config.exists():
            args.config = None  # The bundled defaults are already loaded.
        cfg = OmegaConf.merge(base, OmegaConf.load(args.config) if args.config else {},
                              OmegaConf.from_dotlist(args.overrides))
        # Reject obsolete options instead of silently bypassing the selected workflow.
        unknown = set(cfg) - set(base)
        for section in ("rollout", "dataset", "vlm"):
            unknown.update(f"{section}.{key}" for key in set(cfg[section]) - set(base[section]))
        if unknown:
            parser.error(f"Unknown Sandbox settings: {', '.join(sorted(unknown))}")
        cfg.pipeline = args.pipeline
        if not cfg.init_checkpoint:
            parser.error("Set init_checkpoint to a joint .pt or paired directory")
        for name in ("num_rounds", "training.max_steps"):
            value = OmegaConf.select(cfg, name)
            if type(value) is not int or value <= 0:
                parser.error(f"{name} must be a positive integer")
        initial = Path(cfg.init_checkpoint).expanduser().resolve()
        cfg.init_checkpoint = str(initial)
        root = Path(cfg.output_dir).expanduser().resolve()
        cfg.output_dir = str(root)
        stats = initial / "dataset_stats.json" if initial.is_dir() else DISTILL_CONFIG.with_name("normalization_ee16.json")
        cfg.dataset.stats = str(Path(cfg.dataset.stats or stats).expanduser().resolve())
        cfg.wan = str(Path(cfg.training.paths.wan).expanduser().resolve())
        if cfg.inputs_dir:
            cfg.inputs_dir = str(Path(cfg.inputs_dir).expanduser().resolve())
        try:
            configure_sandbox(cfg, args.dry_run)
            if args.pipeline:
                from .posttrain import configure_finetune

                configure_finetune(cfg)
        except ValueError as error:
            parser.error(str(error))
    if "_base_" in cfg or "_base_" in cfg.training:
        parser.error("Self-distillation requires a standalone configuration without _base_")
    if cfg.training.data.train._target_ != "vpp2.datasets.lerobot.video_event_dataset.VideoEventDataset":
        parser.error("Sandbox training requires VideoEventDataset")
    validate_config(cfg.training)
    if args.dry_run:
        print(f"Plan only. No inputs loaded. Steps per round: {cfg.training.max_steps}")
        run(cfg, args.stage, True)
        return
    if int(os.environ.get("NNODES", "1")) != 1 or int(os.environ.get("NODE_RANK", "0")) != 0:
        parser.error("Launch one self-distillation coordinator on a single node")
    if not args.resume:
        if args.stage not in (None, "rollout"):
            parser.error("Start with rollout or use --resume for a later stage")
        if not initial.exists() or not Path(cfg.dataset.stats).is_file():
            parser.error("Missing initial checkpoint or normalization statistics")
        root.mkdir(parents=True)
        OmegaConf.save(cfg, root / "self_distill.yaml")
    with (root / "self_distill.yaml").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(cfg, args.stage)


if __name__ == "__main__":
    main()
