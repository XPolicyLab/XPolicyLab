"""Small command surface for the released RoboDojo joint training pipeline."""

import argparse
import json
import math
import os
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "robodojo"


def load_config(path, overrides=(), *, settings=None):
    from omegaconf import OmegaConf

    def read(path, parents=()):
        path = Path(path).resolve()
        if path in parents:
            raise ValueError(f"Cyclic configuration inheritance: {path}")
        value = OmegaConf.load(path)
        base = value.pop("_base_", None)
        return value if base is None else OmegaConf.merge(
            read(path.parent / base, (*parents, path)), value
        )

    cfg = OmegaConf.merge(read(path), settings or {}, OmegaConf.from_dotlist(list(overrides)))
    return validate_config(cfg)


def validate_config(cfg):
    """Validate a complete joint recipe and bind its checkpoint paths."""
    if cfg.train_mode != "joint" or cfg.checkpoint_mode != "full":
        raise ValueError("Only full joint training is supported")
    m, d = cfg.model, cfg.data.train
    if (
        m.action_dit_config.hidden_dim,
        m.action_dit_config.ffn_dim,
        m.action_dit_config.num_layers,
    ) != (1024, 4096, 40):
        raise ValueError("Expected the reference Action2B architecture")
    if m.get("joint_denoising", False) or m.video_lora.enabled:
        raise ValueError("Joint denoising and LoRA are not part of this release")
    if (d.action_horizon, d.condition_history_frames, d.condition_history_stride) != (36, 8, 25):
        raise ValueError("Logic-S0.5 requires horizon36/history8/stride25")
    if (m.action_dit_config.action_dim, m.proprio_dim, d.processor.action_output_dim,
            d.processor.proprio_output_dim) != (16, 16, 16, 16):
        raise ValueError("RoboDojo arx_x5 requires EE16 actions and states")
    if (list(d.video_size), d.num_frames, d.action_video_freq_ratio,
            d.condition_include_episode_first, d.condition_history_target_prefix) != (
                [240, 416], 65, 4, True, True):
        raise ValueError("Expected 240x416, 65 native frames, stride 4, anchor and history prefix")
    if (type(m.loss.action_prefix_steps) is not int
            or not 0 <= m.loss.action_prefix_steps <= d.action_horizon
            or not math.isfinite(m.loss.action_prefix_weight)
            or m.loss.action_prefix_weight <= 0):
        raise ValueError("Invalid action prefix length or weight")
    if cfg.resume_ckpt and m.skip_dit_load_from_pretrain:
        # The joint checkpoint supplies both experts before optimizer setup.
        m.dit_checkpoint_path = m.action_dit_pretrained_path = cfg.resume_ckpt
    if cfg.get("init_bundle"):
        if cfg.resume_ckpt or m.skip_dit_load_from_pretrain:
            raise ValueError("A paired initializer cannot be combined with resume_ckpt or skipped weights")
        cfg.init_bundle = str(Path(cfg.init_bundle).expanduser().resolve())
        m.dit_checkpoint_path = str(Path(cfg.init_bundle) / "video.pt")
        m.action_dit_pretrained_path = None
    if cfg.get("lr_tail"):
        from .utils.lr_continuation import joint_multiplier

        if cfg.get("lr_continuation") or cfg.lr_scheduler_type != "cosine":
            raise ValueError("lr_tail requires cosine training without lr_continuation")
        joint_multiplier(0, cfg.warmup_steps, cfg.lr_tail)
        if not 0 < int(cfg.max_steps) <= int(cfg.lr_tail.end_step):
            raise ValueError("max_steps must be inside the joint LR schedule")
        if float(cfg.lr_min_ratio) != float(cfg.lr_tail.start_ratio):
            raise ValueError("lr_min_ratio must match lr_tail.start_ratio")
    if cfg.get("lr_continuation"):
        from .utils.lr_continuation import continuation_multiplier

        spec = cfg.lr_continuation
        continuation_multiplier(int(spec.start_step), spec)
        if not cfg.resume or cfg.resume_ckpt:
            raise ValueError("Continuation requires resume=<full training-state directory>")
        if not int(spec.start_step) < int(cfg.max_steps) <= int(spec.end_step):
            raise ValueError("max_steps must be inside the LR continuation interval")
    return cfg


def train(args):
    cfg = load_config(args.config, args.overrides)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    global_batch = cfg.batch_size * cfg.gradient_accumulation_steps * world
    summary = dict(
        train_mode=str(cfg.train_mode),
        video_initializer=str(cfg.model.dit_checkpoint_path),
        world_size=world,
        global_batch_size=global_batch,
        reference_global_batch_size=int(cfg.reference_global_batch_size),
        schedule_steps=int(cfg.max_steps),
        resume=cfg.resume,
    )
    summary.update(
        output_dir=str(cfg.output_dir),
        data=str(cfg.paths.data),
        media=str(cfg.paths.media),
        action_horizon=cfg.data.train.action_horizon,
        history_frames=cfg.data.train.condition_history_frames,
        history_stride=cfg.data.train.condition_history_stride,
        loss=dict(cfg.model.loss),
        action_initializer=(str(Path(cfg.init_bundle) / "action.pt") if cfg.init_bundle
                            else str(cfg.model.action_dit_pretrained_path)),
        training_video_shift=float(cfg.model.video_scheduler.train_shift),
        training_action_shift=float(cfg.model.action_scheduler.train_shift),
        validation_action_shift=float(cfg.model.action_scheduler.infer_shift),
        benchmark_action_shift=1,
        lr_tail=dict(cfg.lr_tail) if cfg.get("lr_tail") else None,
    )
    print(json.dumps(summary, indent=2), flush=True)
    if args.dry_run:
        return
    if global_batch != cfg.reference_global_batch_size and not args.allow_batch_change:
        raise ValueError(
            f"Global batch differs from {cfg.reference_global_batch_size}. "
            "Set accumulation or explicitly use --allow-batch-change for a diagnostic."
        )
    if cfg.get("lr_continuation"):
        state_dir = Path(str(cfg.resume))
        state = json.loads((state_dir / "trainer_state.json").read_text())
        if not int(cfg.lr_continuation.start_step) <= int(state["global_step"]) < int(cfg.max_steps):
            raise ValueError("Restored trainer step is outside the requested continuation")
    required_paths = [
        cfg.model.model_id,
        cfg.model.dit_checkpoint_path,
        cfg.data.train.metadata_path,
    ]
    required_paths.extend([
        summary["action_initializer"],
        cfg.data.train.pretrained_norm_stats,
    ])
    if cfg.data.train.get("critical_phase_index"):
        required_paths.append(Path(cfg.data.train.critical_phase_index) / "start_weights.npz")
    if cfg.get("evaluation"):
        required_paths.append(cfg.evaluation.metadata_path)
    if cfg.init_bundle:
        required_paths.extend(Path(cfg.init_bundle) / name for name in ("manifest.json", "dataset_stats.json"))
    if cfg.resume or cfg.resume_ckpt:
        required_paths.append(cfg.resume or cfg.resume_ckpt)
    for value in required_paths:
        if not Path(value).exists():
            raise FileNotFoundError(value)
    out = Path(cfg.output_dir)
    # Rank zero owns the shared run configuration. A late worker must not reject
    # the config that rank zero has just created for this same distributed launch.
    if int(os.environ.get("RANK", "0")) == 0 and (out / "config.yaml").exists() and not cfg.resume:
        raise FileExistsError(
            "Output already contains a run; choose a new output_dir or set resume=..."
        )
    from .runtime import run_training

    run_training(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--config", default=CONFIG / "train_100k.yaml")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-batch-change", action="store_true")
    p.add_argument("overrides", nargs="*", help="OmegaConf key=value overrides")
    p = sub.add_parser("prepare")
    for name in ("metadata", "media-root", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--stats", default=CONFIG / "normalization_ee16.json")
    p.add_argument("--holdout", default=CONFIG / "holdout.json")
    p = sub.add_parser("convert", help="Convert official EE16 LeRobot v3 data to VPP2 episodes")
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tasks", default=CONFIG / "source_tasks.csv")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="Convert only the first N episodes for a smoke test")
    p = sub.add_parser("text-cache")
    p.add_argument("--data", required=True)
    p.add_argument("--wan", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p = sub.add_parser("init-action")
    p.add_argument("--video", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default=CONFIG / "train_100k.yaml")
    p = sub.add_parser("export")
    for name in ("checkpoint", "config", "stats", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--step", type=int, default=100000)
    args = parser.parse_args()
    if args.command == "train":
        return train(args)
    if args.command == "convert":
        from .convert_robodojo import convert

        result = convert(args.source, args.output, args.tasks, args.workers, args.limit)
    elif args.command == "prepare":
        from .data import prepare

        result = prepare(args.metadata, args.media_root, args.stats, args.output, args.holdout)
    elif args.command == "text-cache":
        from .data import text_cache

        result = text_cache(args.data, args.wan, args.device, args.batch_size)
    elif args.command == "init-action":
        from .weights import initialize_action

        result = initialize_action(args.video, args.config, args.output)
    elif args.command == "export":
        from .weights import export

        result = export(args.checkpoint, args.config, args.stats, args.output, args.step)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
