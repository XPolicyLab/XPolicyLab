"""Small command surface for the released RoboDojo training/evaluation stage."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def load_config(path, overrides=()):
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

    cfg = OmegaConf.merge(read(path), OmegaConf.from_dotlist(list(overrides)))
    if cfg.train_mode == "action_grounding_only":
        from .action_grounding_training import validate_config

        validate_config(cfg)
        return cfg
    if cfg.train_mode != "joint" or cfg.checkpoint_mode != "full":
        raise ValueError("Only full joint training is supported")
    m, d = cfg.model, cfg.data.train
    if m.get('future_state_head') is not None:
        from .models.wan21_14b.future_state import head_config, head_enabled

        head = head_config(m.future_state_head)
        if head_enabled(head):
            if head['stats_path'] is None:
                head['stats_path'] = str(Path(cfg.paths.data) / 'future_state_stats.json')
            d.future_state_supervision = True
            if (d.num_frames, d.action_video_freq_ratio, d.global_sample_stride) != (65, 4, 1) or (
                not d.condition_history_target_prefix or not d.condition_include_episode_first
                or d.get('condition_observation_separate', False) or d.use_relative_action
                or d.processor.action_state_transforms is not None
            ):
                raise ValueError('Future state head requires the unmodified EE16 history9 + future8 recipe')
        else:
            # Preserve the ordinary sample contract in the zero-weight control.
            d.pop('future_state_supervision', None)
        m.future_state_head = head
    stop = cfg.get('stop_after_steps')
    if stop is not None and (int(stop) != stop or not 0 < int(stop) <= int(cfg.max_steps)):
        raise ValueError('stop_after_steps must be an integer in [1, max_steps]')
    if (
        m.action_expert_dit_config.hidden_dim,
        m.action_expert_dit_config.ffn_dim,
        m.action_expert_dit_config.num_layers,
    ) != (1024, 4096, 40):
        raise ValueError("Expected the reference Action2B architecture")
    if m.get("joint_denoising", False) or m.action_grounding_lora.enabled:
        raise ValueError("Joint denoising and LoRA are not part of this release")
    if (d.action_horizon, d.condition_history_frames, d.condition_history_stride) != (32, 8, 25):
        raise ValueError("Reference contract is horizon32/history8/stride25")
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
    action_grounding_only = cfg.train_mode == "action_grounding_only"
    summary = dict(
        train_mode=str(cfg.train_mode),
        output_dir=str(cfg.output_dir),
        action_grounding_initializer=str(cfg.model.action_grounding_checkpoint_path),
        world_size=world,
        global_batch_size=global_batch,
        reference_global_batch_size=int(cfg.reference_global_batch_size),
        schedule_steps=int(cfg.max_steps),
        warmup_steps=int(cfg.warmup_steps),
        lr_scheduler_type=str(cfg.lr_scheduler_type),
        lr_min_ratio=float(cfg.lr_min_ratio),
        learning_rate=float(cfg.learning_rate),
        save_every=int(cfg.save_every),
        save_final_checkpoint=bool(cfg.get("save_final_checkpoint", True)),
        resume=cfg.resume,
        resume_ckpt=cfg.get("resume_ckpt"),
        micro_batch_size=int(cfg.batch_size),
        gradient_accumulation_steps=int(cfg.gradient_accumulation_steps),
        mot_checkpoint_whole_layer=bool(cfg.model.get("mot_checkpoint_whole_layer", False)),
    )
    accelerate_config = os.environ.get("XX_WAM_MEM_ACCELERATE_CONFIG")
    if accelerate_config:
        from omegaconf import OmegaConf

        launcher = OmegaConf.load(accelerate_config)
        ds_path = launcher.deepspeed_config.deepspeed_config_file
        ds_config = json.loads(Path(ds_path).read_text())
        summary.update(
            accelerate_config=accelerate_config,
            deepspeed_config=str(ds_path),
            zero_stage=int(ds_config["zero_optimization"]["stage"]),
            optimizer_offload=ds_config["zero_optimization"].get("offload_optimizer", {}).get("device", "none"),
        )
    if action_grounding_only:
        summary.update(
            training_video_shift=float(cfg.model.action_grounding_scheduler.train_shift),
            video_frames=25,
            condition_rgb_frames=9,
            future_rgb_frames=16,
        )
    else:
        from .release_checkpoint import validate_parameter_initialization

        initialization = validate_parameter_initialization(cfg)
        summary.update(
            action_expert_initializer=str(cfg.model.action_expert_pretrained_path),
            action_hidden=1024,
            action_ffn=4096,
            layers=40,
            joint_learning_rates=dict(cfg.joint_learning_rates) if cfg.get("joint_learning_rates") else None,
            parameter_initialization=initialization,
            training_action_shift=float(cfg.model.action_expert_scheduler.train_shift),
            validation_action_shift=float(cfg.model.action_expert_scheduler.infer_shift),
            benchmark_action_shift=1,
            lr_tail=dict(cfg.lr_tail) if cfg.get("lr_tail") else None,
            lr_continuation=(
                dict(cfg.lr_continuation) if cfg.get("lr_continuation") else None
            ),
        )
    if cfg.get("joint_data", False):
        from .joint_data import validate_joint_training_config

        summary["training_data"] = validate_joint_training_config(cfg)
    if cfg.model.get('future_state_head') is not None:
        from .models.wan21_14b.future_state import head_config, training_signature, load_statistics

        head = head_config(cfg.model.future_state_head)
        signature = training_signature(head)
        if signature is not None:
            from .joint_data import sha256

            if load_statistics(head['stats_path']).get('train_sha256') != sha256(cfg.data.train.metadata_path):
                raise ValueError('Future state scales were not computed from this training split')
        summary['future_state_head'] = head
        summary['future_state_signature'] = signature
    summary['stop_after_steps'] = cfg.get('stop_after_steps')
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
        cfg.model.action_grounding_checkpoint_path,
        cfg.data.train.metadata_path,
    ]
    if not action_grounding_only:
        required_paths.extend(
            [
                cfg.model.action_expert_pretrained_path,
                cfg.data.train.pretrained_norm_stats,
            ]
        )
        if cfg.get("evaluation") is not None:
            required_paths.append(cfg.evaluation.metadata_path)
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


def server(args):
    from .robodojo import server_settings, validate_bundle

    settings = server_settings(args)
    root = Path(args.robodojo_root).resolve()
    bundle = Path(args.bundle).resolve()
    validate_bundle(bundle, settings["checkpoint_step"])
    config = root / "XPolicyLab/policy/XX_WAM_MEM/deploy.yml"
    if not config.is_file():
        raise FileNotFoundError(
            "Install the adapter first: bash scripts/robodojo/install_adapter.sh --robodojo-root ..."
        )
    cmd = [
        sys.executable,
        "-u",
        str(root / "XPolicyLab/setup_policy_server.py"),
        "--config_path",
        str(config),
        "--overrides",
        f"port={args.port}",
        f"host={args.host}",
        f"checkpoint_path={bundle / 'action_expert.pt'}",
        f"dataset_stats_path={bundle / 'dataset_stats.json'}",
        f"wan_model_dir={Path(args.wan).resolve()}",
        f"sigma_shift={settings['shift']}",
        f"num_inference_steps={settings['steps']}",
        f"seed={settings['seed']}",
        f"ckpt_name={settings['checkpoint_label']}",
        "action_horizon=32",
        "replan_steps=16",
    ]
    if getattr(args, "text_cache", None):
        cmd.append(f"inference_text_cache_path={Path(args.text_cache).resolve()}")
    if getattr(args, "rynnbrain_vl_cache", None):
        cmd.append(f"rynnbrain_vl_cache={Path(args.rynnbrain_vl_cache).resolve()}")
    online_vl_dir = getattr(args, "rynnbrain_vl_model_dir", None)
    if online_vl_dir:
        cmd.append(f"rynnbrain_vl_model_dir={Path(online_vl_dir).resolve()}")
    print(json.dumps(dict(settings=settings, command=cmd), indent=2), flush=True)
    if args.dry_run:
        return
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        PYTHONPATH=str(root)
        + os.pathsep
        + str(root / "XPolicyLab")
        + os.pathsep
        + os.environ.get("PYTHONPATH", ""),
        XX_WAM_MEM_TORCH_LOAD_MMAP="1",
    )
    if online_vl_dir and env.get("XX_WAM_MEM_RYNNBRAIN_DEPS"):
        env["PYTHONPATH"] = str(Path(env["XX_WAM_MEM_RYNNBRAIN_DEPS"]).resolve()) + os.pathsep + env["PYTHONPATH"]
    subprocess.run(cmd, cwd=root, env=env, check=True)


def evaluate(args):
    config = json.loads(Path(args.config).read_text())
    from .robodojo import evaluation_settings

    settings = evaluation_settings(config)
    from .benchmark import scheduler_io as io

    tasks = io.load_tasks(Path(config["tasks_file"]))
    if (
        len(tasks) != 54
        or len(set(tasks)) != 54
        or sum(io.native_target(t, set(tasks)) for t in tasks) != 2100
    ):
        raise ValueError("Expected the complete native 54-entry/2100-episode inventory")
    if config.get("action_type") != "ee":
        raise ValueError("Reference evaluation requires EE16")
    if not config.get("slots"):
        raise ValueError("Configure simulator GPU/policy-port slots")
    print(
        json.dumps(
            dict(
                tasks=54,
                official_cells=42,
                episodes=2100,
                slots=len(config["slots"]),
                run_id=config["run_id"],
                inference=settings,
                eval_seed=config["seed"],
                checkpoint_step=config.get("checkpoint_step"),
            ),
            indent=2,
        )
    )
    if args.dry_run:
        return
    for key in ("robodojo_root", "output_root", "tasks_file", "official_tasks_file", "sim_python"):
        config[key] = str(Path(config[key]).resolve())
    for task in tasks:
        if io.layout_count(config, task) < io.native_target(task, set(tasks)):
            raise ValueError(f"Missing seed {config['seed']} layouts for {task}")
    output = Path(config["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "eval.lock").open("a") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = output / "eval_config.json"
        if previous.exists() and io.read_json(previous) != config:
            raise ValueError(
                "Existing run has a different configuration; use a new run ID and output directory"
            )
        io.atomic_json(output / "eval_config.json", config)
        from .benchmark.packed import run

        if run(config, 15):
            raise RuntimeError("Evaluation has failed tasks; see summary.json")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "xx_wam_mem.benchmark.audit",
                "--robodojo-root",
                config["robodojo_root"],
                "--tasks-file",
                config["tasks_file"],
                "--run-id",
                config["run_id"],
                "--ckpt-name",
                config["ckpt_name"],
                "--policy",
                "XX_WAM_MEM",
                "--seed",
                str(config["seed"]),
                "--runner-summary",
                str(output / "summary.json"),
                "--output-json",
                str(output / "audit.json"),
                "--output-markdown",
                str(output / "audit.md"),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--config", default="configs/robodojo/train_action_expert.yaml")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-batch-change", action="store_true")
    p.add_argument("overrides", nargs="*", help="OmegaConf key=value overrides")
    p = sub.add_parser("prepare")
    for name in ("metadata", "media-root", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--stats", default="configs/robodojo/normalization_ee16.json")
    p.add_argument("--holdout", default="configs/robodojo/holdout.json")
    p = sub.add_parser("prepare-joint", help="Prepare RoboDojo + xx inventories (default: open/random subset) and offline text caches")
    p.add_argument("--reference-media", default="data/robodojo_media")
    p.add_argument("--xx-media", default="data/robodojo_media_xx_open")
    p.add_argument("--output", default="data/robodojo_joint_xx_open")
    p.add_argument("--wan", default="weights/checkpoints/Wan2.1-I2V-14B-480P")
    p.add_argument("--stats", default="configs/robodojo/normalization_ee16.json")
    p.add_argument("--holdout", default="configs/robodojo/holdout.json")
    p.add_argument("--reuse-cache", default="data/robodojo_joint_xx")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser('prepare-future-state', help='Preserve the reference split and prepare training-only position scales')
    p.add_argument('--source', default='data/robodojo_joint_add10task_261113')
    p.add_argument('--provenance', default='data/robodojo_media_open_add10task_261113/episode_sources.jsonl')
    p.add_argument('--output', default='data/robodojo_future_state')
    p.add_argument('--fraction', type=float, default=0.0,
                   help='Additional-source holdout fraction in [0, 1); default 0 preserves the reference split')
    p.add_argument('--seed', type=int, default=42)
    p = sub.add_parser("convert", help="Convert official EE16 LeRobot v3 data to XXWAMMem episodes")
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tasks", default="configs/robodojo/source_tasks.csv")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="Convert only the first N episodes for a smoke test")
    p = sub.add_parser("text-cache")
    p.add_argument("--data", required=True)
    p.add_argument("--wan", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p = sub.add_parser("init-action-expert")
    p.add_argument("--action-grounding", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default="configs/robodojo/train_action_expert.yaml")
    p = sub.add_parser("export")
    for name in ("checkpoint", "config", "stats", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--step", type=int, default=100000)
    p = sub.add_parser("install-adapter")
    p.add_argument("--robodojo-root", required=True)
    p.add_argument("--source", default="policy/XX_WAM_MEM")
    p = sub.add_parser("server")
    for name in ("robodojo-root", "bundle", "wan"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--port", type=int, default=19960)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--shift", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument("--expected-step", type=int, default=100000)
    p.add_argument("--eval-config", help="Use the exact inference settings and label of this evaluation")
    conditioning = p.add_mutually_exclusive_group()
    conditioning.add_argument("--text-cache", help="Offline inference text cache; disable online UMT5 loading")
    conditioning.add_argument("--rynnbrain-vl-cache", help="Directory of RynnBrain VL contexts indexed by seed/task/layout")
    conditioning.add_argument("--rynnbrain-vl-model-dir", help="Encode the episode's first head RGB and instruction on CPU with local RynnBrain-8B weights")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("eval-config", help="Write a portable local 54-task/2100-episode config")
    for name in ("robodojo-root", "sim-python", "run-id", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--output-root")
    p.add_argument("--template", default="configs/robodojo/eval_reference54.json")
    p.add_argument("--sim-gpu", type=int, default=1)
    p.add_argument("--sim-ssh-host", default="local", help="SSH alias of the RTX simulator host; shared paths required")
    p.add_argument("--sim-ssh-port", type=int, default=22)
    p.add_argument("--eval-seed", type=int, choices=(0, 1, 2), default=1,
                   help="Simulator/layout seed; policy inference seed remains 1")
    p.add_argument("--policy-port", type=int, default=19960)
    p.add_argument("--step", type=int, default=100000)
    p.add_argument("--shift", type=float, default=1)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--sim-bin-dir", action="append", default=[])
    p = sub.add_parser("eval")
    p.add_argument("--config", default="configs/robodojo/eval_reference54.json")
    p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        return train(args)
    if args.command == "server":
        return server(args)
    if args.command == "eval":
        return evaluate(args)
    if args.command == "eval-config":
        from .robodojo import write_eval_config

        return write_eval_config(args)
    if args.command == "install-adapter":
        destination = Path(args.robodojo_root) / "XPolicyLab/policy/XX_WAM_MEM"
        shutil.copytree(args.source, destination)  # refuse to overwrite another adapter
        print(destination.resolve())
        return
    if args.command == "convert":
        from .convert_robodojo import convert

        result = convert(args.source, args.output, args.tasks, args.workers, args.limit)
    elif args.command == "prepare":
        from .data import prepare

        result = prepare(args.metadata, args.media_root, args.stats, args.output, args.holdout)
    elif args.command == 'prepare-future-state':
        from .future_state_data import prepare_future_state

        result = prepare_future_state(args.source, args.provenance, args.output,
                                      fraction=args.fraction, seed=args.seed)
    elif args.command == "prepare-joint":
        from .joint_data import prepare_joint

        result = prepare_joint(args.reference_media, args.xx_media, args.output, args.wan,
                               stats=args.stats, holdout=args.holdout, reuse_cache=args.reuse_cache,
                               device=args.device, batch_size=args.batch_size, resume=args.resume)
        result = {key: value for key, value in result.items() if key not in ("artifacts", "text_cache_sha256", "identity")}
    elif args.command == "text-cache":
        from .data import text_cache

        result = text_cache(args.data, args.wan, args.device, args.batch_size)
    elif args.command == "init-action-expert":
        from .weights import initialize_action_expert

        result = initialize_action_expert(args.action_grounding, args.config, args.output)
    elif args.command == "export":
        from .weights import export

        result = export(args.checkpoint, args.config, args.stats, args.output, args.step)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
