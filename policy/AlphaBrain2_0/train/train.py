#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import pyarrow as pa
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from src.geometry import compute_norm_stats
from src.modeling import AlphaBrain2Model
from train.dataset import LeRobotV3Dataset, LeRobotVLMCollator
from train.ema import PowerEMA


def _worker_init_fn(_worker_id: int) -> None:
    torch.set_num_threads(1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(seconds=1800))
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def build_optimizer(
    model: AlphaBrain2Model,
    *,
    action_lr: float,
    vlm_lr: float,
    weight_decay: float,
    freeze_vlm: bool,
) -> torch.optim.Optimizer:
    groups: list[dict] = []
    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_vlm = name.startswith("qwen_vl_interface.")
        if freeze_vlm and is_vlm:
            continue
        no_decay = param.ndim <= 1 or name.endswith(".bias")
        group_name = "vlm" if is_vlm else "action"
        buckets.setdefault((group_name, no_decay), []).append(param)

    for (group_name, no_decay), params in sorted(buckets.items()):
        groups.append(
            {
                "name": f"{group_name}{'/no_decay' if no_decay else ''}",
                "params": params,
                "lr": vlm_lr if group_name == "vlm" else action_lr,
                "weight_decay": 0.0 if no_decay else weight_decay,
            }
        )

    fused = torch.cuda.is_available()
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=fused)


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step) / float(warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def ensure_no_existing_checkpoints(output_dir: Path) -> None:
    if not output_dir.is_dir():
        return
    existing = sorted(p.name for p in output_dir.iterdir() if p.name == "latest" or p.name.startswith("step_"))
    if existing:
        raise FileExistsError(
            f"Output directory {output_dir} already contains checkpoints ({', '.join(existing[:5])}). "
            "Use a new --output-dir or pass --resume <checkpoint_dir> explicitly."
        )


def save_checkpoint(
    ckpt_dir: Path,
    step: int,
    epoch: int,
    raw_model: AlphaBrain2Model,
    ema: PowerEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    norm_stats_path: Path,
    source_processor_dir: Path,
    frozen_vlm_weights_path: Path | None = None,
    save_trainer_state: bool = True,
) -> Path:
    tmp_dir = ckpt_dir.parent / f".{ckpt_dir.name}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    ema_sd = ema.full_state_dict() if ema.updates > 0 else raw_model.state_dict()
    raw_model.save_pretrained(
        tmp_dir,
        state_dict=ema_sd,
        norm_stats_path=norm_stats_path,
        source_processor_dir=source_processor_dir,
        frozen_vlm_weights_path=frozen_vlm_weights_path,
    )
    if save_trainer_state:
        live_trainable = {
            name: param.detach().cpu()
            for name, param in raw_model.named_parameters()
            if param.requires_grad
        }
        trainer_state = {
            "step": step,
            "epoch": epoch,
            "live_trainable": live_trainable,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "ema": ema.state_dict(),
        }
        torch.save(trainer_state, tmp_dir / "trainer_state.pt")
    if ckpt_dir.is_symlink():
        ckpt_dir.unlink()
    elif ckpt_dir.exists():
        old_dir = ckpt_dir.parent / f".{ckpt_dir.name}.old-{os.getpid()}"
        if old_dir.exists():
            shutil.rmtree(old_dir)
        ckpt_dir.rename(old_dir)
        tmp_dir.rename(ckpt_dir)
        shutil.rmtree(old_dir)
        return ckpt_dir
    tmp_dir.rename(ckpt_dir)
    return ckpt_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch DDP post-training script for AlphaBrain2_0.")
    parser.add_argument("--pretrained-ckpt", required=True, type=Path, help="Pretrained AlphaBrain2_0 checkpoint directory.")
    parser.add_argument("--data-root", required=True, type=Path, help="LeRobot v3.0 dataset directory.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory to save checkpoints and logs.")
    parser.add_argument("--norm-stats", type=Path, default=None, help="Optional override path for normalization.json.")
    parser.add_argument("--batch-size", type=int, default=26, help="Per-GPU batch size.")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50000, help="Total training steps.")
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--action-lr", type=float, default=1.0e-5, help="Learning rate for action expert & projector.")
    parser.add_argument("--vlm-lr", type=float, default=1.0e-6, help="Learning rate for VLM when unfrozen.")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine final LR ratio.")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient norm.")
    parser.add_argument("--state-dropout", type=float, default=0.15, help="State token dropout rate.")
    parser.add_argument("--history-state-dropout", type=float, default=0.15, help="Historical state frame dropout rate.")
    parser.add_argument("--freeze-vlm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True, help="Enable photometric RGB augmentation.")
    parser.add_argument("--attn-implementation", type=str, default="sdpa", help="VLM attention backend.")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers per GPU.")
    parser.add_argument("--video-backend", type=str, default="auto", choices=("auto", "torchcodec", "pyav"))
    parser.add_argument("--save-interval", type=int, default=5000, help="Save permanent step checkpoint every N steps.")
    parser.add_argument("--latest-interval", type=int, default=1000, help="Update rolling latest/ checkpoint every N steps (0 to disable).")
    parser.add_argument("--log-interval", type=int, default=20, help="Print metrics every N steps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Explicit checkpoint directory to resume from.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank, device = init_distributed()
    is_main = rank == 0
    set_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    resume_dir = args.resume
    if resume_dir is None:
        if is_main:
            ensure_no_existing_checkpoints(args.output_dir)
    elif not (resume_dir / "trainer_state.pt").is_file():
        raise FileNotFoundError(f"Missing trainer_state.pt in resume directory: {resume_dir}")

    load_from = resume_dir if resume_dir is not None else args.pretrained_ckpt
    source_proc_dir = load_from / "processor"
    if not source_proc_dir.is_dir():
        raise FileNotFoundError(f"Missing processor directory in checkpoint: {source_proc_dir}")
    frozen_vlm_weights_path = (load_from / "model.safetensors") if args.freeze_vlm else None

    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_cfg = {
            "pretrained_ckpt": str(args.pretrained_ckpt),
            "resume_from": str(resume_dir) if resume_dir is not None else None,
            "data_root": str(args.data_root),
            "world_size": world_size,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "global_batch_size": world_size * args.batch_size * args.grad_accum,
            "max_steps": args.max_steps,
            "action_lr": args.action_lr,
            "vlm_lr": args.vlm_lr,
            "warmup_steps": args.warmup_steps,
            "min_lr_ratio": args.min_lr_ratio,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "state_dropout": args.state_dropout,
            "history_state_dropout": args.history_state_dropout,
            "freeze_vlm": args.freeze_vlm,
            "augment": args.augment,
            "save_interval": args.save_interval,
            "latest_interval": args.latest_interval,
            "seed": args.seed,
        }
        (args.output_dir / "train_config.json").write_text(json.dumps(run_cfg, indent=2) + "\n", encoding="utf-8")
        print(
            f"[AlphaBrain2_0] world_size={world_size}, batch/gpu={args.batch_size}, grad_accum={args.grad_accum}, "
            f"global_bs={world_size * args.batch_size * args.grad_accum}, max_steps={args.max_steps}, "
            f"freeze_vlm={args.freeze_vlm}, action_lr={args.action_lr}, warmup={args.warmup_steps}, "
            f"state_dropout={args.state_dropout}, history_state_dropout={args.history_state_dropout}, "
            f"augment={args.augment}",
            flush=True,
        )
    if world_size > 1:
        dist.barrier()

    if args.norm_stats is not None:
        norm_stats_path = args.norm_stats
    elif resume_dir is not None and (resume_dir / "normalization.json").is_file():
        norm_stats_path = resume_dir / "normalization.json"
    else:
        norm_stats_path = args.output_dir / "normalization.json"
        if is_main and not norm_stats_path.is_file():
            print(f"[AlphaBrain2_0] Computing q01/q99 normalization.json from {args.data_root}...", flush=True)
            computed = compute_norm_stats(args.data_root)
            norm_stats_path.write_text(json.dumps(computed, indent=2) + "\n", encoding="utf-8")
        if world_size > 1:
            dist.barrier()

    model = AlphaBrain2Model.from_pretrained(
        load_from,
        device=device,
        attn_implementation=args.attn_implementation,
        state_dropout=args.state_dropout,
        for_training=True,
    )
    if args.freeze_vlm:
        model.freeze_vlm()
        if device.type == "cuda":
            for p in model.qwen_vl_interface.parameters():
                p.data = p.data.to(dtype=torch.bfloat16)

    raw_model = model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    optimizer = build_optimizer(
        raw_model,
        action_lr=args.action_lr,
        vlm_lr=args.vlm_lr,
        weight_decay=args.weight_decay,
        freeze_vlm=args.freeze_vlm,
    )
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        min_lr_ratio=args.min_lr_ratio,
    )
    ema = PowerEMA(raw_model, trainable_only=args.freeze_vlm)

    start_step = 0
    start_epoch = 0
    if resume_dir is not None:
        st = torch.load(resume_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        start_step = int(st["step"])
        start_epoch = int(st["epoch"])
        with torch.no_grad():
            param_map = dict(raw_model.named_parameters())
            for name, tensor in st["live_trainable"].items():
                param_map[name].copy_(tensor.to(device=param_map[name].device, dtype=param_map[name].dtype))
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        ema.load_state_dict(st["ema"])
        if is_main:
            print(f"[AlphaBrain2_0] Resumed trainer state from {resume_dir} (step={start_step}, epoch={start_epoch})", flush=True)

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    dataset = LeRobotV3Dataset(
        args.data_root,
        norm_stats_path,
        action_horizon=raw_model.action_horizon,
        augment=args.augment,
        history_state_dropout=args.history_state_dropout,
        seed=args.seed,
        video_backend=args.video_backend,
        max_episodes=args.max_episodes,
    )
    collator = LeRobotVLMCollator(
        source_proc_dir,
        prompt_template=raw_model.prompt_template,
        use_fast=bool(raw_model.cfg["vlm"].get("use_fast_image_processor", True)),
    )
    collator._get_processor()
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    loader_kwargs: dict = dict(
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collator,
        persistent_workers=args.num_workers > 0,
    )
    if args.num_workers > 0:
        loader_kwargs["worker_init_fn"] = _worker_init_fn
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_kwargs)

    if is_main:
        trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in raw_model.parameters())
        print(f"[AlphaBrain2_0] Dataset samples={len(dataset)}, params={trainable:,}/{total:,} trainable", flush=True)

    metrics_file = args.output_dir / "train_metrics.jsonl"
    raw_model.train()
    if args.freeze_vlm:
        raw_model.qwen_vl_interface.eval()

    step = start_step
    epoch = start_epoch
    t_last = time.monotonic()

    while step < args.max_steps:
        dataset.set_epoch(epoch)
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0

        for batch in loader:
            if step >= args.max_steps:
                break
            vlm_inputs = {k: v.to(device, non_blocking=True) for k, v in batch["vlm_inputs"].items()}
            state = batch["state"].to(device, non_blocking=True)
            state_rel = batch["state_relative_time"].to(device, non_blocking=True)
            state_valid = batch["state_valid"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            action_mask = batch["action_mask"].to(device, non_blocking=True)

            is_sync_step = (accum_count + 1) == args.grad_accum
            sync_ctx = model.no_sync() if (world_size > 1 and not is_sync_step) else torch.enable_grad()
            with sync_ctx:
                out = model(
                    vlm_inputs=vlm_inputs,
                    state=state,
                    state_relative_time=state_rel,
                    state_valid=state_valid,
                    actions=actions,
                    action_mask=action_mask,
                    vlm_no_grad=args.freeze_vlm,
                )
                loss = out["total_loss"] / float(args.grad_accum)
                loss.backward()

            accum_loss += float(out["total_loss"].detach().item())
            accum_count += 1

            if is_sync_step:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in raw_model.parameters() if p.requires_grad], args.grad_clip
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                ema.update(step)

                avg_loss = accum_loss / float(args.grad_accum)
                accum_loss = 0.0
                accum_count = 0

                if world_size > 1:
                    loss_t = torch.tensor([avg_loss], device=device)
                    dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                    avg_loss = float(loss_t.item())

                if not math.isfinite(avg_loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}: {avg_loss}")

                if is_main and (step % args.log_interval == 0 or step == start_step + 1 or step == args.max_steps):
                    dt = time.monotonic() - t_last
                    t_last = time.monotonic()
                    lr = optimizer.param_groups[0]["lr"]
                    rec = {
                        "step": step,
                        "loss": round(avg_loss, 6),
                        "grad_norm": round(float(grad_norm.item()), 4),
                        "lr": lr,
                        "elapsed_s": round(dt, 2),
                    }
                    print(
                        f"[step {step:>6d}/{args.max_steps}] loss={rec['loss']:.6f} "
                        f"grad_norm={rec['grad_norm']:.4f} lr={lr:.3e} dt={dt:.2f}s",
                        flush=True,
                    )
                    with metrics_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")

                save_perm = (args.save_interval > 0 and step % args.save_interval == 0) or (step == args.max_steps)
                save_latest = (args.latest_interval > 0 and step % args.latest_interval == 0) or (step == args.max_steps)
                if save_perm or save_latest:
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        if save_perm:
                            saved = save_checkpoint(
                                args.output_dir / f"step_{step:08d}",
                                step,
                                epoch,
                                raw_model,
                                ema,
                                optimizer,
                                scheduler,
                                norm_stats_path=norm_stats_path,
                                source_processor_dir=source_proc_dir,
                                frozen_vlm_weights_path=frozen_vlm_weights_path,
                            )
                            print(f"[AlphaBrain2_0] Saved permanent checkpoint -> {saved}", flush=True)
                        if save_latest:
                            saved_latest = save_checkpoint(
                                args.output_dir / "latest",
                                step,
                                epoch,
                                raw_model,
                                ema,
                                optimizer,
                                scheduler,
                                norm_stats_path=norm_stats_path,
                                source_processor_dir=source_proc_dir,
                                frozen_vlm_weights_path=frozen_vlm_weights_path,
                            )
                            print(f"[AlphaBrain2_0] Updated latest checkpoint (step={step}) -> {saved_latest}", flush=True)
                    if world_size > 1:
                        dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
