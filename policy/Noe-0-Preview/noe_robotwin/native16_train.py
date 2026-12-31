"""Train native NOE WAM from a full EEF16 checkpoint on RoboTwin.

Provenance:
    Internal source: archived NOE extraction (F010).
    Source SHA256: 2e44d5e6f3160a0a5dfd657ebd3b42c0c5d1ec29bceae1a3aa49c0241384b7ca.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F010 in docs/CODE_PROVENANCE.md.
    NOE adaptation: load parent architecture from the selected YAML and snapshot the resolved run configuration.
"""

import argparse
import math
from dataclasses import dataclass
import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import distributed as dist
from torch.utils.data import DataLoader


# DataLoader spawn workers import this module before deserializing the dataset.
from .native16_data import RobotwinEEF16 as RobotwinHybrid30
from noe_wam.dataloader.wam_datasets.wam_video_dataset import WAMVideoDataset

if (Path(__file__).resolve().parents[1] / "vendor/noe_wam").resolve() not in Path(
    __import__("inspect").getfile(WAMVideoDataset)
).resolve().parents:
    raise RuntimeError(
        "The PatchWAM RoboTwin dataset must be imported before the NOE WAM model modules"
    )


def datasets(config, output):
    # Use the frozen training dataset without replacing the model MoT.
    """Retain the source ``datasets`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::datasets; see module provenance (F010).
    """
    import noe_wam.dataloader
    import noe_wam.training

    vendor_package = Path(__file__).resolve().parents[1] / "vendor/noe_wam"
    noe_wam.dataloader.__path__.insert(0, str(vendor_package / "dataloader"))
    noe_wam.training.__path__.insert(0, str(vendor_package / "training"))
    from noe_wam.training.train_wam import (
        _load_fastwam_config,
        _build_train_val_wam_datasets,
    )
    from .config import load_config

    resolved_config = load_config(config)
    with tempfile.TemporaryDirectory(prefix="noe_robotwin_config_") as config_scratch:
        materialized = Path(config_scratch) / "reference.yaml"
        materialized.write_text(yaml.safe_dump(resolved_config, sort_keys=False))
        cfg = _load_fastwam_config(str(materialized))
    train, val = _build_train_val_wam_datasets(cfg, str(output))
    for dataset in (train, val):
        if dataset.visual_augmentation.enabled:
            raise RuntimeError("PatchWAM must be disabled for this comparison")
        if (
            not dataset.color_jitter.enabled
            or dataset.c2r_augmentation is None
            or not dataset.c2r_augmentation.enabled
        ):
            raise RuntimeError(
                "Expected the PPU A5 and native C2R augmentation configuration"
            )
        if not dataset.geometry.enabled or dataset.c2r_augmentation.geometry_enabled:
            raise RuntimeError(
                "Expected exactly one geometry pass at native camera resolution"
            )
    if os.environ.get("RANK") == "0":
        print(
            "HQ_AUGMENTATION_ACTIVE: PPU A5+C2R; native-resolution geometry; PatchWAM disabled",
            flush=True,
        )
    return train, val


def build_rank_datasets(config, output, rank):
    """Build and check this rank's dataset without competing for shared files.

    Provenance:
        Adapted from archived NOE source::build_rank_datasets; see module provenance
        (F010).
    """
    from .config import load_config, relocated_split_manifest

    resolved = load_config(config)
    expected_manifest = relocated_split_manifest(resolved)
    with tempfile.TemporaryDirectory(prefix="noe_robotwin_dataset_") as scratch:
        scratch = Path(scratch)
        try:
            train, heldout = datasets(config, scratch)
        finally:
            os.environ["WAM_WORK_DIR"] = str(output)
        if (len(train), len(heldout)) != (528998, 10753):
            raise ValueError(
                f"Unexpected RoboTwin window counts: {len(train)}, {len(heldout)}"
            )
        generated = (
            scratch / resolved["datasets"]["vla_data"]["validation"]["manifest_name"]
        )
        if expected_manifest != json.loads(generated.read_text()):
            raise ValueError("Validation split differs from the PPU 77.40% reference")
        expected = json.loads(Path(resolved["data"]["episode_ids"]).read_text())

        def physical_ids(dataset):
            """Retain the source ``build_rank_datasets.physical_ids`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::build_rank_datasets.physical_ids; see module
                provenance (F010).
            """
            result = {name: [] for name in expected}
            for store_idx, local_idx in zip(
                dataset.index._store_indices, dataset.index._local_episode_indices
            ):
                store = dataset.stores[int(store_idx)]
                result[store.root.name].append(
                    int(store.episodes[int(local_idx)]["episode_index"])
                )
            return {name: sorted(ids) for name, ids in result.items()}

        for dataset, key in (
            (train, "train_episode_ids"),
            (heldout, "val_episode_ids"),
        ):
            if physical_ids(dataset) != {
                name: rows[key] for name, rows in expected.items()
            }:
                raise ValueError(
                    f"Physical RoboTwin IDs differ from the PPU 77.40% reference: {key}"
                )
        if rank == 0:
            shutil.copyfile(generated, output / generated.name)
            stats = scratch / "dataset_stats.json"
            shutil.copyfile(stats, output / stats.name)
            (output / stats.name).chmod(stats.stat().st_mode & 0o777)
    return train, heldout


def sha(path):
    """Retain the source ``sha`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::sha; see module provenance (F010).
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Retain the source ``main`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::main; see module provenance (F010).
    """
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=5290)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--probe-updates", type=int, default=0)
    p.add_argument("--microbatch", type=int, required=True)
    p.add_argument("--global-batch", type=int, default=1024)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-workers", type=int, required=True)
    p.add_argument("--prefetch-factor", type=int, required=True)
    p.add_argument("--learning-rate", type=float, required=True)
    p.add_argument("--min-learning-rate", type=float, required=True)
    p.add_argument("--beta1", type=float, required=True)
    p.add_argument("--beta2", type=float, required=True)
    p.add_argument("--weight-decay", type=float, required=True)
    p.add_argument("--warmup-fraction", type=float, required=True)
    p.add_argument("--max-grad-norm", type=float, required=True)
    p.add_argument(
        "--compile-blocks", action=argparse.BooleanOptionalAction, default=True
    )
    args = p.parse_args()

    from datetime import timedelta
    from noe_wam.noe.checkpoint import Checkpoints
    from noe_wam.noe.identity import source_identity, runtime_identity
    from noe_wam.noe.optimization import OptimizerRecipe
    from noe_wam.noe.compile import configure_compiler
    from noe_wam.noe.sampling import GlobalBatchPlan
    from noe_wam.noe.training import Zero2Engine, _assert_finite_on_all_ranks
    from .native16_engine import encode_batch, load_model
    from .config import load_config

    resolved_config = load_config(args.config)

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    if (
        args.microbatch < 1
        or args.global_batch < 1
        or args.global_batch % (world * args.microbatch)
    ):
        raise ValueError("World size times microbatch must divide the global batch")
    configure_compiler(rank)
    microbatch = args.microbatch
    accumulation = args.global_batch // (world * microbatch)
    if args.epochs < 1:
        raise ValueError("Epoch count must be positive")
    if not 0 <= args.probe_updates <= args.updates:
        raise ValueError("Invalid probe length")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "checkpoints").mkdir()
        (args.output / "config.resolved.yaml").write_text(
            yaml.safe_dump(resolved_config, sort_keys=False)
        )
        (args.output / "intent.json").write_text(
            json.dumps(
                dict(
                    upstream_checkpoint=str(args.checkpoint),
                    config=str(args.config),
                    action_layout="eef16",
                    global_batch=world * microbatch * accumulation,
                    microbatch=microbatch,
                    accumulation=accumulation,
                    epochs=args.epochs,
                    seed=args.seed,
                    num_workers=args.num_workers,
                    prefetch_factor=args.prefetch_factor,
                    compile_blocks=args.compile_blocks,
                    learning_rate=args.learning_rate,
                    min_learning_rate=args.min_learning_rate,
                    betas=[args.beta1, args.beta2],
                    weight_decay=args.weight_decay,
                    warmup_fraction=args.warmup_fraction,
                    max_grad_norm=args.max_grad_norm,
                    prediction_views="head_wrist_triplet",
                    view_fusion="pixel_triplet",
                    prediction_size=[384, 320],
                    optimizer="ZeRO-2",
                    updates=args.updates,
                    augmentation="PPU 77.40% A5, color jitter and native three-view crop/rotation",
                    probe_updates=args.probe_updates,
                )
            )
        )
    dist.barrier()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    train, heldout = build_rank_datasets(args.config, args.output, rank)
    dist.barrier()
    data = RobotwinHybrid30(train)
    validation = RobotwinHybrid30(heldout)
    plan = GlobalBatchPlan(len(data), args.seed, world, microbatch, accumulation)
    updates_per_epoch = math.ceil(len(data) / args.global_batch)
    epoch_passes = math.ceil(args.updates / updates_per_epoch)
    if not (args.epochs <= epoch_passes <= args.epochs + 1):
        raise ValueError(f"Unexpected matched-budget epoch count: {epoch_passes}")
    from accelerate.data_loader import BatchSamplerShard
    from noe_wam.training.train_wam import DeterministicEpochSampler
    from torch.utils.data import BatchSampler

    sampler = DeterministicEpochSampler(data, seed=args.seed)
    batches = BatchSamplerShard(
        BatchSampler(sampler, batch_size=microbatch, drop_last=False),
        num_processes=world,
        process_index=rank,
        even_batches=True,
    )
    assert len(batches) == updates_per_epoch * accumulation
    loader_kwargs = dict(
        batch_sampler=batches,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed + rank),
    )
    if args.num_workers > 0:
        loader_kwargs.update(
            prefetch_factor=args.prefetch_factor, multiprocessing_context="spawn"
        )
    loader = DataLoader(data, **loader_kwargs)
    model, encoders, profile = load_model(
        args.checkpoint,
        device,
        config=resolved_config,
        compile_blocks=args.compile_blocks,
        vae_microbatch=microbatch,
    )

    @dataclass(frozen=True)
    class PosttrainOptimizerRecipe(OptimizerRecipe):
        """Preserve the extracted post-training learning-rate schedule.

        Provenance:
            Adapted from archived NOE training source; see module provenance (F010).
        """

        @property
        def warmup_updates(self):
            """Return the training recipe warmup duration in optimizer updates.

            Provenance:
                Adapted from archived NOE training source; see module provenance (F010).
            """
            return int(self.total_updates * self.warmup_fraction)

        def lr_for_update(self, update):
            """Return the original warmup and cosine learning rate.

            Provenance:
                Adapted from archived NOE training source; see module provenance (F010).
            """
            tick = update - 1
            warmup = self.warmup_updates
            if tick <= warmup:
                return self.lr * (1 / warmup + (1 - 1 / warmup) * tick / warmup)
            progress = (tick - warmup) / (self.total_updates - warmup)
            return (
                self.min_lr
                + (self.lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
            )

    recipe = PosttrainOptimizerRecipe(
        args.updates,
        lr=args.learning_rate,
        min_lr=args.min_learning_rate,
        warmup_fraction=args.warmup_fraction,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
        clip_grad=args.max_grad_norm,
    )
    engine = Zero2Engine.create(model, plan, recipe, device=device, overlap_comm=True)
    checkpoints = Checkpoints(
        plan,
        recipe,
        dict(
            config=sha(args.config),
            code=source_identity(),
            runtime=runtime_identity(),
            population=sha(args.config),
            normalizer=sha(
                Path(
                    load_config(args.config)["datasets"]["vla_data"][
                        "pretrained_norm_stats"
                    ]
                )
            ),
            assets=sha(args.checkpoint / "READY"),
        ),
    )

    def validation_loss(update):
        """Retain the source ``main.validation_loss`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::main.validation_loss; see module provenance
            (F010).
        """
        model.eval()
        indices = [
            ((rank + index * world) * 7919 + args.seed) % len(validation)
            for index in range(2)
        ]
        from torch.utils.data import default_collate

        with torch.no_grad():
            row = default_collate([validation[index] for index in indices])
            with torch.random.fork_rng(devices=[local]):
                torch.manual_seed(args.seed + rank)
                loss, _ = engine.model(encode_batch(encoders, row, profile))
        total = loss.detach().float()
        dist.all_reduce(total)
        if rank == 0:
            with (args.output / "validation.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(dict(update=update, loss=float(total / world))) + "\n"
                )
        model.train()

    weight_checkpoint_steps = {
        epoch * updates_per_epoch
        for epoch in (10, 12, 14, 16, 18)
        if epoch < args.epochs
    }
    step = 0
    log = (args.output / f"metrics_rank_{rank:05d}.jsonl").open("x")
    from time import perf_counter

    started = perf_counter()
    peak_steps = args.probe_updates or args.updates
    for epoch in range(epoch_passes):
        sampler.set_epoch(epoch)
        rows = iter(loader)
        for _ in range(updates_per_epoch):
            lr = recipe.lr_for_update(step + 1)
            engine.begin(lr)
            mean_loss = torch.zeros((), device=device)
            for micro in range(accumulation):
                boundary = micro + 1 == accumulation
                batch = encode_batch(encoders, next(rows), profile)
                if step == 0 and micro == 0 and rank == 0:
                    print(
                        "three-view batch",
                        tuple(batch.video.shape),
                        "spatial mask",
                        None
                        if batch.observation.video_spatial_valid is None
                        else tuple(batch.observation.video_spatial_valid.shape),
                        flush=True,
                    )
                with engine.scope(boundary):
                    loss, _ = engine.model(batch)
                    _assert_finite_on_all_ranks(
                        loss.detach(), "Nonfinite RoboTwin loss"
                    )
                    engine.backward(loss, accumulation)
                norm = engine.step(boundary, recipe)
                mean_loss += loss.detach().float() / accumulation
            step += 1
            log.write(
                json.dumps(
                    dict(
                        update=step,
                        epoch=epoch + 1,
                        lr=lr,
                        loss=float(mean_loss),
                        grad_norm=float(norm),
                        elapsed_training_seconds=perf_counter() - started,
                        peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()
                        / 1024**3,
                    )
                )
                + "\n"
            )
            log.flush()
            if not args.probe_updates and (step in (500, 1000, 5000, args.updates)):
                checkpoints.save(
                    args.output / "checkpoints" / f"step_{step:08d}",
                    engine,
                    update=step,
                )
                validation_loss(step)
            elif not args.probe_updates and step in weight_checkpoint_steps:
                checkpoints.save_weights(
                    args.output / "checkpoints" / f"step_{step:08d}",
                    engine,
                    update=step,
                )
            if step == peak_steps:
                dist.destroy_process_group()
                return
    raise RuntimeError("Insufficient RoboTwin epochs")


if __name__ == "__main__":
    main()
