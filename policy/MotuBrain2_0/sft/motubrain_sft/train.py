"""Train rectified flow, with deterministic sampler positions across DCP restarts."""

from dataclasses import asdict
from contextlib import nullcontext
from itertools import cycle, islice
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from .distributed import (
    clip_gradients, ema_weights, load_checkpoint, make_adamw, save_checkpoint,
    setup, sync_context, update_ema, wrap_model,
)
from .encoders import FeatureCache, FrozenEncoders, collate
from .export import export_bundle
from .files import digest
from .flow import loss_terms, make_flow
from .model_wrapper import bundle_path, checkpoint_blocks, enable_lora, initialize, put_null_text
from .normalization import stats_arrays
from .readers.common import read_json


def _keep_batch(items):
    return items


class TrainingData:
    def __init__(self, windows, stats, *, pixels):
        self.windows = windows
        self.center, self.scale, self.use = stats_arrays(stats)
        self.clip = stats.get("clip")
        self.pixels = pixels

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        number, anchor = self.windows.locate(index)
        values, valid = self.windows.labels(number, anchor)
        values = (values - self.center) / self.scale
        if self.clip is not None:
            values = np.where(self.use, np.clip(values, *self.clip), values)
        return (number, anchor, np.where(valid, values, 0), valid,
                self.windows.pixels(number, anchor) if self.pixels else None)


def make_scheduler(optimizer, *, steps, warmup, minimum, schedule="cosine"):
    if schedule not in ("cosine", "constant"):
        raise ValueError(f"Unknown LR schedule: {schedule}")
    warmup = min(steps, warmup)

    def scale(step):
        if step < warmup:
            return (step + 1) / warmup
        if schedule == "constant" or step == warmup or warmup == steps:
            return 1.0
        progress = (step - warmup) / (steps - warmup)
        return minimum + (1 - minimum) * (1 + math.cos(math.pi * min(1, progress))) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _flows(items, encoders, cache, text_cache, variants, device, architecture, settings):
    features = []
    for number, anchor, action, valid, pixels in items:
        if cache:
            variant = int(torch.randint(variants, ()))
            sample = cache.load(cache.key(number, anchor, variant))
        else:
            text = text_cache.load(text_cache.text_key(pixels[2])) if text_cache else None
            sample = encoders.encode(*pixels, settings, text=text)
        features.append({**sample, "action": torch.from_numpy(action), "action_valid": torch.from_numpy(valid)})
    return make_flow(collate(features, device), architecture, settings)


def _batches(data, run, args, progress):
    sampler = DistributedSampler(data, num_replicas=run.size, rank=run.rank, seed=args.seed)
    epoch, consumed = divmod(progress["batches"], len(BatchSampler(sampler, args.batch_size, False)))
    while True:
        sampler.set_epoch(epoch)
        order = list(sampler)
        remainder = -len(order) % args.batch_size
        order += list(islice(cycle(order), remainder))
        batch_sampler = BatchSampler(order, args.batch_size, False)
        # Skip sampler rows, not data I/O. Keep loader housekeeping off the flow RNG.
        indices = list(islice(batch_sampler, consumed, None))
        if data.windows.reweighted:
            for offset, batch in enumerate(indices, start=consumed):
                rng = np.random.default_rng([args.seed, epoch, run.rank, offset])
                indices[offset - consumed] = [data.windows.resample(index, rng) for index in batch]
        loader = DataLoader(data, batch_sampler=indices, collate_fn=_keep_batch,
                            num_workers=args.workers, generator=torch.Generator().manual_seed(args.seed + epoch))
        yield from loader
        epoch, consumed = epoch + 1, 0


def _step(batches, model, raw, optimizer, scheduler, parameters, train_settings, flow_settings, run, progress,
          ema=None):
    count = run.sum(torch.tensor(sum(batch.video.shape[0] for batch in batches),
                                 device=run.device, dtype=torch.float32))
    weights = count.new_tensor([flow_settings.get("video_loss_weight", 2.0),
                                flow_settings.get("action_loss_weight", 1.0)])
    total = count.new_zeros(())
    for index, batch in enumerate(batches):
        last = index == len(batches) - 1
        with sync_context(model, run, last):
            condition = put_null_text(batch.condition, raw, flow_settings.get("p_uncond", 0))
            with torch.autocast(run.device.type, dtype=torch.bfloat16, enabled=run.device.type == "cuda"):
                output = model(batch.video, batch.action, batch.video_time, batch.action_time, condition)
            sample_sum = (loss_terms(output, batch, flow_settings) @ weights).sum()
            # DDP/FSDP2 average over ranks; our denominator is the global sample count.
            (sample_sum * (run.size / count)).backward()
        total += sample_sum.detach()
    loss = run.sum(total) / count
    limit = train_settings.get("grad_clip", 1.0)
    norm = clip_gradients(parameters, run, limit)
    factor = train_settings.get("grad_spike_factor", 20.0)
    if not torch.isfinite(loss) or not torch.isfinite(norm):
        status = "nonfinite"
    elif factor > 0 and norm > factor * limit:
        status = "grad norm spike"
    else:
        optimizer.step()
        progress["updates"] += 1
        if ema is not None:
            update_ema(optimizer, progress["updates"], ema)
        status = "updated"
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item(), norm.item(), status


def train(args, windows, profile, encoders_settings):
    run = setup(args.distributed, args.device)
    try:
        _train(args, windows, profile, encoders_settings, run)
    finally:
        run.close()


def _train(args, windows, profile, encoder_settings, run):
    recipe, flow = windows.recipe, windows.recipe["flow"]
    settings = recipe["optimizer"]
    ema = recipe.get("ema", {})
    weights_source = args.export_weights or ("ema" if ema.get("enabled") else "live")
    if weights_source == "ema" and not ema.get("enabled"):
        raise ValueError("EMA export requires an EMA-enabled recipe")
    args.batch_size = args.batch_size or recipe.get("micro_batch_size", 1)
    if args.grad_accum is None:
        micro_global = args.batch_size * run.size
        args.grad_accum, remainder = divmod(recipe.get("global_batch_size", micro_global), micro_global)
        if remainder or not args.grad_accum:
            raise ValueError("Global batch must be divisible by microbatch × world size; set --batch-size or --grad-accum")
    save_every = recipe.get("save_every", 1000) if args.save_every is None else args.save_every
    steps = args.steps or settings["steps"]
    stop = args.export_step or steps
    if stop > steps:
        raise ValueError("--export-step cannot exceed the LR schedule budget")
    output = Path(args.output).resolve()
    work = output.with_name(output.name + ".train")
    if output.exists():
        raise FileExistsError(output)
    if run.rank == 0:
        work.mkdir(parents=True, exist_ok=True)
    run.barrier()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    source = bundle_path(args.init, args.revision)
    raw = initialize(source, recipe)
    architecture = raw.config
    lora_scales = enable_lora(raw, args.lora_rank, args.lora_alpha, args.lora_targets) if args.lora_rank else {}
    checkpoint_blocks(raw)
    model = wrap_model(raw, run)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_adamw(parameters, ema=ema.get("enabled", False), lr=settings.get("lr", 2e-5),
                           betas=tuple(settings.get("betas", [0.9, 0.95])),
                           weight_decay=settings.get("weight_decay", 0.01), eps=settings.get("eps", 1e-8),
                           foreach=False)
    scheduler = make_scheduler(optimizer, steps=steps, warmup=settings.get("warmup_steps", 0),
                               minimum=settings.get("final_lr_ratio", 1/6),
                               schedule=settings.get("lr_schedule", "cosine"))
    stats = read_json(args.stats)
    cache = (FeatureCache(args.cache, windows, profile, encoder_settings, architecture)
             if args.cache else None)
    text_cache = (FeatureCache(args.text_cache, windows, profile, encoder_settings, architecture, text_only=True)
                  if args.text_cache else None)
    data = TrainingData(windows, stats, pixels=cache is None)
    encoders = (FrozenEncoders(architecture, profile, encoder_settings, run.device, cached_text=bool(text_cache))
                if cache is None else None)
    signature = digest(dict(
        recipe=recipe, profile=profile, stats=stats, manifest=windows.manifest, model=str(source.resolve()),
        architecture=asdict(architecture), lora=lora_scales, rank=args.lora_rank, encoders=encoder_settings,
        steps=steps, batch=args.batch_size, accumulation=args.grad_accum, variants=args.cache_variants,
        cache=bool(cache), text_cache=bool(text_cache), seed=args.seed, distributed=run.mode,
    ))
    progress = dict(step=0, updates=0, batches=0)
    # Replicas share initialization, but corruption/dropout RNG is rank-local.
    torch.manual_seed(args.seed + run.rank)
    if args.resume:
        progress = load_checkpoint(Path(args.resume), model, optimizer, scheduler, signature, run)
    elif any(work.glob("step-*")):
        raise FileExistsError(f"{work} has checkpoints: pass --resume or choose a different output")
    if stop < progress["step"]:
        raise ValueError("--export-step precedes the resumed checkpoint")
    iterator = _batches(data, run, args, progress)
    for step in range(progress["step"] + 1, stop + 1):
        batches = [_flows(next(iterator), encoders, cache, text_cache, args.cache_variants, run.device, architecture, flow)
                   for _ in range(args.grad_accum)]
        loss, norm, status = _step(batches, model, raw, optimizer, scheduler, parameters, settings, flow, run,
                                   progress, ema if ema.get("enabled") else None)
        progress["step"] = step
        progress["batches"] += len(batches)
        if run.rank == 0:
            print(f"step={step} updates={progress['updates']} loss={loss:.6g} grad_norm={norm:.6g} {status}", flush=True)
        if step == stop or (save_every and step % save_every == 0):
            save_checkpoint(work / f"step-{step:08d}", model, optimizer, scheduler, progress, signature, run)
    if not progress["updates"]:
        raise RuntimeError("No optimizer update succeeded; refusing to export the initialization")
    metadata = dict(weights_source=weights_source, encoders=encoder_settings,
                    init=args.init, init_bundle=source, revision=args.revision,
                    training=dict(step=progress["step"], updates=progress["updates"],
                                  global_batch=args.batch_size * args.grad_accum * run.size))
    with ema_weights(optimizer) if weights_source == "ema" else nullcontext():
        export_bundle(output, model, architecture, recipe, profile, stats, lora_scales, run,
                      metadata=metadata, label_coverage=windows.manifest.get("label_coverage"))
