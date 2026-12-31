"""Batch and optimization schedule for all four training stages."""
import math
import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler

BATCH = 16
GLOBAL = (32 * BATCH,) * 4
PEAK = (1e-5, 2e-5, 1e-5, 2e-5)
ADAM = dict(betas=(0.9, 0.95), eps=1e-6, weight_decay=0.01, foreach=False)


def plan(args, samples, world, downstream_frames, *, action_only=False):
    result = []
    for i, (target, peak) in enumerate(zip(GLOBAL, args.lr)):
        if action_only and i != 3:
            continue
        batch = args.batch_size
        if args.accumulation is None:
            # Cap the local batch when one round would overshoot the target.
            batch = min(batch, target // world)
            if not batch or target % (world * batch):
                raise ValueError(f"Cannot reach global batch {target}. Adjust --batch-size or --accumulation")
            acc = target // (world * batch)
        else:
            acc = args.accumulation[i]
        total = acc * world * batch
        updates = (downstream_frames if i == 3 else samples) // total
        if updates == 0:
            raise ValueError(f"Need at least {total} samples for one complete update")
        steps = args.steps[len(result)] if args.steps else (16 if i < 3 else 8) * updates
        result.append(dict(batch_size=batch, world_size=world, accumulation=acc,
                           global_batch_size=total, steps=steps, peak_lr=peak,
                           warmup_steps=int(.08 * steps)))
    return result


def learning_rate(cfg, step):
    warm = cfg["warmup_steps"]
    if step <= warm:
        return cfg["peak_lr"] * step / warm
    decay = cfg["steps"] - warm
    progress = (step - warm - 1) / max(1, decay - 1)
    return cfg["peak_lr"] * (.1 + .9 * (1 + math.cos(math.pi * progress)) / 2)


def batches(rows, cfg, rank, seed):
    sampler = DistributedSampler(rows, num_replicas=cfg["world_size"], rank=rank,
                                 shuffle=True, seed=seed, drop_last=True)
    batch = cfg["batch_size"]
    usable = len(rows) // cfg["global_batch_size"] * batch * cfg["accumulation"]
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        indices = list(sampler)
        for start in range(0, usable, batch):
            yield [rows[j] for j in indices[start:start + batch]]
        epoch += 1


def owners(params, world):
    loads = [0] * world
    result = {}
    for p in sorted(params, key=lambda p: p.numel(), reverse=True):
        index = min(range(world), key=loads.__getitem__)
        loads[index] += p.numel()
        result[p] = index
    return result


@torch.no_grad()
def sync_gradients(params, world):
    """Average once per update, including parameters used only by some ranks."""
    if world == 1:
        return
    flags = torch.tensor([p.grad is not None for p in params],
                         device=params[0].device, dtype=torch.int32)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    for p, used in zip(params, flags.tolist()):
        if used:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.div_(world)
            dist.all_reduce(p.grad)


class ShardedStep:
    """One optimizer owner per parameter. All ranks hold the full policy."""
    def __init__(self, params, rank, world, factory, peak):
        self.params = params
        self.world = world
        self.owner = owners(params, world)
        local = [p for p in params if self.owner[p] == rank]
        self.optim = factory(local, peak) if local else None

    @torch.no_grad()
    def step(self, lr):
        sync_gradients(self.params, self.world)
        torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
        if self.optim is not None:
            for group in self.optim.param_groups:
                group["lr"] = lr
            self.optim.step()
        if self.world > 1:
            for p in self.params:
                dist.broadcast(p, src=self.owner[p])
