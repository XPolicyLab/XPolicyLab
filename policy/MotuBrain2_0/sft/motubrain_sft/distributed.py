"""torchrun setup, FSDP2 gradient handling and restartable DCP snapshots."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
import random
from tempfile import mkdtemp

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.tensor import DTensor


@dataclass
class Run:
    mode: str
    device: torch.device
    rank: int
    size: int

    def sum(self, tensor):
        if self.size > 1:
            dist.all_reduce(tensor)
        return tensor

    def barrier(self):
        if self.size > 1:
            dist.barrier()

    def share_path(self, path):
        if self.size == 1:
            return Path(path)
        message = [str(path) if self.rank == 0 else None]
        dist.broadcast_object_list(message, src=0)
        return Path(message[0])

    def close(self):
        if self.size > 1:
            dist.destroy_process_group()


def setup(mode, device=None):
    size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"))
    if mode == "none" and size > 1:
        raise ValueError("--distributed none requires a single process")
    if size == 1:
        mode = "none"
    elif mode == "auto":
        mode = "fsdp2" if device.type == "cuda" else "ddp"
    if mode == "fsdp2" and device.type != "cuda":
        raise ValueError("FSDP2 training requires CUDA; use --distributed ddp on CPU")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return Run(mode, device, rank, size)


def wrap_model(model, run):
    if run.mode == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mesh = init_device_mesh("cuda", (run.size,))
        precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for block in model.blocks:
            fully_shard(block.float(), mesh=mesh, mp_policy=precision, reshard_after_forward=True)
        # Convert one block at a time, not a full FP32 copy on every host rank.
        for name, child in model.named_children():
            if name != "blocks":
                child.float()
        return fully_shard(model, mesh=mesh, mp_policy=precision, reshard_after_forward=False)
    model = model.to(device=run.device, dtype=torch.float32)
    if run.mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        devices = [run.device.index] if run.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=devices, find_unused_parameters=True)
    return model


def sync_context(model, run, sync):
    # FSDP2 reduces each microbatch so accumulation stays in sharded FP32
    # gradients instead of retaining a full 20B gradient replica on every GPU.
    return model.no_sync() if run.mode == "ddp" and not sync else nullcontext()


def make_adamw(parameters, *, ema=False, **settings):
    optimizer = torch.optim.AdamW(parameters, **settings)
    # DCP needs the same state layout before and after any backward, including
    # public WAM branches that do not contribute gradients for every parameter.
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            optimizer.state[parameter] = dict(
                step=torch.zeros((), dtype=torch.float32),
                exp_avg=torch.zeros_like(parameter),
                exp_avg_sq=torch.zeros_like(parameter),
            )
            if ema:
                optimizer.state[parameter]["param_ema"] = parameter.detach().clone()
    return optimizer


@torch.no_grad()
def update_ema(optimizer, updates, settings):
    decay = min(settings.get("max_decay", 0.9999), 1 - (1 + updates) ** -settings.get("power", 0.75))
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            average = optimizer.state[parameter]["param_ema"]
            local_shard(average).lerp_(local_shard(parameter), 1 - decay)


def local_shard(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@contextmanager
@torch.no_grad()
def ema_weights(optimizer):
    # EMA is stored with the Adam moments, so DCP saves and restores identical
    # shards. Swap only local shards while the native exporter gathers weights.
    live = []
    try:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                shard = local_shard(parameter)
                live.append((shard, shard.clone()))
                shard.copy_(local_shard(optimizer.state[parameter]["param_ema"]))
        yield
    finally:
        for shard, original in live:
            shard.copy_(original)


@torch.no_grad()
def clip_gradients(parameters, run, limit):
    grads = [local_shard(p.grad) for p in parameters if p.grad is not None]
    sum_squares = torch.zeros((), device=run.device)
    for grad in grads:
        sum_squares += torch.linalg.vector_norm(grad.float()).square()
    if run.mode == "fsdp2":
        run.sum(sum_squares)
    norm = sum_squares.sqrt()
    if grads and torch.isfinite(norm):
        factor = (limit / (norm + 1e-6)).clamp(max=1)
        torch._foreach_mul_(grads, factor)
    return norm


def rng_state(run):
    name, keys, index, gaussian, cached = np.random.get_state()
    return dict(torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(run.device) if run.device.type == "cuda" else None,
                numpy=(name, keys.tolist(), index, gaussian, cached), python=random.getstate())


def restore_rng(state, run):
    torch.set_rng_state(state["torch"])
    if run.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], run.device)
    name, keys, index, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), index, gaussian, cached))
    random.setstate(state["python"])


def save_checkpoint(path, model, optimizer, scheduler, progress, signature, run):
    if run.rank == 0 and path.exists():
        raise FileExistsError(path)
    stage = run.share_path(mkdtemp(prefix=".dcp-", dir=path.parent) if run.rank == 0 else None)
    weights, moments = get_state_dict(model, optimizer)
    dcp.save(dict(model=weights, optimizer=moments), checkpoint_id=stage / "state")
    torch.save(rng_state(run), stage / f"rng-{run.rank}.pt")
    if run.rank == 0:
        torch.save(dict(progress=progress, scheduler=scheduler.state_dict(), signature=signature,
                        world_size=run.size), stage / "progress.pt")
    run.barrier()
    if run.rank == 0:
        stage.rename(path)
    run.barrier()


def load_checkpoint(path, model, optimizer, scheduler, signature, run):
    saved = torch.load(path / "progress.pt", weights_only=True, map_location="cpu")
    if saved["signature"] != signature or saved["world_size"] != run.size:
        raise ValueError("Resume settings, data, or world size differ from the saved run")
    weights, moments = get_state_dict(model, optimizer)
    state = dict(model=weights, optimizer=moments)
    dcp.load(state, checkpoint_id=path / "state")
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    restore_rng(torch.load(path / f"rng-{run.rank}.pt", weights_only=True, map_location="cpu"), run)
    return saved["progress"]
