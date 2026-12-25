"""Run with torchrun --standalone --nproc-per-node=8 training/test_schedule.py."""
import os
from types import SimpleNamespace
import torch
import torch.distributed as dist
if __package__:
    from .schedule import plan, batches, ShardedStep, learning_rate, ADAM, GLOBAL, PEAK
    from .train import CPUAdamW
else:
    from schedule import plan, batches, ShardedStep, learning_rate, ADAM, GLOBAL, PEAK
    from train import CPUAdamW


def check():
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")
    args = SimpleNamespace(accumulation=None, batch_size=16, lr=PEAK, steps=None)
    assert GLOBAL == (512,) * 4
    cfgs = plan(args, 1024, world, 2048)
    for size in (32, 16, 8, 4, 2, 1):
        schedule = plan(args, 1024, size, 2048)
        assert all(c["batch_size"] == 16 and c["accumulation"] == 32 // size
                   and c["global_batch_size"] == 512 for c in schedule)
        assert plan(args, 0, size, 2048, action_only=True) == schedule[-1:]
    smoke = plan(args, 512, 32, 512)
    assert [c["steps"] for c in smoke] == [16, 16, 16, 8]
    ids = [i for rank_id in range(32)
           for i in next(batches(range(512), smoke[0], rank_id, 42))]
    assert sorted(ids) == list(range(512))
    for i, cfg in enumerate(cfgs):
        assert cfg["global_batch_size"] == GLOBAL[i]
        stream = batches(range(1024), cfg, rank, 42)
        ids = torch.tensor([j for _ in range(cfg["accumulation"]) for j in next(stream)], device=device)
        chunks = [torch.empty_like(ids) for _ in range(world)]
        dist.all_gather(chunks, ids)
        assert torch.cat(chunks).numel() == torch.cat(chunks).unique().numel() == GLOBAL[i]
        if rank == 0:
            print(world, cfg["batch_size"], cfg["accumulation"], GLOBAL[i])
        assert cfg["steps"] == 32
        assert learning_rate(cfg, 2) == PEAK[i]
        assert abs(learning_rate(cfg, 32) - .1 * PEAK[i]) < 1e-12
    assert [c["steps"] for c in plan(args, 12800, world, 6400)] == [400, 400, 400, 96]
    assert plan(args, 0, world, 6400, action_only=True)[0]["steps"] == 96
    args.steps = [7]
    assert plan(args, 0, world, 6400, action_only=True)[0]["steps"] == 7
    params = [torch.nn.Parameter(torch.full((3,), float(i), device=device)) for i in range(max(world, 6))]
    refs = [torch.nn.Parameter(x.detach().clone()) for x in params]
    trainer = ShardedStep(params, rank, world, CPUAdamW, .01)
    opt = torch.optim.AdamW(refs, lr=.01, **ADAM)
    for step in range(3):
        for i, (p, ref) in enumerate(zip(params, refs)):
            grads = [0 if (j + i) % world == 0 else j - step + i for j in range(world)]
            p.grad = torch.full_like(p, grads[rank]) if (rank+i) % world else None
            ref.grad = torch.full_like(ref, sum(grads) / world)
        torch.nn.utils.clip_grad_norm_(refs, 1.)
        opt.step()
        trainer.step(.01)
        for p, ref in zip(params, refs):
            torch.testing.assert_close(p, ref)
    if rank == 0:
        print("PASS distributed batch coverage, scheduler, gradient averaging and AdamW shards")


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    else:
        dist.init_process_group("gloo")
    try:
        check()
    finally:
        dist.destroy_process_group()
