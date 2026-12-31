"""Four-stage training from Xiaomi-Robotics-1-5B or an exported checkpoint."""
import argparse
import json
from pathlib import Path
import random
import os
import torch.distributed as dist
if __package__:
    from .provenance import inventory, digest
    from .base import DEFAULT_BASE, training_input, load_initial_weights
    from .local_assets import local_assets
    from .downstream import load_downstream
    from .schedule import ADAM, BATCH, PEAK, ShardedStep, batches, learning_rate, plan
else:
    from provenance import inventory, digest
    from base import DEFAULT_BASE, training_input, load_initial_weights
    from local_assets import local_assets
    from downstream import load_downstream
    from schedule import ADAM, BATCH, PEAK, ShardedStep, batches, learning_rate, plan
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import default_collate
if __package__:
    from .stages import STAGES, FourStage, objective
else:
    from stages import STAGES, FourStage, objective


def move(tree, device):
    if isinstance(tree, dict):
        return {key: move(v, device) for key, v in tree.items()}
    return tree.to(device) if torch.is_tensor(tree) else tree


def batch_for(rows, dataset, collate, stage, fields, codebook):
    # A single retained index travels through the packing/length filter.
    items = []
    for i, row in enumerate(rows):
        item = dataset[row if stage == "action" else row["_index"]]
        items.append(dict(item, annotation_index=i))
    batch = collate(items)
    kept = [rows[i] for i in batch.pop("annotation_index").tolist()]
    labels = {}
    if stage in ("ar", "joint"):
        texts, codes = [], []
        tokenizer = collate.processor.tokenizer
        for row in kept:
            if not row["text"].strip():
                raise ValueError("Missing text supervision")
            ids = tokenizer.encode(row["text"], add_special_tokens=False)
            texts.append(torch.tensor(ids + [tokenizer.eos_token_id]))
            seq = torch.tensor(row["codes"])
            if (seq.ndim != 1 or seq.dtype != torch.long or not seq.numel()
                    or seq.min() < 0 or seq.max() >= codebook):
                raise ValueError("Invalid discrete action codes")
            codes.append(seq)
        labels = {k: pad_sequence(v, batch_first=True, padding_value=-100)
                  for k, v in (("text", texts), ("codes", codes))}
    if stage in ("slots", "joint"):
        labels["slots"] = default_collate([
            {key: {"value": torch.as_tensor(r["slots"][key]["value"]),
                   "mask": torch.as_tensor(r["slots"][key]["mask"], dtype=torch.bool)}
             for key in fields} for r in kept])
    return batch, labels or None


def load_data(spec, root, manifest, batch_size=BATCH):
    from mibot.data.datasets.json_dataset import JsonDataset
    root = root.resolve()
    from mibot.utils.io import resize_image
    from PIL import Image
    if __package__:
        from .video_frames import read_rgb_frames
    else:
        from video_frames import read_rgb_frames
    samples, offsets = [], []
    paths = {}
    with manifest.open("rb") as reader:
        while True:
            offset = reader.tell()
            line = reader.readline()
            if not line:
                break
            r = json.loads(line)
            key = r["file"]
            if key not in paths:
                path = (root / key).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f"Invalid trajectory: {path}")
                paths[key] = str(path)
            samples.append(dict(file=paths[key], frame_index=r["frame_index"]))
            offsets.append(offset)
    if not samples:
        raise ValueError("Empty manifest")

    class Rows:
        def __len__(self):
            return len(offsets)

        def __getitem__(self, index):
            with manifest.open("rb") as reader:
                reader.seek(offsets[index])
                return dict(json.loads(reader.readline()), _index=index)

    class Anchors(JsonDataset):
        def _samples(self):
            return samples

        def _frames(self, stream, frames):
            path = str(root.parent / stream["path"])
            indices = [i + int(stream.get("start", 0)) for i in frames]
            raw = read_rgb_frames(path, indices)
            return [Image.fromarray(x) for x in self._crop_bbox(raw, stream.get("crop_bbox"))]

        def _images(self, traj, keys, frame):
            from mibot.data.datasets.json_dataset import get_value
            return [self._frames(stream, [frame])[0] for key in keys
                    for stream in get_value(traj, key)]

        def _thumbs_path(self, path):
            rel = Path(path).relative_to(root)
            return str(root.parent / "thumbs" / rel.with_suffix(
                f".ego{self.history_res}s{self.thumbs_stride}.npy"))

        def _validate_history_grid(self):
            if Path(self._thumbs_path(self.files[0])).exists():
                super()._validate_history_grid()

        def _history_images(self, path, anchors):
            if not anchors or Path(self._thumbs_path(path)).exists():
                return super()._history_images(path, anchors)
            traj = self._read_json(path)
            frames = [a - a % self.thumbs_stride for a in anchors]
            images = self._frames(traj["observations"]["ego"][0], frames)
            return [resize_image(x, factor=32, max_pixels=self.history_res**2) for x in images]

    params = dict(thumbs_stride=5, history_detach=1)
    params.update(spec["normalization_and_history"])
    params["batch_size"] = batch_size
    params["paths"] = sorted(paths.values())
    dataset = Anchors({"train_datasets": params})
    for i, r in enumerate(samples):
        if not 0 <= r["frame_index"] < int(dataset._read_json(r["file"])["num_frames"]):
            raise ValueError(f"Invalid frame in row {i}")
    return dataset, Rows()


class CPUAdamW:
    """Keep optimizer state in host RAM, staging one tensor gradient at a time."""
    def __init__(self, params, lr):
        self.params = list(params)
        self.master = [p.detach().to("cpu", dtype=torch.float32, copy=True) for p in params]
        self.optimizer = torch.optim.AdamW(self.master, lr=lr, **ADAM)
        self.param_groups = self.optimizer.param_groups

    @torch.no_grad()
    def step(self):
        # AdamW updates are parameter-local. Avoid a full CPU gradient copy.
        group = self.optimizer.param_groups[0]
        try:
            for p, master in zip(self.params, self.master):
                if p.grad is None:
                    continue
                master.grad = p.grad.detach().to("cpu", dtype=torch.float32)
                group["params"] = [master]
                self.optimizer.step()
                master.grad = None
                p.copy_(master)
        finally:
            group["params"] = self.master


def run(args):
    from mibot.models import MIMODEL
    from mibot.data.collate.custom_collate import CustomCollate
    from transformers.modeling_utils import no_init_weights
    import numpy as np
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    spec, initial_weights, layout = training_input(args.base)
    if args.normalization:
        ref = json.loads(args.normalization.read_text())["normalization_and_history"]
        stats = spec["normalization_and_history"]
        for key in ("mean", "std", "q01", "q99"):
            values = np.asarray(ref[key], dtype=float)
            if values.shape != np.shape(stats[key]) or not np.isfinite(values).all():
                raise ValueError(f"Invalid normalization field {key}")
            stats[key] = ref[key]
    downstream = load_downstream(spec, args.downstream, args.batch_size)
    stages = STAGES[-1:] if args.action_only else STAGES
    if args.action_only:
        dataset, rows = downstream, range(len(downstream))
    else:
        dataset, rows = load_data(spec, args.data, args.annotations, args.batch_size)
    schedule = plan(args, len(rows), world, len(downstream), action_only=args.action_only)
    with local_assets():
        collate = CustomCollate()
        with no_init_weights():
            policy = MIMODEL.build(spec["model"])
    token_budget = collate.max_length
    load_initial_weights(policy, initial_weights, layout)
    model = FourStage(policy, args.codebook).cuda()
    if not args.cpu_offload:
        # FP32 embedding weights produce FP32 outputs even under autocast.
        # Cast only the forwards, keeping FP32 gradients and optimizer state.
        vlm = policy.vlm.model
        for layer in (vlm.get_input_embeddings(), vlm.action_embed, vlm.score_embed):
            layer.register_forward_hook(lambda module, inputs, output: output.bfloat16())
    if world > 1:
        for p in model.parameters():
            dist.broadcast(p.detach(), src=0)
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        provenance = inventory(args, spec, initial_weights, downstream,
                               None if args.action_only else dataset)
        recipe = dict(vars(args), provenance=provenance, initial_weights=initial_weights, initial_layout=layout,
                      downstream_episodes=len(downstream.files),
                      downstream_frames=len(downstream), schedule=dict(zip(stages, schedule)), optimizer=ADAM,
                      warmup_ratio=.08, min_lr_rate=.1, lr_scheduler="cosine")
        (args.output / "recipe.json").write_text(json.dumps(recipe, default=str, indent=2))
    if world > 1:
        dist.barrier()
    for index, (stage, cfg) in enumerate(zip(stages, schedule), start=len(STAGES) - len(stages)):
        if stage == "action":
            dataset, rows = downstream, range(len(downstream))
        dataset.batch_size = cfg["batch_size"]
        pack_size = min(args.pack_size, cfg["batch_size"])
        collate.max_length = token_budget * pack_size
        model.configure(stage, args.last_layers)
        trainable = [p for p in model.parameters() if p.requires_grad]
        factory = CPUAdamW
        if not args.cpu_offload:
            for param in trainable:
                param.data = param.data.float()
            factory = lambda params, lr: torch.optim.AdamW(params, lr=lr, **ADAM)
        optimizer = ShardedStep(trainable, rank, world, factory, cfg["peak_lr"])
        if rank == 0:
            print(stage, cfg, "trainable:", sum(p.numel() for p in trainable), flush=True)
        stream = batches(rows, cfg, rank, args.seed + index * 100000)
        for step in range(1, cfg["steps"] + 1):
            model.zero_grad(set_to_none=True)
            metrics = {}
            for _ in range(cfg["accumulation"]):
                batch = next(stream)
                for offset in range(0, len(batch), pack_size):
                    pack = batch[offset:offset + pack_size]
                    inputs, labels = batch_for(pack, dataset, collate, stage,
                                               model.slots.weights, args.codebook)
                    if inputs["action_vlm_condition_segments"].shape[0] != len(pack):
                        raise ValueError("Packing dropped examples. Increase MAX_LENGTH.")
                    inputs, labels = move(inputs, "cuda"), move(labels, "cuda")
                    weight = len(pack) / (cfg["batch_size"] * cfg["accumulation"])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        losses = model(inputs, labels)
                        loss = objective(stage, losses) * weight
                    loss.backward()
                    for key, value in losses.items():
                        metrics[key] = metrics.get(key, 0.) + value.detach().float() * weight
                    del inputs, labels, loss, losses
            lr = learning_rate(cfg, step)
            optimizer.step(lr)
            if step == 1 or step % 10 == 0 or step == cfg["steps"]:
                values = torch.stack(list(metrics.values()))
                if world > 1:
                    dist.all_reduce(values)
                if rank == 0:
                    print(stage, step, "lr", lr, dict(zip(metrics, (values / world).tolist())), flush=True)
        del optimizer
        model.zero_grad(set_to_none=True)
        if rank == 0 and args.save_stages and stage != "action":
            torch.save(model.state_dict(), args.output / f"{stage}.pt")
        if world > 1:
            dist.barrier()
    if rank == 0:
        torch.save(policy.state_dict(), args.output / "model.pt")
        (args.output / "inference.json").write_bytes((json.dumps(spec, indent=2) + "\n").encode("utf-8"))
        with (args.output / "SHA256SUMS").open("w") as out:
            for name in ("model.pt", "inference.json", "recipe.json", "episodes.jsonl"):
                out.write(f"{digest(args.output / name)}  {name}\n")
    if world > 1:
        dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-only", action="store_true", help="Run only Stage 4 from --base")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE,
                        help="Xiaomi-Robotics-1-5B model_states.pt or an exported policy directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, help="Use four normalization arrays from an explicit inference.json")
    parser.add_argument("--downstream", type=Path, required=True,
                        help="Root directory for converted Stage 4 trajectories")
    parser.add_argument("--steps", type=int, nargs="+", help="One update count per active stage")
    parser.add_argument("--lr", type=float, nargs=4, default=PEAK)
    parser.add_argument("--batch-size", type=int, default=BATCH, help="Maximum per-GPU batch with automatic accumulation")
    parser.add_argument("--pack-size", type=int, default=BATCH, help="Max examples per XR1 forward")
    parser.add_argument("--accumulation", type=int, nargs=4)
    parser.add_argument("--last-layers", type=int, default=8)
    parser.add_argument("--codebook", type=int, default=256)
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep FP32 master weights and AdamW moments on CPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-stages", action="store_true")
    args = parser.parse_args()
    if not args.action_only and (args.data is None or args.annotations is None):
        parser.error("Pretraining requires --data and --annotations")
    if args.steps and len(args.steps) != (1 if args.action_only else 4):
        parser.error("Give one --steps value for --action-only or four for all stages")
    if min(*(args.steps or []), *(args.accumulation or []), *args.lr, args.batch_size,
           args.pack_size, args.last_layers, args.codebook) <= 0:
        parser.error("Steps, rates and sizes must be positive")
    args.pack_size = min(args.pack_size, args.batch_size)
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
