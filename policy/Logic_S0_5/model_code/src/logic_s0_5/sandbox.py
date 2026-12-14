"""Logic-S0.5 Sandbox collection, annotation, replay and VPP2 data preparation."""

import argparse
import json
from pathlib import Path


def self_distill(args: argparse.Namespace) -> dict:
    import yaml

    from .self_distill.pipeline import prepare
    from .self_distill.rollout import collect
    from .self_distill.vlm import LocalVLLM, ServedVLLM

    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config else {}
    if isinstance(config, dict) and "vlm" in config:
        config = config["vlm"]
    if not isinstance(config, dict):
        raise ValueError("The self-distillation configuration must be a YAML mapping")
    samples = args.samples if args.samples is not None else config.get("samples", 25)
    seed = args.seed if args.seed is not None else config.get("seed", 0)
    if type(samples) is not int or not 2 <= samples <= 96:
        raise ValueError("samples must be an integer from 2 to 96")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if args.collector and args.checkpoint is None:
        raise ValueError("--collector requires --checkpoint")
    backend = None
    if args.backend == "replay":
        if args.annotations is None:
            raise ValueError("Replay requires --annotations with a recorded annotation directory")
    elif args.annotations:
        raise ValueError("--annotations applies to the replay backend")
    elif args.backend == "vllm":
        if args.model_path is None:
            raise ValueError("Local vLLM requires --model-path")
        options = config.get("vllm", {})
        if not isinstance(options, dict):
            raise ValueError("The vllm configuration must be a YAML mapping")
        options = {"max_model_len": 16384, **options}
        if args.tensor_parallel_size is not None:
            options["tensor_parallel_size"] = args.tensor_parallel_size
    elif not args.base_url or not args.model:
        raise ValueError("The served backend requires --base-url and --model")

    # Finish collection before loading the VLM. The training coordinator launches
    # this module in a separate process so its GPU memory is released before training.
    output.mkdir(parents=True)
    rollouts = (collect(args.collector, args.checkpoint, output / "rollouts", seed)
                if args.collector else args.rollouts)
    if args.backend == "vllm":
        backend = LocalVLLM(args.model_path, samples=samples, seed=seed, options=options)
    elif args.backend == "served":
        backend = ServedVLLM(args.base_url, args.model, seed)

    return prepare(rollouts, output / "review", samples, seed, backend, args.annotations)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    distill = commands.add_parser("self-distill")
    source = distill.add_mutually_exclusive_group(required=True)
    source.add_argument("--rollouts", type=Path, help="JSONL manifest of pre-recorded rollouts")
    source.add_argument("--collector", help="External Python module:function for policy rollouts")
    distill.add_argument("--checkpoint", type=Path)
    distill.add_argument("--config", type=Path)
    distill.add_argument("--backend", choices=("vllm", "served", "replay"), default="vllm")
    distill.add_argument("--annotations", type=Path)
    distill.add_argument("--model-path", type=Path)
    distill.add_argument("--model")
    distill.add_argument("--base-url")
    distill.add_argument("--samples", type=int)
    distill.add_argument("--seed", type=int)
    distill.add_argument("--tensor-parallel-size", type=int)
    distill.add_argument("--output", type=Path, required=True)

    native = commands.add_parser("prepare-vpp2")
    for name in ("pairs", "stats", "output"):
        native.add_argument(f"--{name}", type=Path, required=True)

    collector = commands.add_parser("collect")
    collector.add_argument("--collector", required=True)
    collector.add_argument("--checkpoint", type=Path, required=True)
    collector.add_argument("--seed", type=int, required=True)
    collector.add_argument("--output", type=Path, required=True)
    return root


def main() -> None:
    root = parser()
    args = root.parse_args()
    try:
        if args.command == "self-distill":
            result = self_distill(args)
        elif args.command == "prepare-vpp2":
            from .self_distill.data.vpp2 import prepare

            result = {"episodes": prepare(args.pairs, args.stats, args.output),
                      "output": str(args.output.resolve())}
        else:
            from .self_distill.rollout import collect

            path = collect(args.collector, args.checkpoint, args.output, args.seed)
            (args.output / "manifest.path").write_text(str(path), encoding="utf-8")
            result = {"rollouts": str(path)}
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ImportError, OSError, ValueError, KeyError, TypeError, AssertionError) as error:
        root.exit(1, f"logical-s05: {error}\n")


if __name__ == "__main__":
    main()
