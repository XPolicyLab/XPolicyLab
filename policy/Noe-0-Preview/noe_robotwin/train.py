from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from .config import load_config, require_contract, validate_runtime_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Noe-0-Preview native post-training wrapper"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    require_contract(config)
    validate_runtime_paths(config, checkpoint=args.checkpoint)
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "vendor"))

    sys.argv = [
        "noe_robotwin.native16_train",
        "--config",
        str(args.config),
        "--checkpoint",
        str(args.checkpoint),
        "--output",
        str(args.output),
        "--updates",
        str(config["training"]["updates"]),
        "--epochs",
        str(config["training"]["epochs"]),
        "--microbatch",
        str(config["training"]["microbatch"]),
        "--global-batch",
        str(config["training"]["global_batch"]),
        "--seed",
        str(config["training"]["seed"]),
        "--num-workers",
        str(config["training"]["num_workers"]),
        "--prefetch-factor",
        str(config["training"]["prefetch_factor"]),
        "--learning-rate",
        str(config["training"]["learning_rate"]),
        "--min-learning-rate",
        str(config["training"]["min_learning_rate"]),
        "--beta1",
        str(config["training"]["betas"][0]),
        "--beta2",
        str(config["training"]["betas"][1]),
        "--weight-decay",
        str(config["training"]["weight_decay"]),
        "--warmup-fraction",
        str(config["training"]["warmup_fraction"]),
        "--max-grad-norm",
        str(config["training"]["max_grad_norm"]),
        "--compile-blocks"
        if config["training"]["compile_blocks"]
        else "--no-compile-blocks",
    ]
    runpy.run_module("noe_robotwin.native16_train", run_name="__main__")


if __name__ == "__main__":
    main()
