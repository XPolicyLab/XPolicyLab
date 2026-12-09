from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from noe_robotwin.config import (
    load_config,
    relocated_split_manifest,
    require_contract,
    validate_runtime_paths,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate NOE assets without loading a GPU model"
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT / "configs/spaceaug_global.yaml"
    )
    parser.add_argument("--mode", choices=("train", "eval"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--xpl-root", type=Path)
    args = parser.parse_args()
    if args.mode == "train" and args.checkpoint is not None:
        parser.error("--checkpoint is only valid for evaluation")
    config = load_config(args.config)
    require_contract(config)
    checkpoint = (
        config["runtime"]["parent_checkpoint"]
        if args.mode == "train"
        else args.checkpoint or config["runtime"]["checkpoint"]
    )
    validate_runtime_paths(config, checkpoint=checkpoint)
    if args.mode == "train" and not (Path(checkpoint) / "READY").is_file():
        raise FileNotFoundError(
            f"Training parent checkpoint READY does not exist: {checkpoint}"
        )
    assets = json.loads((PROJECT / "configs/assets.json").read_text())
    for relative in assets["assets"]["wan21"]["required_files"]:
        section = (
            "text_assets"
            if relative.startswith(("text_encoder/", "tokenizer/"))
            else "video_assets"
        )
        path = Path(config["runtime"][section]) / relative
        if not path.is_file():
            raise FileNotFoundError(path)
    encoder = Path(config["runtime"]["text_assets"]) / "text_encoder"
    index = encoder / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text()).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Missing or empty weight_map in {index}")
    for name in sorted(set(weight_map.values())):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard filename in {index}: {name!r}")
        if not (encoder / name).is_file():
            raise FileNotFoundError(encoder / name)
    if args.mode == "train":
        manifest = relocated_split_manifest(config)
        if (
            manifest["train"]["sample_count"],
            manifest["validation_split"]["sample_count"],
        ) != (528998, 10753):
            raise ValueError("Frozen window counts differ")
        for entry in config["datasets"]["vla_data"]["dataset_dirs"]:
            if not Path(entry).is_dir():
                raise FileNotFoundError(entry)
        if not Path(config["data"]["episode_ids"]).is_file():
            raise FileNotFoundError(config["data"]["episode_ids"])
    if args.xpl_root:
        root = args.xpl_root.resolve()
        for relative in (
            "setup_policy_server.py",
            "utils/setup_env_client.sh",
            "utils/get_free_port.sh",
        ):
            if not (root / relative).is_file():
                raise FileNotFoundError(root / relative)
        if not (root / "policy/Noe-0-Preview/model.py").is_file():
            raise FileNotFoundError(root / "policy/Noe-0-Preview/model.py")
    print(
        json.dumps(
            {
                "status": "PASS",
                "mode": args.mode,
                "checkpoint": str(checkpoint),
                "gpu_model_loaded": False,
            }
        )
    )


if __name__ == "__main__":
    main()
