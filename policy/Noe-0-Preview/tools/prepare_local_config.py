from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noe_robotwin.config import load_config


def relocate(
    config: dict, data_root: Path, source_dir: Path, parent: Path, wan: Path
) -> dict:
    runtime = config["runtime"]
    runtime["checkpoint"] = None
    runtime["parent_checkpoint"] = str(parent)
    runtime["video_assets"] = runtime["text_assets"] = str(wan)
    dataset = config["datasets"]["vla_data"]
    dataset["dataroot_dir"] = str(data_root)
    dataset["dataset_dirs"] = [
        str(data_root / Path(path).name)
        for path in dataset.pop("dataset_tasks", dataset.get("dataset_dirs", []))
    ]
    for container, key in (
        (runtime, "inference_norm_stats"),
        (dataset, "pretrained_norm_stats"),
    ):
        value = container.get(key)
        if value:
            candidate = Path(value)
            container[key] = str(
                candidate
                if candidate.is_absolute()
                else (source_dir / candidate).resolve()
            )
    for key in ("split_manifest", "episode_ids"):
        candidate = Path(config["data"][key])
        config["data"][key] = str(
            candidate if candidate.is_absolute() else (source_dir / candidate).resolve()
        )
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--wan-assets", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        raise ValueError(
            "Do not overwrite the portable recipe; write a separate local YAML"
        )
    config = relocate(
        load_config(args.source),
        args.data_root,
        args.source.resolve().parent,
        args.parent_checkpoint,
        args.wan_assets,
    )
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(yaml.safe_dump(config, sort_keys=False, width=120))


if __name__ == "__main__":
    main()
