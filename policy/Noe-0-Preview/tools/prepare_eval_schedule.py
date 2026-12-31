from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from noe_robotwin.config import load_config


def build_schedule(config_path: Path, *, gpu_ids: str, task: str | None = None) -> dict:
    if task is not None:
        if not re.fullmatch(r"[A-Za-z0-9_]+", task):
            raise ValueError(
                "Task name must contain only letters, digits, and underscores"
            )
        names = [task]
    else:
        config = load_config(config_path)
        names = [
            Path(entry).name.split("-", 1)[0]
            for entry in config["datasets"]["vla_data"]["dataset_dirs"]
        ]
        if (
            len(names) != 50
            or len(set(names)) != 50
            or any(not re.fullmatch(r"[A-Za-z0-9_]+", name) for name in names)
        ):
            raise ValueError("Training recipe must name 50 distinct RoboTwin tasks")
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", gpu_ids):
        raise ValueError("GPU IDs must be comma-separated integers")
    ids = [int(value) for value in gpu_ids.split(",")]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate GPU IDs")
    return {"gpu_ids": ids, "jobs_per_gpu": 1, "num_workers": 1, "tasks": names}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an official RoboTwin multi-task schedule from the training recipe"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-ids", required=True)
    parser.add_argument("--task")
    args = parser.parse_args()
    schedule = build_schedule(args.config, gpu_ids=args.gpu_ids, task=args.task)
    with args.output.open("x") as output:
        yaml.safe_dump(schedule, output, sort_keys=False)


if __name__ == "__main__":
    main()
