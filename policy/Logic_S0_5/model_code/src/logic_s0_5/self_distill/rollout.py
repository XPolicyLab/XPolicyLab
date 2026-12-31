"""Read recorded rollouts or collect them through a caller-supplied Sandbox."""

from collections import defaultdict
from importlib import import_module
from pathlib import Path
from typing import Protocol

from .data.schema import read_jsonl


def rollout_groups(path: Path):
    groups = defaultdict(list)
    seen = set()
    required = ("episode_id", "task_id", "scene_id", "policy_id", "instruction", "video")
    for row in read_jsonl(path):
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in required):
            raise ValueError(f"Rollouts require string fields {', '.join(required)}")
        if row["episode_id"] in seen or type(row.get("success")) is not bool:
            raise ValueError(f"Expected unique episode_id and boolean success: {row['episode_id']}")
        seen.add(row["episode_id"])
        key = (row["policy_id"], row["task_id"], row["scene_id"])
        if groups[key] and groups[key][0]["instruction"] != row["instruction"]:
            raise ValueError(f"Inconsistent instructions in group {key}")
        row["video"] = (path.parent / row["video"]).resolve()
        if row["success"]:
            if not isinstance(row.get("actions"), str) or not row["actions"].strip():
                raise ValueError(f"Successful rollout needs an actions CSV: {row['episode_id']}")
            row["actions"] = (path.parent / row["actions"]).resolve()
            if type(row.get("fps")) is not int or row["fps"] < 1:
                raise ValueError(f"Successful rollout needs positive integer fps: {row['episode_id']}")
            action_columns = row.get("action_columns")
            state_columns = row.get("state_columns", [])
            if not isinstance(action_columns, list) or not action_columns or not isinstance(state_columns, list):
                raise ValueError("Specify action_columns and optionally state_columns as arrays")
            fields = action_columns + state_columns
            if (any(not isinstance(x, str) or not x.strip() or x in {"frame", "clip_frame"} for x in fields)
                    or len(fields) != len(set(fields))):
                raise ValueError("Action and state columns must be unique feature names")
        groups[key].append(row)
    if not groups:
        raise ValueError("Rollout manifest is empty")
    return groups


class RolloutCollector(Protocol):
    def __call__(self, *, checkpoint: Path, output: Path, seed: int) -> Path:
        """Run policy inference in the caller's environment and return its JSONL manifest."""
        ...


def collect(target: str, checkpoint: Path, output: Path, seed: int) -> Path:
    module, separator, name = target.partition(":")
    if not separator or not module or not name:
        raise ValueError("--collector must be a Python module:function")
    checkpoint = checkpoint.resolve(strict=True)
    output = output.resolve()
    output.mkdir(parents=True)
    collector: RolloutCollector = getattr(import_module(module), name)
    manifest = Path(collector(checkpoint=checkpoint, output=output, seed=seed))
    return (output / manifest).resolve(strict=True)
