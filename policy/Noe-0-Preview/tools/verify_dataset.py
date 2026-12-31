from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noe_robotwin.config import load_config, relocated_split_manifest


CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def verify(config_path: Path, *, full: bool = False) -> dict:
    config = load_config(config_path)
    roots = [Path(value) for value in config["datasets"]["vla_data"]["dataset_dirs"]]
    split = json.loads(Path(config["data"]["episode_ids"]).read_text())
    manifest = relocated_split_manifest(config)
    if len(roots) != 50 or set(split) != {root.name for root in roots}:
        raise ValueError("Frozen episode IDs must cover exactly 50 dataset roots")
    train_count = validation_count = checked_episodes = 0
    for root in roots:
        info = json.loads((root / "meta/info.json").read_text())
        if info["codebase_version"] != "v2.1":
            raise ValueError(f"Expected LeRobot v2.1: {root}")
        features = info["features"]
        if features["action"]["shape"] != [16] or features["observation.state"][
            "shape"
        ] != [16]:
            raise ValueError(f"Expected EEF16 action/state: {root}")
        for camera in CAMERAS:
            if f"observation.images.{camera}" not in features:
                raise ValueError(f"Missing camera {camera}: {root}")
        train_ids = split[root.name]["train_episode_ids"]
        val_ids = split[root.name]["val_episode_ids"]
        selected = train_ids + val_ids
        if (
            len(val_ids) != 1
            or len(selected) != len(set(selected))
            or any(
                not isinstance(episode_id, int) or not 0 <= episode_id < 50
                for episode_id in selected
            )
        ):
            raise ValueError(f"Invalid frozen episode selection: {root}")
        # The experiment mount can retain all 50 source slots. The combined
        # release lists only retained episodes, with the same noncontiguous IDs.
        index_path = root / "meta/episode_ids.json"
        if index_path.exists():
            if json.loads(index_path.read_bytes()) != {
                "train": train_ids,
                "validation": val_ids,
            }:
                raise ValueError(f"Release split differs from the frozen IDs: {root}")
            rows = [
                json.loads(line)
                for line in (root / "meta/episodes.jsonl").read_bytes().splitlines()
            ]
            if (
                [row["episode_index"] for row in rows] != sorted(selected)
                or info["total_episodes"] != len(rows)
                or info["total_frames"] != sum(row["length"] for row in rows)
            ):
                raise ValueError(f"Combined release metadata differs: {root}")
        elif info["total_episodes"] != 50:
            raise ValueError(
                f"Extract the validation archive after the training archives: {root}"
            )
        train_count += len(train_ids)
        validation_count += len(val_ids)
        for episode_id in selected if full else selected[:1]:
            location = {
                "episode_chunk": episode_id // info["chunks_size"],
                "episode_index": episode_id,
            }
            if not (root / info["data_path"].format(**location)).is_file():
                raise FileNotFoundError(f"Missing Parquet episode {episode_id}: {root}")
            for camera in CAMERAS:
                video = root / info["video_path"].format(
                    **location, video_key=f"observation.images.{camera}"
                )
                if not video.is_file():
                    raise FileNotFoundError(video)
            checked_episodes += 1
    if (train_count, validation_count) != (2419, 50) or (
        manifest["train"]["sample_count"],
        manifest["validation_split"]["sample_count"],
    ) != (528998, 10753):
        raise ValueError("Frozen split or training windows differ from the reference")
    return {
        "status": "PASS",
        "task_roots": len(roots),
        "training_episodes": train_count,
        "validation_episodes": validation_count,
        "file_sets_checked": checked_episodes,
        "full_file_check": full,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the prepared RoboTwin LeRobot v2.1 export"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/spaceaug_global.yaml",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Check all selected Parquet and camera video files",
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.config, full=args.full)))


if __name__ == "__main__":
    main()
