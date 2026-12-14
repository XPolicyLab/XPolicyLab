"""Build RoboTwin pooled-frame q01/q99 statistics from frozen training episodes.

The historical source run published the statistics but not a reproducible generation
script. The frozen artifact retained legacy moments and frame count while
replacing pooled extrema/quantiles. This implementation reconstructs those
fields from the frozen training parquet and a SHA-checked legacy template.
The optional template-free mode recomputes all fields using the NOE reader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "vendor")]

from noe_robotwin.config import load_config, relocated_split_manifest
from noe_wam.dataloader.wam_datasets.wam_processor import (
    WAMProcessor,
    save_dataset_stats_to_json,
)
from noe_wam.dataloader.wam_datasets.wam_video_dataset import _EpisodeParquetStore


def frozen_stores(config: dict) -> tuple[list[_EpisodeParquetStore], dict]:
    dataset = config["datasets"]["vla_data"]
    manifest = relocated_split_manifest(config)
    frozen = json.loads(Path(config["data"]["episode_ids"]).read_text())
    roots = [Path(path) for path in dataset["dataset_dirs"]]
    if len(roots) != len({root.name for root in roots}) or set(frozen) != {
        root.name for root in roots
    }:
        raise ValueError(
            "Frozen episode roots must match YAML dataset directories exactly"
        )
    stores = []
    for root in roots:
        item = frozen[root.name]
        train = [int(value) for value in item["train_episode_ids"]]
        validation = [int(value) for value in item["val_episode_ids"]]
        if len(train) != len(set(train)) or len(validation) != len(set(validation)):
            raise ValueError(f"Duplicate frozen episode IDs: {root.name}")
        if set(train) & set(validation):
            raise ValueError(f"Training/validation overlap: {root.name}")
        stores.append(
            _EpisodeParquetStore(root, max_cached_episodes=0, allowed_episode_ids=train)
        )
    train_count = sum(store.num_episodes for store in stores)
    validation_count = sum(len(item["val_episode_ids"]) for item in frozen.values())
    if (train_count, validation_count) != (
        manifest["train"]["selected_episode_count"],
        manifest["validation_split"]["selected_episode_count"],
    ):
        raise ValueError("Frozen episode counts disagree with the split manifest")
    return stores, manifest


def pooled_fields(chunks: list[np.ndarray], *, steps: int) -> dict[str, list]:
    if not chunks:
        raise ValueError("No training frames found")
    frames = np.concatenate(chunks, axis=0)
    if frames.ndim != 2 or not np.isfinite(frames).all():
        raise ValueError("Expected finite [frames, dimensions] values")
    minimum = frames.min(axis=0).tolist()
    maximum = frames.max(axis=0).tolist()
    q01 = np.quantile(frames, 0.01, axis=0).tolist()
    q99 = np.quantile(frames, 0.99, axis=0).tolist()
    return {
        "stepwise_min": [minimum] * steps,
        "stepwise_max": [maximum] * steps,
        "global_min": minimum,
        "global_max": maximum,
        "stepwise_q01": [q01] * steps,
        "stepwise_q99": [q99] * steps,
        "global_q01": q01,
        "global_q99": q99,
    }


def build_stats(
    config: dict, *, template: dict | None = None, expected_frames: int | None = None
) -> dict:
    dataset = config["datasets"]["vla_data"]
    shape_meta = dataset["shape_meta"]
    stores, manifest = frozen_stores(config)
    stats = (
        template
        if template is not None
        else WAMProcessor.compute_dataset_stats(
            stores, shape_meta, action_size=int(dataset["num_frames"]) - 1
        )
    )
    if stats["num_episodes"] != manifest["train"]["selected_episode_count"]:
        raise ValueError("Statistics episode count differs from frozen split")
    for field in ("state", "action"):
        for meta in shape_meta[field]:
            key = meta["key"]
            column = "observation.state" if field == "state" else "action"
            if key != "default":
                column += f".{key}"
            selected = meta.get("indices", meta.get("raw_indices"))
            chunks = []
            for store in stores:
                for episode_index in range(store.num_episodes):
                    episode = store.get_episode_data(episode_index)
                    values = np.stack(episode[column].tolist()).astype(np.float32)
                    if values.ndim == 1:
                        values = values[:, None]
                    if selected is not None:
                        values = values[:, [int(index) for index in selected]]
                    if values.shape[1] != int(meta["shape"]):
                        raise ValueError(f"Unexpected dimensions for {field}.{key}")
                    chunks.append(values)
            observed_frames = sum(len(chunk) for chunk in chunks)
            if expected_frames is not None and observed_frames != expected_frames:
                raise ValueError(
                    f"Frame count differs from recipe: {field}.{key}: {observed_frames}"
                )
            if template is None and observed_frames != stats["num_transition"]:
                raise ValueError(
                    f"Frame count differs from computed statistics: {field}.{key}"
                )
            steps = 1 if field == "state" else int(dataset["num_frames"]) - 1
            stats[field][key].update(pooled_fields(chunks, steps=steps))
    stats["normalization_note"] = (
        f"global pooled-frame q01/q99 over {stats['num_episodes']} train episodes "
        "(fix for per-episode min/max of q01/q99)"
    )
    return stats


def compare_reference(stats: dict, reference: Path, *, tolerance: float) -> None:
    expected = json.loads(reference.read_text())
    if (stats["num_episodes"], stats["num_transition"]) != (
        expected["num_episodes"],
        expected["num_transition"],
    ):
        raise ValueError("Reference episode/frame count differs")
    for field in ("state", "action"):
        for key in stats[field]:
            for name, values in stats[field][key].items():
                difference = np.max(
                    np.abs(np.asarray(values) - np.asarray(expected[field][key][name]))
                )
                if difference > tolerance:
                    raise ValueError(
                        f"Reference differs at {field}.{key}.{name}: {difference:g}"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    config_group = parser.add_mutually_exclusive_group(required=True)
    config_group.add_argument("--config", type=Path)
    config_group.add_argument("--recipe", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    template = None
    expected_frames = None
    if args.recipe:
        recipe_path = args.recipe.resolve()
        recipe = yaml.safe_load(recipe_path.read_text())
        recipe_dir = recipe_path.parent
        config_path = recipe_dir / recipe["training_config"]
        template_path = (recipe_dir / recipe["template_stats"]).resolve()
        template_bytes = template_path.read_bytes()
        template_hash = hashlib.sha256(template_bytes).hexdigest()
        if template_hash != recipe["template_sha256"]:
            raise ValueError(f"Legacy template hash differs: {template_hash}")
        template = json.loads(template_bytes)
        expected_frames = int(recipe["raw_frame_count"])
        output = (args.output or recipe_dir / recipe["output"]).resolve()
        reference_path = (recipe_dir / recipe["reference_stats"]).resolve()
        reference = args.reference or (
            reference_path if reference_path.is_file() else None
        )
    else:
        if args.output is None:
            parser.error("--output is required with --config")
        config_path = args.config
        output = args.output.resolve()
        reference = args.reference
    config = load_config(config_path)
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing statistics: {output}")
    stats = build_stats(config, template=template, expected_frames=expected_frames)
    if reference:
        compare_reference(stats, reference, tolerance=args.tolerance)
    if args.recipe:
        serialized = json.dumps(stats).encode("utf-8")
        result_hash = hashlib.sha256(serialized).hexdigest()
        if result_hash != recipe["reference_sha256"]:
            raise ValueError(
                f"Generated statistics differ from frozen SHA256: {result_hash}"
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    if template is None:
        save_dataset_stats_to_json(stats, str(output))
    else:
        with output.open("xb") as stream:
            stream.write(serialized)
    print(f"{output} sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
