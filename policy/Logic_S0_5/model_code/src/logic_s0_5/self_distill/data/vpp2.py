"""Prepare matched EE16 / 25 Hz clips for the upstream VPP2 joint loader."""

import csv
import json
import math
from pathlib import Path
import shutil

from .clips import read_transitions
from .schema import read_jsonl, staged_directory, write_json
from .video import Video


PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
VPP2_SIZE = (880, 480)


def write_clip(pair, source: Path, parquet: Path, schema):
    """Validate an annotated clip and persist only its real transitions."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    action, state = pair["action_columns"], pair["state_columns"]
    if pair["fps"] != 25 or (len(action), len(state)) != (16, 16) or (action, state) != schema:
        raise ValueError("VPP2 requires one consistent EE16 action/state schema at 25 Hz")
    frames = range(pair["first_frame"], pair["last_frame"])
    rows = read_transitions(source / pair["actions"], action + state, frames)
    if not rows or len(rows) != pair["action_count"]:
        raise ValueError("Pair is missing aligned action rows")
    video = Video.read(source / pair["video"])
    if video.size != VPP2_SIZE:
        width, height = video.size
        raise ValueError(f"{video.path}: VPP2 expects 880x480 video, got {width}x{height}")
    video.check_fps(25)
    if len(video.times) != len(rows) + 1:
        raise ValueError(f"{video.path}: expected one observation per action plus the terminal observation")
    indices = pa.array(range(len(rows)), type=pa.int64())
    table = {"frame_index": indices, "raw_frame_index": indices}
    for feature, columns in (("action", action), ("observation.state", state)):
        table[feature] = pa.array([[float(row[name]) for name in columns] for row in rows],
                                  type=pa.list_(pa.float32(), 16))
    pq.write_table(pa.table(table), parquet)
    return video, len(rows)


def prepare(pairs: Path | list[Path], stats: Path, output: Path) -> int:
    """Resolve each clip relative to its own round, including when mixing rounds."""
    manifests = [pairs] if isinstance(pairs, Path) else pairs
    entries = [(path.parent, row) for path in manifests for row in read_jsonl(path)]
    if not entries:
        raise ValueError("No accepted clips")
    normalization = json.loads(stats.read_text(encoding="utf-8"))
    for kind in ("action", "state"):
        for field in ("global_mean", "global_std"):
            values = normalization[kind]["default"][field]
            if len(values) != 16 or not all(
                type(x) in (int, float) and math.isfinite(x) and (field != "global_std" or x > 0)
                for x in values
            ):
                raise ValueError(f"Expected finite EE16 statistics in {kind}.{field}")

    prompts = {}
    records = []
    first = entries[0][1]
    schema = first["action_columns"], first["state_columns"]
    with staged_directory(output) as stage:
        media = stage / "media"
        media.mkdir(parents=True)
        for index, (source, pair) in enumerate(entries):
            stem = f"episode_{index:06d}"
            video, count = write_clip(pair, source, media / f"{stem}.parquet", schema)
            shutil.copyfile(video.path, media / f"{stem}.mp4")
            prompt = PROMPT.format(task=pair["instruction"])
            text_path = prompts.setdefault(prompt, f"text_embeds/prompt_{len(prompts):05d}.pt")
            records.append({
                "episode_id": pair["episode_id"], "task_name": pair["task_id"],
                "video_path": f"{stem}.mp4", "parquet_path": f"{stem}.parquet",
                "fps": 25, "trim_start": 0, "trim_end": count,
                "video_trim_end": len(video.times),
                "training_prompt": prompt, "text_embedding_path": text_path,
            })
        with (stage / "train.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        write_json(stage / "prompts.json", prompts)
        write_json(stage / "dataset_stats.json", normalization)
    return len(records)
