"""Clip source-frame intervals and their aligned transitions."""

import csv
import math
from pathlib import Path

from .schema import write_json
from .video import Video


def read_transitions(path: Path, columns: list[str], expected: range) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not {"frame", *columns} <= set(header):
            raise ValueError(f"{path}: expected frame and all declared columns")
        rows = list(reader)
    if [int(row["frame"]) for row in rows] != list(expected):
        raise ValueError(f"{path}: expected one row per consecutive source transition")
    for row in rows:
        if not all(math.isfinite(float(row[key])) for key in columns):
            raise ValueError(f"{path}: invalid action or state value at source frame {row['frame']}")
    return rows


def export_clip(video: Video, episode: dict, span: tuple[int, int], folder: Path) -> dict:
    first, last = span
    fps = episode["fps"]
    video.check_fps(fps)
    action_columns = episode["action_columns"]
    state_columns = episode.get("state_columns", [])
    columns = action_columns + state_columns
    rows = read_transitions(episode["actions"], columns, range(len(video.times) - 1))
    clip = video.cut(first, last, folder / "selected.mp4")
    with (folder / "actions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame", "clip_frame", *columns])
        writer.writeheader()
        for j, row in enumerate(rows[first:last]):
            writer.writerow({"clip_frame": j, **{key: row[key] for key in ["frame", *columns]}})
    write_json(folder / "frames.json", [
        {"clip_frame": j, "source_frame": i, "source_time_s": float(video.times[i]),
         "clip_time_s": float(clip.times[j])}
        for j, i in enumerate(range(first, last + 1))
    ])
    return {
        "first_frame": first, "last_frame": last, "action_count": last - first,
        "fps": fps, "action_columns": action_columns, "state_columns": state_columns,
    }
