"""Read v2.1 episode and v3 shared Parquet/MP4 layouts directly."""

from functools import lru_cache
from io import BytesIO
from itertools import groupby
from pathlib import Path

import numpy as np

from ..profiles import ARX_JOINT, ASTRIBOT, ASTRI_JOINT, ROBO, packed_joints
from . import mbdf
from .common import Episode, read_json, single_segment, video_frames


def _parquet(path, **kwargs):
    import pyarrow.parquet as pq

    return pq.read_table(path, **kwargs)


@lru_cache(maxsize=8)
def info(root):
    return read_json(root / "meta/info.json")


def _jsonl(path):
    import json

    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@lru_cache(maxsize=4)
def episodes(root):
    version = info(root)["codebase_version"].lstrip("v")
    if version == "2.1":
        rows = _jsonl(root / "meta/episodes.jsonl")
    elif version == "3.0":
        rows = [row for path in sorted((root / "meta/episodes").glob("*/*.parquet"))
                for row in _parquet(path).to_pylist()]
    else:
        raise ValueError(f"Unsupported LeRobot version {version}")
    return {row["episode_index"]: row for row in rows}


@lru_cache(maxsize=8)
def _captions(root, level):
    if info(root)["codebase_version"].lstrip("v") == "2.1":
        return {row["task_index"]: row["task"] for row in _jsonl(root / "meta/tasks.jsonl")}
    name, column, index = dict(
        coarse=("tasks", "task", "task_index"), medium=("medium", "medium", "medium_index"),
        fine=("subtasks", "subtask", "subtask_index"),
    )[level]
    file = root / "meta" / f"{name}.parquet"
    if not file.is_file():
        file = root / "meta/chunk_000" / f"{name}.parquet"
    table = _parquet(file)
    names = table.column_names
    # Pandas can store the task text as the index in official v3 exports.
    key = index if index in names else "__index_level_0__"
    value = column if column in names else "__index_level_0__"
    return dict(zip(table[key].to_pylist(), table[value].to_pylist(), strict=True))


def _path(root, kind, episode, *, video_key=None):
    metadata = info(root)
    index = episode["episode_index"]
    key = f"videos/{video_key}" if video_key else "data"
    chunk = episode.get(f"{key}/chunk_index", index // metadata.get("chunks_size", 1000))
    return root / metadata[f"{kind}_path"].format(
        episode_chunk=chunk, chunk_index=chunk, episode_index=index,
        file_index=episode.get(f"{key}/file_index", index), video_key=video_key,
    )


def _image(cell, root):
    import av

    content = cell["bytes"]
    path = root / cell["path"] if content is None else BytesIO(content)
    with av.open(path if content is not None else str(path)) as container:
        return next(container.decode(video=0)).to_ndarray(format="rgb24")


def open_episode(root, recipe, source, index):
    root = Path(root)
    metadata = info(root)
    episode = episodes(root)[index]
    data = _path(root, "data", episode)
    table = _parquet(data, filters=[("episode_index", "=", index)])
    table = table.sort_by("frame_index")
    if table.num_rows != episode["length"] or table["frame_index"].to_pylist() != list(range(table.num_rows)):
        raise ValueError(f"{data}: unexpected frame rows for episode {index}")
    embodiment = recipe["embodiment"]
    slots = {ROBO: ARX_JOINT, ASTRIBOT: ASTRI_JOINT}.get(embodiment, source.get("joint_slots"))
    if slots is None:
        raise ValueError("This LeRobot layout needs explicit joint_slots, or pose-bearing HDF5 for RoboTwin")
    state, state_valid = packed_joints(table["observation.state"].to_pylist(), slots)
    action, action_valid = (state, state_valid)
    if recipe.get("label_source", "state") == "action":
        action, action_valid = packed_joints(table["action"].to_pylist(), slots)
    extrinsics = None
    if embodiment == ASTRIBOT and source.get("mbdf_root"):
        pair = Path(source["mbdf_root"]) / episode["ario_task_name"] / episode["ario_episode_name"]
        canonical, valid = mbdf._state(pair)
        extrinsics = mbdf._head_camera(pair)
        if len(canonical) != len(state):
            raise ValueError(f"{pair}: paired episode is not frame-aligned")
        for start in (7, 24, 41):
            eef = slice(start, start+9)
            state[:, eef], state_valid[:, eef] = canonical[:, eef], valid[:, eef]

    def frames(name, rows):
        feature = source.get("camera_keys", {}).get(name, f"observation.images.{name}")
        if feature not in metadata["features"] and name == "cam_high":
            feature = "observation.images.cam_head"
        if metadata["features"][feature]["dtype"] == "image":
            return np.stack([_image(table[feature][int(row)].as_py(), root) for row in rows])
        offset = episode.get(f"videos/{feature}/from_timestamp", 0.0)
        return video_frames(_path(root, "video", episode, video_key=feature), rows,
                            fps=metadata["fps"], offset=offset)

    columns = {"coarse": "task_index", "medium": "task_index_medium", "fine": "subtask_index"}
    levels = source.get("caption_levels", recipe.get("lerobot_caption_levels", ["coarse"]))
    labels = {level: table[columns[level]].to_pylist() for level in levels if columns[level] in table.column_names}
    fine_valid = table["subtask_is_valid"].to_pylist() if "subtask_is_valid" in table.column_names else None
    override = source.get("instruction")
    selected = [next(((level, labels[level][row]) for level in levels if level in labels
                      and labels[level][row] is not None and labels[level][row] >= 0
                      and (level != "fine" or fine_valid is None or fine_valid[row])), None)
                for row in range(len(state))]

    def caption(row):
        if override:
            return override
        level, label = selected[row]
        return _captions(root, level)[label]

    segments = []
    for key, rows in groupby(range(len(state)), key=selected.__getitem__):
        if key is not None:
            start = next(rows)
            segments.append(dict(start=start, end=max(rows, default=start), instruction=caption(start)))
    if not segments and override:
        segments = single_segment(override, len(state))
    if not segments:
        raise ValueError(f"{data}: no selected caption for episode {index}")

    return Episode(state, state_valid, action, action_valid, frames, caption,
                   lambda row: None if extrinsics is None else extrinsics[row],
                   tuple(segments), episode.get("ario_task_name"), metadata["fps"])
