"""Read Astribot Canonical55 tensors without reapplying tool-axis conversions."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..geometry import matrix_row, transform
from .common import Episode, instruction_at, read_json, single_segment, timed_segments, video_frames


@lru_cache(maxsize=4)
def _state(path):
    import torch

    data = torch.load(path / "state.pt", weights_only=True, map_location="cpu")
    states = np.asarray(data["__canonical55__"], dtype=np.float32)
    valid = np.asarray(data["__canonical55_mask__"], dtype=bool)
    if states.ndim != 2 or states.shape[1] != 55 or valid.shape != states.shape:
        raise ValueError(f"{path}: Canonical55 state and mask must have shape [T,55]")
    return states, valid


@lru_cache(maxsize=4)
def _head_camera(path):
    import torch

    data = torch.load(path / "camera.pt", weights_only=True, map_location="cpu")
    meta = read_json(path / "meta.json")
    calibration = meta.get("resolved_config", {}).get("camera_calibration", {})
    optical = calibration.get("optical_from_body")
    extrinsic = np.asarray(data["cam_high"]["extrinsic"], dtype=np.float64)
    output_frame = calibration.get("output_frame") or ""
    if optical is not None and "optical" not in output_frame.lower():
        return extrinsic @ np.linalg.inv(transform(optical))
    return extrinsic


def open_episode(path, recipe, source):
    path = Path(path)
    states, valid = _state(path)
    extrinsics = _head_camera(path)
    meta = read_json(path / "meta.json")
    annotations = meta.get("instructions", meta)
    levels = source.get("caption_levels", recipe.get("mbdf_caption_levels", ["coarse_en", "medium_en", "fine_en"]))
    override = source.get("instruction")
    if not any(level in annotations for level in levels) and (path / "instructions.json").is_file():
        annotations = read_json(path / "instructions.json")
    segments = timed_segments(annotations, levels, len(states), override=override)
    if not segments and override:
        segments = single_segment(override, len(states))
    if not segments:
        raise ValueError(f"{path}: no timed captions in {levels}")
    fps = meta.get("fps", 30)

    def frames(name, indices):
        return video_frames(path / "raw_video" / f"{name}.mp4", indices, fps=fps)

    def camera(index):
        return matrix_row(extrinsics, index)

    def caption(row):
        return override or instruction_at(annotations, row, levels)

    return Episode(states, valid, states, valid, frames, caption, camera, segments, path.parent.name, fps)
