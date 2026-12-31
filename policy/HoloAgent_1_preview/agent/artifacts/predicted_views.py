"""Stage and publish raw HWM prediction frames."""

from collections.abc import Mapping
from pathlib import Path
import shutil
from uuid import UUID, uuid4

import numpy as np
from PIL import Image

from .previews import labeled_preview
from .annotations import is_chunk_name


def save_prediction(root: Path, video: np.ndarray, times: list[float], control_hz: float) -> dict:
    if (video.dtype != np.uint8 or video.ndim != 4 or video.shape[-1] != 3
            or len(video) != len(times) or not len(times) or times[0] != 0
            or not np.isfinite(times).all() or not (np.diff(times) > 0).all()):
        raise ValueError("Expected timestamped RGB uint8 prediction frames")
    capture_id = uuid4().hex
    directory = root / capture_id
    directory.mkdir(parents=True)
    for index, frame in enumerate(video):
        Image.fromarray(frame).save(directory / f"{index:03}.png")
    return {"capture_id": capture_id, "frame_times_seconds": times, "control_hz": control_hz}


def reserve_chunk(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    index = 1 + max((int(path.name[6:]) for path in destination.iterdir() if is_chunk_name(path.name)), default=-1)
    while True:
        target = destination / f"chunk_{index:04d}"
        try:
            target.mkdir()
            return target
        except FileExistsError:
            index += 1


def publish_prediction(staging: Path, target: Path, capture_id: str, labels: Mapping[str, str]) -> None:
    name = UUID(hex=capture_id).hex
    for source in (staging / name).iterdir():
        if not labels:
            shutil.copyfile(source, target / source.name)
        else:
            with Image.open(source) as image:
                labeled_preview(image, labels, sidebar=True).save(target / source.name)
