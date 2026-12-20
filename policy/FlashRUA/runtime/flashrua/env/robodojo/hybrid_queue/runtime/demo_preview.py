"""Optional Official Public RoboDojo RGB Preview-Video Inspector.

Strictly compliant with RoboDojo Agent Track Rules:
- Disabled by default (returns None unless explicit ``demo_dir`` is configured).
- NEVER loads demo videos for the 8 Open tasks (generalization-only rule).
- Strictly accepts ONLY ``.mp4`` files inside ``<demo_dir>/<task>/arx_x5/preview_video/``
  sourced from the official public ``RoboDojo-Benchmark/RoboDojo`` preview videos
  (rejects symlinks and any trajectory/state files such as .parquet/.h5/.npz/.pt/.pkl).
- Operates purely on RGB frames (zero trajectories, zero actions, zero simulator states).
"""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

OPEN_TASKS: frozenset[str] = frozenset(
    {
        "align_blocks",
        "general_pickup",
        "solve_equation",
        "stack_blocks_by_language",
        "classify_objects_by_language",
        "pick_from_conveyor_by_image",
        "store_tools_in_toolbox",
        "pour_by_language",
    }
)

_FORBIDDEN_SUFFIXES: frozenset[str] = frozenset(
    {".parquet", ".h5", ".hdf5", ".npz", ".npy", ".pt", ".pth", ".pkl", ".pickle"}
)


def _list_preview_videos(demo_dir: str | Path | None, task_name: str) -> list[Path]:
    if not demo_dir or not task_name:
        return []
    t_clean = str(task_name).strip()
    if t_clean in OPEN_TASKS:
        return []
    root = Path(demo_dir)
    vid_dir = root / t_clean / "arx_x5" / "preview_video"
    if not vid_dir.is_dir() or vid_dir.is_symlink():
        return []
    out: list[Path] = []
    for p in sorted(vid_dir.iterdir()):
        if p.is_symlink():
            continue
        if p.suffix.lower() in _FORBIDDEN_SUFFIXES:
            continue
        if p.is_file() and p.suffix.lower() == ".mp4":
            out.append(p)
    return out


def _read_video_frames(video_path: Path) -> list[np.ndarray]:
    """Decode RGB frames from an MP4 video via OpenCV (or imageio/ffmpeg fallback)."""
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        frames: list[np.ndarray] = []
        if cap.isOpened():
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if frames:
            return frames
    except Exception:
        pass
    try:
        import imageio.v3 as iio  # type: ignore

        arr = iio.imread(str(video_path))
        if isinstance(arr, np.ndarray) and arr.ndim == 4:
            return [np.ascontiguousarray(arr[i, :, :, :3], dtype=np.uint8) for i in range(arr.shape[0])]
    except Exception:
        pass
    return []


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _compose_demo_grid(
    frames: Sequence[tuple[int, np.ndarray]],
    *,
    title_prefix: str = "DEMO",
    tile_size: tuple[int, int] = (360, 270),
) -> bytes | None:
    if not frames:
        return None
    n = len(frames)
    cols = 4 if n >= 7 else (3 if n >= 5 else (2 if n >= 2 else 1))
    rows = (n + cols - 1) // cols
    tw, th = tile_size
    hdr_h = 22
    pad = 4
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hdr_h) + (rows + 1) * pad), (12, 16, 22))
    draw = ImageDraw.Draw(canvas)
    for i, (pct, rgb) in enumerate(frames):
        r, c = i // cols, i % cols
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + hdr_h + pad)
        im = Image.fromarray(np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)
        canvas.paste(im, (x0, y0 + hdr_h))
        draw.rectangle([(x0, y0), (x0 + tw - 1, y0 + hdr_h - 1)], fill=(22, 28, 38))
        draw.text((x0 + 6, y0 + 4), f"{title_prefix} t={pct}%", fill=(110, 235, 255))
        draw.rectangle([(x0, y0), (x0 + tw - 1, y0 + hdr_h + th - 1)], outline=(60, 74, 96), width=1)
    return _encode_png(np.asarray(canvas, dtype=np.uint8))


class DemoPreviewStore:
    """Episode-local reader for official RoboDojo RGB preview videos (34 standard tasks only)."""

    def __init__(self, demo_dir: str | Path | None, task_name: str) -> None:
        self.demo_dir = Path(demo_dir) if demo_dir else None
        self.task_name = str(task_name).strip()
        self.videos: list[Path] = _list_preview_videos(self.demo_dir, self.task_name)
        self._cache: dict[int, list[np.ndarray]] = {}

    @property
    def available(self) -> bool:
        return len(self.videos) > 0

    def _frames(self, episode_idx: int = 0) -> list[np.ndarray]:
        if not self.videos:
            return []
        idx = max(0, min(len(self.videos) - 1, int(episode_idx)))
        if idx not in self._cache:
            self._cache[idx] = _read_video_frames(self.videos[idx])
        return self._cache[idx]

    def inspect_timeline(
        self,
        *,
        episode_idx: int = 0,
        start_pct: float = 0.0,
        end_pct: float = 100.0,
        num_frames: int = 8,
    ) -> tuple[Optional[bytes], str]:
        frames = self._frames(episode_idx)
        if not frames:
            return None, f"no official preview video available for {self.task_name}"
        n = len(frames)
        s_pct = max(0.0, min(100.0, float(start_pct)))
        e_pct = max(s_pct, min(100.0, float(end_pct)))
        k = max(2, min(8, int(num_frames)))
        chosen: list[tuple[int, np.ndarray]] = []
        for i in range(k):
            frac = s_pct + (e_pct - s_pct) * (i / float(max(1, k - 1)))
            fi = max(0, min(n - 1, int(round(frac * (n - 1) / 100.0))))
            chosen.append((int(round(frac)), frames[fi]))
        png = _compose_demo_grid(chosen, title_prefix=f"DEMO ep{episode_idx}")
        return png, f"official preview video ep{episode_idx} ({n} frames), sampled {k} RGB frames [{s_pct:.0f}%..{e_pct:.0f}%]"

    def goal_frame_rgb(self, episode_idx: int = 0) -> Optional[np.ndarray]:
        frames = self._frames(episode_idx)
        if not frames:
            return None
        return frames[-1]

    def goal_frame_png(self, episode_idx: int = 0) -> Optional[bytes]:
        rgb = self.goal_frame_rgb(episode_idx)
        if rgb is None:
            return None
        return _encode_png(rgb)

    def compare_with_live(self, live_head_rgb: np.ndarray, *, episode_idx: int = 0) -> Optional[bytes]:
        goal_rgb = self.goal_frame_rgb(episode_idx)
        if goal_rgb is None or live_head_rgb is None:
            return None
        tw, th = 480, 360
        hdr_h = 24
        pad = 6
        canvas = Image.new("RGB", (2 * tw + 3 * pad, th + hdr_h + 2 * pad), (10, 12, 16))
        draw = ImageDraw.Draw(canvas)
        for i, (arr, title, col) in enumerate(
            [
                (live_head_rgb, "LIVE CURRENT STATE", (255, 235, 110)),
                (goal_rgb, f"OFFICIAL DEMO GOAL (ep{episode_idx} t=100%)", (110, 235, 255)),
            ]
        ):
            x0 = pad + i * (tw + pad)
            y0 = pad
            im = Image.fromarray(np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(im, (x0, y0 + hdr_h))
            draw.rectangle([(x0, y0), (x0 + tw - 1, y0 + hdr_h - 1)], fill=(20, 26, 36))
            draw.text((x0 + 8, y0 + 5), title, fill=col)
        return _encode_png(np.asarray(canvas, dtype=np.uint8))
