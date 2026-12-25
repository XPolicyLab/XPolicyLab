"""Bounded-memory multi-camera frame recorder for optional diagnostic MP4 export."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import shutil
import subprocess
from typing import Optional

import numpy as np

from knowin_agent.backends.base import Observation


class FrameRecorder:
    """Stores strided RGB frames in a bounded ring buffer to prevent RAM growth on long episodes."""

    def __init__(self, stride: int = 2, max_frames: int = 1200) -> None:
        self.stride = max(1, int(stride))
        self.max_frames = max(1, int(max_frames))
        self._count = 0
        self.frames: dict[str, deque[np.ndarray]] = {}

    def __call__(self, obs: Observation) -> None:
        if self._count % self.stride == 0:
            for name, frame in obs.cameras.items():
                buf = self.frames.setdefault(name, deque(maxlen=self.max_frames))
                buf.append(frame.rgb.copy())
        self._count += 1

    def write(self, out_dir: Path, fps: float = 25.0) -> list[Path]:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not self.frames:
            return []
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        eff_fps = max(1.0, float(fps) / self.stride)
        for cam, buf in self.frames.items():
            if not buf:
                continue
            h, w = buf[0].shape[:2]
            out_path = out_dir / f"{cam}.mp4"
            cmd = [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                f"{eff_fps:.2f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                assert proc.stdin is not None
                for frame in buf:
                    proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
                proc.stdin.close()
                if proc.wait(timeout=60) == 0:
                    written.append(out_path)
            except Exception:
                proc.kill()
                proc.wait()
        return written
