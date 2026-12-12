"""Decode video frame IDs and retain presentation timestamps when cutting a clip."""

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Evidence:
    frame: int
    time_s: float
    jpeg: bytes


def media_command(*command: str) -> bytes:
    if command[0] == "ffmpeg" and not shutil.which("ffmpeg"):
        from imageio_ffmpeg import get_ffmpeg_exe

        command = (get_ffmpeg_exe(), *command[1:])
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"{command[0]}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


@dataclass(frozen=True)
class Video:
    path: Path
    times: tuple[Fraction, ...]
    size: tuple[int, int]

    @classmethod
    def read(cls, path: Path) -> "Video":
        if not shutil.which("ffprobe"):
            import av

            with av.open(str(path)) as source:
                stream = source.streams.video[0]
                times = [frame.pts * frame.time_base for frame in source.decode(stream)]
                return cls.from_times(path, times, (stream.width, stream.height))
        metadata = json.loads(media_command(
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
            "-show_streams", "-show_entries", "stream=time_base,width,height:frame=best_effort_timestamp",
            "-of", "json", str(path),
        ))
        if not metadata.get("streams"):
            raise ValueError(f"No video stream in {path}")
        stream = metadata["streams"][0]
        clock = Fraction(stream["time_base"])
        times = [int(frame["best_effort_timestamp"]) * clock for frame in metadata.get("frames", [])]
        return cls.from_times(path, times, (stream["width"], stream["height"]))

    @classmethod
    def from_times(cls, path, times, size):
        if len(times) < 2 or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError(f"Expected at least two frames with increasing timestamps in {path}")
        return cls(path, tuple(t - times[0] for t in times), size)

    def check_fps(self, fps: int) -> None:
        if any(abs(time - Fraction(i, fps)) > Fraction(1, 90000) for i, time in enumerate(self.times)):
            raise ValueError(f"{self.path}: presentation timestamps do not match declared fps={fps}")

    def sample(self, limit: int, window: tuple[int, int] | None = None) -> list[Evidence]:
        return self.frames(self.sample_indices(limit, window))

    def sample_indices(self, limit: int, window: tuple[int, int] | None = None) -> list[int]:
        first, last = window if window is not None else (0, len(self.times) - 1)
        size = min(limit, last - first + 1)
        return [first + round(i * (last - first) / (size - 1)) for i in range(size)]

    def frames(self, indices: list[int]) -> list[Evidence]:
        if (len(indices) < 2 or any(type(i) is not int for i in indices)
                or indices != sorted(set(indices)) or not 0 <= indices[0] < indices[-1] < len(self.times)):
            raise ValueError(f"Expected increasing source frame IDs within {self.path}")
        expression = "+".join(f"eq(n\\,{i})" for i in indices)
        with TemporaryDirectory(prefix="logic-frames-") as scratch:
            folder = Path(scratch)
            media_command(
                "ffmpeg", "-v", "error", "-nostdin", "-i", str(self.path), "-map", "0:v:0",
                "-vf", f"select={expression},scale=768:768:force_original_aspect_ratio=decrease",
                "-fps_mode", "passthrough", "-q:v", "3", str(folder / "%06d.jpg"),
            )
            files = sorted(folder.glob("*.jpg"))
            if len(files) != len(indices):
                raise ValueError(f"Could not reproduce the sampled frames in {self.path}")
            return [Evidence(i, float(self.times[i]), file.read_bytes())
                    for i, file in zip(indices, files)]

    def cut(self, first: int, last: int, output: Path) -> "Video":
        """Encode source frames [first, last] with a zero-based clock."""
        media_command(
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(self.path), "-map", "0:v:0",
            "-vf", f"select=between(n\\,{first}\\,{last}),setpts=PTS-STARTPTS,pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-fps_mode", "passthrough", "-enc_time_base", "1:90000", "-video_track_timescale", "90000",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        )
        clip = Video.read(output)
        expected = self.times[first:last + 1]
        if len(clip.times) != len(expected) or any(
            abs(actual - (before - expected[0])) > Fraction(1, 90000)
            for actual, before in zip(clip.times, expected)
        ):
            raise ValueError("Encoded frames do not match the selected source timestamps")
        return clip
