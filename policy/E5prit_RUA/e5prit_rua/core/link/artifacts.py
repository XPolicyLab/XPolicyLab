"""Episode workspace provisioning and synchronized JSONL/JPEG telemetry output."""

from __future__ import annotations

import json
import pathlib
import shutil
import threading
import time
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image as PilImage

_CALLS_FILENAME = "tool_calls.jsonl"
_AUDIT_FILENAME = "audit.jsonl"
_SKILLS_FILENAME = "episode_skills_trace.jsonl"
_IMG_FOLDER = "images"
_PRIV_FOLDER = "private"
_SCRATCH_FOLDER = "scratch"
_INSTRUCTION_FILENAME = "instruction.md"


def _mkdir_quiet(folder: pathlib.Path) -> pathlib.Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _coerce_dict(mapping: dict[Any, Any]) -> dict[str, Any]:
    return {str(k): to_json_value(v) for k, v in mapping.items()}


def _coerce_items(seq: list[Any] | tuple[Any, ...]) -> list[Any]:
    return [to_json_value(item) for item in seq]


def _coerce_array(arr: np.ndarray) -> Any:
    return arr.tolist()


def _coerce_scalar(val: np.floating[Any] | np.integer[Any]) -> Any:
    return val.item()


def _identity(val: Any) -> Any:
    return val


_JSON_DISPATCH: tuple[tuple[Any, Callable[[Any], Any]], ...] = (
    (np.ndarray, _coerce_array),
    ((np.floating, np.integer), _coerce_scalar),
    (np.bool_, bool),
    (pathlib.Path, str),
    (dict, _coerce_dict),
    ((list, tuple), _coerce_items),
    ((str, int, float, bool), _identity),
)


def to_json_value(value: Any) -> Any:
    """Recursively transform NumPy scalars, arrays, and paths into JSON primitives."""
    if value is None:
        return None
    for type_spec, adapter in _JSON_DISPATCH:
        if isinstance(value, type_spec):
            return adapter(value)
    return str(value)


def _format_json(obj: Any, *, indent: Optional[int] = None) -> str:
    return json.dumps(to_json_value(obj), ensure_ascii=False, indent=indent) + "\n"


def _write_jpeg(target: pathlib.Path, frame: PilImage.Image, quality: int) -> pathlib.Path:
    _mkdir_quiet(target.parent)
    frame.save(target, format="JPEG", quality=quality)
    return target


def _make_call_payload(
    role: str, tool: str, arguments: dict[str, Any], result: Any,
    ok: bool, elapsed_s: float, tick_before: Optional[int],
    tick_after: Optional[int], obs_id: Optional[str],
) -> dict[str, Any]:
    return dict(
        role=role, tool=tool, arguments=arguments, result=result, ok=bool(ok),
        elapsed_s=round(float(elapsed_s), 4), tick_before=tick_before,
        tick_after=tick_after, obs_id=obs_id,
    )


class ScratchSpace:
    """Per-run mounted folder containing instruction.md and writable scratch/."""

    def __init__(self, root: pathlib.Path, *, detailed_instruction: str) -> None:
        self.root = pathlib.Path(root)
        _mkdir_quiet(self.root / _SCRATCH_FOLDER)
        body = (detailed_instruction or "").strip()
        # Expose strictly the task instruction text inside the mounted workspace.
        (self.root / _INSTRUCTION_FILENAME).write_text(f"{body}\n", encoding="utf-8")

    def cleanup(self) -> None:
        if not self.root.exists():
            return
        shutil.rmtree(self.root, ignore_errors=True)


class TelemetryLogger:
    """Lock-protected writer for public call logs, images, and host audit traces."""

    def __init__(self, run_dir: pathlib.Path) -> None:
        base = pathlib.Path(run_dir)
        self.run_dir = _mkdir_quiet(base)
        self.images_dir = _mkdir_quiet(base / _IMG_FOLDER)
        self.private_dir = _mkdir_quiet(base / _PRIV_FOLDER)
        self._guard = threading.Lock()
        self._lock = self._guard
        self._calls_file = base / _CALLS_FILENAME
        self._audit_file = self.private_dir / _AUDIT_FILENAME
        self._skills_file = self.private_dir / _SKILLS_FILENAME

    def save_pil(self, filename: str, image: PilImage.Image, *, quality: int = 90) -> pathlib.Path:
        return _write_jpeg(self.images_dir / filename, image.convert("RGB"), quality)

    def save_image(self, filename: str, rgb: np.ndarray, *, quality: int = 90) -> pathlib.Path:
        rgb_img = PilImage.fromarray(np.asarray(rgb, dtype=np.uint8))
        return _write_jpeg(self.images_dir / filename, rgb_img, quality)

    def record_episode_skill(self, record: dict[str, Any]) -> None:
        """Persist synthesized helper code under the host-only trace log."""
        self.append_jsonl(self._skills_file, record)

    def record_private_audit(self, event: str, **fields: Any) -> None:
        row = dict(event=event, **fields)
        self.append_jsonl(self._audit_file, row)

    def record_tool_call(
        self, *, role: str, tool: str, arguments: dict[str, Any], result: Any,
        ok: bool, elapsed_s: float, tick_before: Optional[int] = None,
        tick_after: Optional[int] = None, obs_id: Optional[str] = None,
    ) -> None:
        row = _make_call_payload(role, tool, arguments, result, ok, elapsed_s, tick_before, tick_after, obs_id)
        self.append_jsonl(self._calls_file, row)

    def append_jsonl(self, path: pathlib.Path, record: dict[str, Any]) -> None:
        line = _format_json(dict(ts=round(time.time(), 4), **record))
        with self._guard:
            _mkdir_quiet(path.parent)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def write_json(self, relative_name: str, data: Any) -> pathlib.Path:
        out_path = self.run_dir / relative_name
        _mkdir_quiet(out_path.parent)
        content = _format_json(data, indent=2)
        with self._guard:
            out_path.write_text(content, encoding="utf-8")
        return out_path
