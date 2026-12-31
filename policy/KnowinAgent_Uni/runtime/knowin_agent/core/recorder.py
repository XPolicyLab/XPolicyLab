"""Host-side JSONL trace and artifact recorder with strict private-audit separation."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Optional

import numpy as np
from PIL import Image


def json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class RunRecorder:
    """Writes episode traces, images, and host-private audit records."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir = self.run_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.private_dir = self.run_dir / "private"
        self.private_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._tool_calls_path = self.run_dir / "tool_calls.jsonl"
        self._ar_telemetry_path = self.run_dir / "ar_telemetry.jsonl"
        self._private_audit_path = self.private_dir / "audit.jsonl"
        self._private_skills_path = self.private_dir / "episode_skills_trace.jsonl"

    def write_json(self, relative_name: str, data: Any) -> Path:
        path = self.run_dir / relative_name
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(json_safe(data), ensure_ascii=False, indent=2) + "\n"
        with self._lock:
            path.write_text(payload, encoding="utf-8")
        return path

    def append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        row = {"ts": round(time.time(), 4), **record}
        line = json.dumps(json_safe(row), ensure_ascii=False) + "\n"
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def record_tool_call(
        self,
        *,
        role: str,
        tool: str,
        arguments: dict[str, Any],
        result: Any,
        ok: bool,
        elapsed_s: float,
        tick_before: Optional[int] = None,
        tick_after: Optional[int] = None,
        obs_id: Optional[str] = None,
    ) -> None:
        self.append_jsonl(
            self._tool_calls_path,
            {
                "role": role,
                "tool": tool,
                "arguments": arguments,
                "result": result,
                "ok": bool(ok),
                "elapsed_s": round(float(elapsed_s), 4),
                "tick_before": tick_before,
                "tick_after": tick_after,
                "obs_id": obs_id,
            },
        )

    def record_private_audit(self, event: str, **fields: Any) -> None:
        self.append_jsonl(self._private_audit_path, {"event": event, **fields})

    def record_ar_tick(self, record: dict[str, Any]) -> None:
        """Persist per-tick proprioceptive & SceneLedger AR telemetry (zero privileged/oracle fields)."""
        self.append_jsonl(self._ar_telemetry_path, record)

    def record_episode_skill(self, record: dict[str, Any]) -> None:
        """Always persist full dynamically synthesized skill source in host-private audit storage."""
        self.append_jsonl(self._private_skills_path, record)

    def save_image(self, filename: str, rgb: np.ndarray, *, quality: int = 90) -> Path:
        path = self.images_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        img.save(path, format="JPEG", quality=quality)
        return path

    def save_pil(self, filename: str, image: Image.Image, *, quality: int = 90) -> Path:
        path = self.images_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(path, format="JPEG", quality=quality)
        return path
