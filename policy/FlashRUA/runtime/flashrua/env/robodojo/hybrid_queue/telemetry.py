"""Structured JSONL telemetry for Six-Clock & episode event auditing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .clock import SessionClock


class Telemetry:
    """Append-only JSONL event logger."""

    def __init__(self, path: str | Path, clock: SessionClock) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self._fp = self.path.open("a", encoding="utf-8")

    def event(self, kind: str, **fields: Any) -> None:
        rec = {"t": round(self.clock.now(), 4), "type": kind, **fields}
        self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()
