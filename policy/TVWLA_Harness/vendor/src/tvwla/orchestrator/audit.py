"""Structured JSONL audit logger recording node timings, retries, and ORL updates."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from tvwla.schemas.state import HarnessState


class AuditLogger:
    """Append-only JSONL logger for orchestration trajectories and learning metrics."""

    def __init__(self, log_path: Optional[str | Path] = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def on_node(self, node_name: str, elapsed_ms: float, state: HarnessState) -> None:
        if self.log_path is None:
            return
        record = {
            "ts": round(time.time(), 4),
            "task_id": state.task_id,
            "node": node_name,
            "elapsed_ms": round(elapsed_ms, 3),
            "status": state.execution_status,
            "retry_count": state.retry_count,
            "active_skill": (state.active_skill or {}).get("skill_name"),
            "calib_residual_mm": round(state.calib_residual_mm, 3),
            "orl_buffered": state.orl_episodes_buffered,
            "failure_reason": state.failure_reason,
            "active_object": state.active_object_id,
            "active_subgoal": state.active_subgoal_id,
            "verify": state.last_verify.outcome if state.last_verify is not None else None,
            "progress": round(state.memory.progress(), 3),
            "run_mode": state.run_mode,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
