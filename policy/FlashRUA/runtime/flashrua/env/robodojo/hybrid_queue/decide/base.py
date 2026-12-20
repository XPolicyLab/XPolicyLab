"""Bounded typed Decider contract with operational robotics verdicts.

Verdicts:
  needs_replan: KEEP | REPLAN | UNKNOWN
  step_done:    COMPLETE | INCOMPLETE | UNKNOWN
  risk:         PASS | HOLD | REJECT
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from ..types import Frame, ProprioState, SceneSnapshot


@dataclass(frozen=True)
class DecisionResult:
    kind: str  # "needs_replan" | "step_done" | "risk"
    verdict: str  # KEEP/REPLAN/UNKNOWN | COMPLETE/INCOMPLETE/UNKNOWN | PASS/HOLD/REJECT
    reason: str = ""
    latency_ms: float = 0.0
    backend: str = ""
    epoch: int = 0
    frame_seq: int = 0


class Decider(Protocol):
    name: str

    async def needs_replan(
        self,
        *,
        task: str,
        plan_lines: Sequence[str],
        frame: Frame,
        proprio: ProprioState | None,
        epoch: int,
    ) -> DecisionResult: ...

    async def step_done(
        self,
        *,
        task: str,
        summary: str,
        frame: Frame,
        scene: SceneSnapshot,
        epoch: int,
    ) -> DecisionResult: ...

    async def risk(
        self,
        *,
        task: str,
        command_raw: str,
        frame: Frame,
        scene: SceneSnapshot,
        proprio: ProprioState | None,
        epoch: int,
    ) -> DecisionResult: ...
