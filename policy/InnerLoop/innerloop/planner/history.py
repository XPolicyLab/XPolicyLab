# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/harness/history.py.
# Changes: a codex round is a fresh thread, so the window selects round summaries (what was planned, submitted
# and executed) instead of raw messages; the selection rule is Q0's: always the first round, completed rounds
# accumulate to ten, then the window shrinks to the latest five before the next round is added. The planner's
# latest memory is shown every round.
"""Round summaries and the planner's memory across the rounds of one episode."""

from __future__ import annotations

import copy
import hashlib
import json
import math

from ..base.protocol import MEMORY_MAX_CHARACTERS, MEMORY_TARGET_TOKENS

REBUILD_AT_ROUNDS = 10
RECENT_ROUNDS = 5


def memory_metrics(value: str) -> dict:
    """A diagnostic heuristic, not a tokenizer."""
    ascii_count = sum(ord(c) < 128 for c in value)
    estimate = math.ceil(ascii_count / 4 + (len(value) - ascii_count) * 1.5)
    return {"characters": len(value), "estimated_tokens": estimate, "target_tokens": MEMORY_TARGET_TOKENS,
            "estimated_over_target": estimate > MEMORY_TARGET_TOKENS}


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compact_group(group: dict) -> dict:
    """A submitted group without nulls, coordinates rounded to the millimetre."""
    def rounded(v):
        if isinstance(v, float):
            return round(v, 4)
        if isinstance(v, list):
            return [rounded(x) for x in v]
        if isinstance(v, dict):
            return {k: rounded(x) for k, x in v.items() if x is not None}
        return v
    return rounded({k: v for k, v in group.items() if v is not None})


def compact_feedback(feedback: dict | None) -> dict | None:
    if not feedback:
        return None
    keep = ("status", "reason", "failure_phase", "phase", "executed_steps", "arrival", "gripper_events", "checkpoint",
            "collision", "contact", "lost", "grasp_missed")
    out = {k: copy.deepcopy(feedback[k]) for k in keep if k in feedback and feedback[k] not in (None, [], {})}
    for arm, value in (out.get("arrival") or {}).items():
        out["arrival"][arm] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in value.items()
                               if k in ("position_error_mm", "orientation_error_deg")}
    if "gripper_events" in out:
        out["gripper_events"] = [{k: e.get(k) for k in ("arm", "when", "commanded_gap_mm", "result") if e.get(k) is not None}
                                 for e in out["gripper_events"]]
    return out


class RoundHistory:
    def __init__(self):
        self.rounds: list[dict] = []  # one summary per completed or current round, in order
        self.selected: list[int] = []
        self.latest_memory: dict | None = None
        self.last_window_change: dict | None = None

    @property
    def round_id(self) -> int:
        return len(self.rounds)

    def begin_round(self, observation_id: str) -> list[int]:
        """Open round n and return the completed rounds whose summaries it shows."""
        n = self.round_id + 1
        completed = [r for r in self.selected if r > 1]
        rebuild = len(completed) >= REBUILD_AT_ROUNDS
        retained = completed[-RECENT_ROUNDS:] if rebuild else completed
        previous = set(self.selected)
        self.selected = sorted({1, *retained, n}) if n > 1 else [1]
        if rebuild:
            self.last_window_change = {"at_round": n, "dropped_rounds": sorted(previous - set(self.selected))}
        self.rounds.append({"round": n, "observation_id": observation_id, "submitted": None, "final_message": None,
                            "python_calls": 0, "execution": None, "status": "open"})
        return [r for r in self.selected if r != n]

    def close_round(self, *, submitted=None, final_message=None, python_calls=0, status="closed"):
        current = self.rounds[-1]
        current.update(submitted=copy.deepcopy(submitted), final_message=(final_message or "")[:600] or None,
                       python_calls=python_calls, status=status)

    def attach_execution(self, feedback: dict | None, notice: str | None = None):
        """The outcome of the previous round's submission, as the next observation reports it."""
        for summary in reversed(self.rounds):
            if summary["submitted"] is not None and summary["execution"] is None:
                summary["execution"] = {"feedback": compact_feedback(feedback), "notice": notice}
                return

    def accept_memory(self, text: str | None, observation_id: str):
        if not isinstance(text, str) or not text.strip():
            return
        self.latest_memory = {"text": text[:MEMORY_MAX_CHARACTERS], "source_round": self.round_id,
                              "source_observation_id": observation_id,
                              "status": "planner summary at an accepted submission; execution not confirmed",
                              **memory_metrics(text)}

    def summaries(self, rounds: list[int]) -> list[dict]:
        out = []
        for summary in self.rounds:
            if summary["round"] not in rounds:
                continue
            item = {"round": summary["round"], "observation_id": summary["observation_id"], "status": summary["status"],
                    "python_calls": summary["python_calls"]}
            submitted = summary["submitted"]
            if isinstance(submitted, dict) and "groups" in submitted:
                item["submitted_groups"] = [compact_group(g) for g in submitted["groups"]]
            elif submitted is not None:
                item["submitted"] = submitted
            if summary["final_message"]:
                item["planner_note"] = summary["final_message"]
            if summary["execution"] is not None:
                item["execution"] = summary["execution"]
            out.append(item)
        return out

    def context(self, rounds: list[int]) -> dict:
        value = {"planning_round": self.round_id, "shown_rounds": rounds,
                 "window_policy": "first round, then up to ten completed rounds, shrinking to the latest five",
                 "recent_rounds": self.summaries(rounds)}
        if self.latest_memory:
            value["memory"] = {k: self.latest_memory[k] for k in ("text", "source_round", "source_observation_id", "status")}
        return value
