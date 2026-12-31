"""The episode record (DESIGN section 6), written by the base and read by the lab's reports.

One directory per episode::

    episode.json                 task, instruction, cell, commit, where the task text came from (and its hash), times, rounds, tokens,
                                 control steps, end (finish / end_attempt / budget / error)
    rounds/NNN/round.json        written by the planner process: observation id and sim time, each arm's
                                 commanded and measured gripper gap and possession, image paths,
                                 run_python calls (code, output, seconds), the
                                 submitted groups (raw JSON), the planner's memory after the round, tokens
    rounds/NNN/python/KK/        code.py, output.txt, meta.json of each run_python call
    rounds/NNN/execution.json    written by the policy process: per plan the outcome, rejection reason,
                                 executed steps, arrival errors, gripper commands and widths, the measured gap
                                 and possession at each gripper event and at the plan's end, checkpoint verdicts
    planner/usage.json           planner tokens so far (input / cached / output / reasoning), by round
    observations/obs_NNNNN/      the published observation (three JPEGs, observation.json, request/reply)

The official success never enters this directory while the agent runs: the lab layer writes ``outcome.json``
after the episode.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from .io_utils import atomic, read_json

TREE = Path(__file__).resolve().parents[2]


def tree_commit(tree: Path = TREE) -> dict:
    """The commit of the code this episode runs, and whether the tree had uncommitted changes."""
    try:
        head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(tree), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10)
        return {"commit": head.stdout.strip() or None, "dirty": bool(dirty.stdout.strip()), "tree": str(tree)}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "tree": str(tree)}


def round_dir(root: Path, round_no: int) -> Path:
    return Path(root) / "rounds" / f"{int(round_no):03d}"


def iso(unix: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(unix))


def usage_totals(root: Path) -> dict:
    usage = read_json(Path(root) / "planner" / "usage.json", {}) or {}
    return usage.get("total") or {"input": 0, "cached": 0, "output": 0, "reasoning": 0}


class EpisodeRecord:
    """episode.json and the policy side of rounds/NNN (execution results, checkpoint verdicts)."""

    def __init__(self, root, *, config: dict, instruction: str, brief: dict, budgets: dict):
        self.root = Path(root)
        self.config = dict(config)
        self.started = time.time()
        layout = os.environ.get("INNERLOOP_LAYOUT")
        cell = {"task": self.config.get("task_name"), "seed": self.config.get("seed"),
                "layout": int(layout) if layout not in (None, "") and layout.isdigit() else None}
        parts = (os.environ.get("INNERLOOP_CELL") or "").split()
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():  # the lab's "task seed layout"
            cell = {"task": parts[0], "seed": int(parts[1]), "layout": int(parts[2])}
        code = tree_commit()
        if os.environ.get("INNERLOOP_COMMIT"):  # the lab's frozen commit wins over what git reports here
            code = {**code, "tree_commit": code.get("commit"), "commit": os.environ["INNERLOOP_COMMIT"]}
        #: Which task, seed and layout this episode was: the evaluation's bookkeeping, of no use to the agent. It is
        #: written into episode.json when the episode ends, so that no file of a running episode holds it.
        self.cell = cell
        self.value = {
            "format": "innerloop.episode/1",
            "task": None,
            "instruction": instruction,
            "cell": None,
            "episode_id": os.environ.get("INNERLOOP_EPISODE_ID"),
            "role": os.environ.get("INNERLOOP_ROLE"),
            "task_text": {k: brief.get(k) for k in ("source", "sha256", "characters")},
            **code,
            "started": iso(self.started), "started_unix": self.started,
            "ended": None, "ended_unix": None, "status": "running",
            "planning_rounds": 0, "tokens": {"input": 0, "cached": 0, "output": 0, "reasoning": 0},
            "control_steps": 0, "end": None, "end_reason": None, "wall_seconds": 0.0,
            "budgets": budgets,
            "planner": {k: self.config.get(k) for k in ("model", "reasoning_effort", "checkpoint_reviewer",
                                                        "model_access", "api_base_url", "api_model")},
            "official_outcome": "written by the lab layer to outcome.json after the episode",
        }

    def start(self):
        atomic(self.root / "episode.json", self.value)

    def _merge(self, round_no: int, key: str, entry: dict):
        path = round_dir(self.root, round_no) / "execution.json"
        current = read_json(path, {}) or {}
        current.setdefault(key, []).append(entry)
        atomic(path, current)

    def execution(self, round_no: int, result: dict):
        self._merge(round_no, "plans", {"time": time.time(), **result})

    def checkpoint(self, round_no: int, group_index: int, verdict: dict):
        self._merge(round_no, "checkpoints", {"time": time.time(), "group_index": group_index, **verdict})

    def finish(self, *, end: str, reason: str, final: bool, control_steps: int, planning_rounds: int, wall_seconds: float,
               actions_sent: int | None = None):
        now = time.time()
        self.value.update(task=self.cell["task"], cell=self.cell)
        self.value.update(status="final" if final else "ending", ended=iso(now), ended_unix=now, end=end, end_reason=reason,
                          control_steps=int(control_steps), planning_rounds=int(planning_rounds),
                          control_actions_sent=None if actions_sent is None else int(actions_sent),
                          wall_seconds=round(float(wall_seconds), 1), tokens=usage_totals(self.root))
        atomic(self.root / "episode.json", self.value)
