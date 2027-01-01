"""Benchmark-neutral interface between an episode and the robot side.

:class:`~RAASC.episode.loop.Episode` runs the conversation, the cells and the records; what depends on the benchmark comes from
a Session: the observations, what ``robot`` can do, the task card and start pictures, and when the episode is over.  RoboDojo's is
:class:`RAASC.server.robodojo.RoboDojoSession`.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import numpy as np

#: attach(kind, image, caption): show a picture to the model after the current cell
Attach = Callable[[str, np.ndarray, str], None]

_STATUS_HELP = ("done = every part of the instruction holds; no_budget = too little time left for another try; "
                "stuck = no way to go on; keep_partial = another try could undo what is already achieved.")


def _tool(name: str, description: str, **parameters) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": parameters, "required": list(parameters)}}}


TOOLS = [
    _tool("python", "Execute Python in a session that persists from call to call (`robot`, `np` and `math` are ready to use; variables are "
          "kept). The result holds the printed output, the value of a trailing expression and any error; pictures taken with "
          "robot.view() come after it.",
          code={"type": "string", "description": "Python code to run."}),
    _tool("finish", "Calling this ends the episode on the spot, and the scoring uses the scene as it stands then. Call it when every "
          "condition of the instruction holds, or when nothing still open to you could improve the result.",
          status={"type": "string", "enum": ["done", "no_budget", "stuck", "keep_partial"], "description": _STATUS_HELP},
          summary={"type": "string", "description": "A short account: what was done, what is not."}),
]


#: a script path's labels, in the order of result.json's leading fields, and the key of Session.info that holds each
_LABELS = ("task", "seed", "layout")
_INFO_KEYS = ("task_name", "eval_seed", "layout")


def _declared(default=None):
    """A session method given by its signature and docstring alone.  Arguments are checked against the declaration, as the
    plain method would check them; then the base class answers ``default()``, or, without a default, raises NotImplementedError
    (a benchmark's session has to supply the method)."""
    def make(declaration):
        @functools.wraps(declaration)
        def method(self, *args, **kwargs):
            declaration(self, *args, **kwargs)
            if default is None:
                raise NotImplementedError
            return default()
        return method
    return make


class Session:
    bench = "robodojo"  #: written to result.json
    #: the latest end, in budgets from when the episode is open: what gateway failures cost is given back, up to the rest
    deadline_budgets = 2

    def __init__(self, info: dict[str, Any]):
        #: task_name, eval_seed and the benchmark's other facts; problems that did not stop the episode; whether outline / locate work
        self.info, self.errors, self.perception = dict(info or {}), [], False

    # -- prompt and records ------------------------------------------------------------------------
    def prompt_folder(self) -> str:
        return self.bench

    def record_name(self) -> str | None:
        """Optional folder-name prefix for the records (the timestamp is appended); None selects the task/seed/layout name."""
        return None

    def labels(self) -> dict[str, Any]:
        """The task, seed and layout, for the records."""
        found = map(self.info.get, _INFO_KEYS)
        return dict(zip(_LABELS, found))

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        """Identifying fields placed first in result.json (task, seed and instruction here)."""
        named = zip(_LABELS[:2], map(self.info.get, _INFO_KEYS[:2]))
        return dict(named, instruction=self.instruction)

    @_declared(dict)
    def report(self, finish: dict | None) -> dict[str, Any]:
        """Benchmark-specific fields appended at the end of result.json; receives the model's finish arguments (or None)."""

    # -- to be answered by a benchmark's session -------------------------------------------------------
    over: bool
    verdict: dict | None
    step: int | None
    instruction: str | None

    @_declared()
    def open(self, settings, records, attach: Attach) -> None:
        """Read the first observation and prepare the robot calls; must raise when no observation is available."""

    @_declared()
    def conclude(self, timeout_s: float) -> dict | None:
        """Stop a still-running episode; gives back its verdict, or None if nothing arrived within ``timeout_s``."""

    def close(self) -> None:
        """Hook for cleanup, run exactly once following conclude()."""

    @_declared()
    def run_native(self, call, args: tuple, kwargs: dict) -> Any:
        """Answer one native robot call (``call``: an entry of calls.natives)."""

    @_declared()
    def card(self, settings) -> tuple[str, dict]:
        """Returns the task card and a dict of the facts used to build it (recorded, never sent)."""

    @_declared()
    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        """Pairs of camera name and image, pinned in the conversation for the whole episode."""

    @_declared(dict)
    def frames(self) -> dict[str, np.ndarray]:
        """The cameras now."""

    def results_shown(self) -> None:
        """Hook run after a turn's tool results and pictures have been appended to the conversation."""

    # -- what the model is told ------------------------------------------------------------------------
    @_declared()
    def over_text(self) -> str: ...

    def tools(self) -> list[dict]:
        return TOOLS

    def nudge_text(self) -> str:
        """Text sent back when a reply contains no tool call."""
        return ("No finish yet, and the episode goes on. Go on working through the python tool; call finish once the scene meets every "
                "condition of the instruction, or once nothing left to you would improve the result.")

    def finished_text(self) -> str:
        return "Finishing now: no further actions; the scene is scored in the state it is in."

    def timing_note(self) -> str:
        """Closing clause of the task card, placed after the reply and time limits."""
        return "while you think, the simulation is paused."
