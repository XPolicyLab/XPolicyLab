"""The single wrapper around every native call, and the two exceptions it hands to the cell runner.

:meth:`CallGate.run` takes a :class:`~RAASC.calls.natives.NativeCall` and its arguments and, in this order: stops
at once if the episode has finished; remembers the step and action counters; for a call that can move a hand, and only when
the episode has a perception, takes a snapshot of both hands; runs the call's function; maps what it raised to what the
cell is shown; and, whatever happened, lets the perception compare the hands with the snapshot it took.
"""

from __future__ import annotations

from typing import Any

from ..arms.judge import EpisodeEnded, MotionFault
from . import scene_memory
from .sight_reports import ObjectNotFound
from ..core.faults import BadRequest


class CallError(Exception):
    """Carries an error kind (an exception name the cell knows) and its text back to the cell."""

    def __init__(self, kind: str, text: str):
        self.kind, self.text = kind, text
        super().__init__(self.text)


class EpisodeDone(Exception):
    """Leaves the gate for the call during which the episode finished and for every call after it; the cell then stops."""


def why_over(verdict: dict | None) -> str:
    verdict = verdict or {}
    if verdict.get("abandoned"):
        return "this episode was ended by the evaluation"
    return "the episode is over"


#: what a call may raise that the gate turns into what the cell is shown (_as_shown); anything else passes through as it is
_SHOWN = (EpisodeEnded, ObjectNotFound, MotionFault, BadRequest, TypeError)
_KINDS = ((ObjectNotFound, "ObjectNotFound"), ((MotionFault, BadRequest), "ValueError"))


def _hands_if_moving(software, call):
    return scene_memory.hand_states(software) if call.moves and software.scene is not None else None


def _as_shown(software, call, exc, counters):
    """The exception the cell gets for ``exc``, or None for a TypeError that is not about the call's arguments (raised as it is)."""
    if isinstance(exc, EpisodeEnded):
        return EpisodeDone(software.ended_during(call.label, exc, *counters))
    for types, kind in _KINDS:
        if isinstance(exc, types):
            return CallError(kind, str(exc))
    return CallError("TypeError", f"robot.{call.label}: {exc}") if "argument" in str(exc) else None


class CallGate:
    """Native calls against one episode's RobotSoftware."""

    def __init__(self, software):
        self.software = software

    def run(self, call, args: tuple, kwargs: dict) -> Any:
        software = self.software
        if software.over():
            raise EpisodeDone(software.over_reason())
        counters = software.snap.step, software.operator.actions
        snapshot = _hands_if_moving(software, call)
        try:
            return call.work(software, *args, **kwargs)
        except _SHOWN as exc:
            shown = _as_shown(software, call, exc, counters)
            if shown is None:
                raise
            raise shown from None
        finally:
            if snapshot is not None:
                scene_memory.notify_hands(software, snapshot)
