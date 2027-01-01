"""The robot software of one episode: the bridge to the simulator, the latest observation, the arm operator, the perception,
and the records (event log, attached pictures, per-step callback).

It answers no call by itself.  The native calls are the functions listed in :mod:`.natives`; they reach it through
``self.gate`` (:class:`~.call_gate.CallGate`), which turns their failures into :class:`CallError` and, once the episode has
ended, turns every call away with :class:`EpisodeDone`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..arms.operator import ArmOperator
from ..arms.workcell import DOJO, Workcell
from .call_gate import CallError, CallGate, EpisodeDone, why_over
from .natives import MOTION_CALLS, NATIVE_CALLS
from .scene_memory import box_error, box_of
from ..core.observation import Frame, read_observation

_box_of = box_of  # Located.keep_out's help text names software._box_of
__all__ = ["RobotSoftware", "CallError", "EpisodeDone", "why_over", "NATIVE_CALLS", "MOTION_CALLS", "box_error", "box_of", "_box_of"]


def _ended(verdict, bridge):
    return verdict is not None or bridge.over


class RobotSoftware:
    def __init__(self, bridge, first: Frame, *, scene=None, log: Callable[[dict], None] | None = None,
                 attach: Callable[[str, np.ndarray, str], None] | None = None,
                 on_step: Callable[[int, dict, dict], None] | None = None, pace=None, rig: Workcell = DOJO):
        self.bridge, self.snap, self.rig, self.scene = bridge, first, rig, scene
        self.log, self.attach, self.on_step = (log or (lambda event: None), attach or (lambda kind, image, caption: None),
                                               on_step or (lambda number, observation, action: None))
        self.verdict = None
        # shown: per camera the frame of the picture the model saw last (pixel_to_point checks picked pixels against it);
        # viewed: the same for the pictures this turn's results will show
        self.shown, self.viewed = dict.fromkeys(first.images, first), {}
        self.operator = ArmOperator(self, first, log=self.log, pace=pace, rig=rig)
        if scene is not None:
            scene.bind(self)
        self.gate = CallGate(self)

    # -- the episode -------------------------------------------------------------------------------
    def over(self) -> bool:
        return _ended(self.verdict, self.bridge)

    def over_reason(self) -> str:
        known = self.verdict
        return why_over(self._keep(self.bridge.verdict) if known is None else known)

    def _keep(self, verdict):
        self.verdict = verdict or {}
        return self.verdict

    def ended_during(self, label: str, ended, first_step, first_action) -> str:
        """Keep the verdict the bridge sent, log it against the call it came in, and say why the episode is over."""
        last = self._keep(ended.verdict).get("step")
        into = self.operator.actions - first_action if last is None or first_step is None else last - first_step
        self.log({"kind": "verdict", "during": label, "step": last, "into": into})
        return f"{self.over_reason()} ({into} steps after robot.{label}() began)"

    def act(self, action: dict) -> Frame:
        """One action in the simulator (the operator's link to it)."""
        self._record(*self.bridge.act(action), action)
        return self.snap

    def _record(self, number: int, observation: dict, action: dict) -> Frame:
        """Read the frame the bridge answered with into ``snap``, then hand the raw answer to ``on_step``."""
        self.snap = read_observation(observation, number, self.snap)
        self.on_step(number, observation, action)
        return self.snap

    def results_shown(self) -> None:
        """Called once the model has been given this turn's results, any robot.view pictures included."""
        for cam, frame in self.viewed.items():
            self.shown[cam] = frame
        self.viewed = {}
