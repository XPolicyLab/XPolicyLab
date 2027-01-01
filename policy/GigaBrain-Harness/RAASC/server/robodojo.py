"""Session implementation for RoboDojo: observations arrive via the Bridge, and the verdict is whatever the client reports at the end."""

from __future__ import annotations

import functools
import operator
from typing import Any

import numpy as np

from ..calls.software import RobotSoftware, why_over
from ..core.observation import CAMERA_NAMES, STATUS_FIELD, Frame, read_observation
from ..episode.prompt import task_card
from ..episode.session import Attach, Session
from . import sam3_service
from .bridge import Bridge
from ..sight.perception import Perception

_LOGGED = ("_arm_joint_state", "_ee_pose", "_ee_joint_state")
_GATE = operator.attrgetter("software.gate")  #: the call gate of a session's robot software


def _rounded(values) -> list[float]:
    return [round(float(v), 5) for v in np.asarray(values, float).reshape(-1)]


def _state_record(number: int, obs: dict[str, Any], action: dict | None) -> dict[str, Any]:
    """One line of states.jsonl: the observation's number and step, its logged joint and pose fields, and the action that led
    to it (rounded to 5 decimals)."""
    extra = obs.get("additional_info") or {}
    record = {"seq": number, "step": (extra.get(STATUS_FIELD) or {}).get("step")}
    state = obs.get("state") or {}
    for key in filter(lambda key: key.endswith(_LOGGED), state):
        record[key] = _rounded(state[key])
    if action is not None:
        record["action"] = dict(zip(action, map(_listed, action.values())))
    return record


def _five(value) -> float:
    return round(float(value), 5)


def _listed(values) -> list[float]:
    return list(map(_five, values))


class RoboDojoSession(Session):
    bench = "robodojo"
    #: from open() on: the robot calls' software, the first observation and the records
    software: RobotSoftware | None = None
    first: Frame | None = None
    records = None

    def __init__(self, bridge: Bridge, info: dict[str, Any]):
        Session.__init__(self, info)  # the base sets info, errors and perception first
        vars(self)["bridge"] = bridge

    # -- lifetime ------------------------------------------------------------------------------
    def open(self, settings, records, attach: Attach) -> None:
        self.records = records
        first = self._first_frame()
        scene = self._perception(settings)
        hooks = dict(log=records.event, attach=attach, on_step=self._log_state)
        self.software = RobotSoftware(self.bridge, first, scene=scene, **hooks)
        self.first = first
        self.perception = scene is not None

    def _first_frame(self) -> Frame:
        """The bridge's latest observation as a Frame, its state logged; raises when none came yet."""
        seen = self.bridge.latest()
        if seen[1] is None:
            raise RuntimeError("there is no observation to begin the episode with")
        frame = read_observation(seen[1], seen[0])
        self._log_state(*seen, None)
        return frame

    def _perception(self, settings) -> Perception | None:
        """The service the policy server keeps (sam3_service.ensure: a managed one is restarted once if it died), else
        settings.sam3_url as given.  Without perception the episode ends with an error when require_perception is on."""
        service, why, url = sam3_service.current(), "", None
        if service is not None:
            try:
                event = service.ensure()
                self.records.event(event)
                url = event["url"]
            except Exception as exc:  # noqa: BLE001 - said below
                why = str(exc)
                self.records.event({"kind": "sam3_service", "mode": service.mode, "error": why})
            if not url and not why:
                why = f"SAM3 is in {service.mode} mode here (sam3_url {settings.sam3_url!r})"
        else:
            url = settings.sam3_url if sam3_service.mode_of(settings.sam3_url) == "external" else None
            why = "" if url else f"no SAM3 service (sam3_url {settings.sam3_url!r})"
        if url:
            try:
                return Perception(url, log=self.records.event)
            except Exception as exc:  # noqa: BLE001 - said below
                why = str(exc)
        if settings.require_perception:
            raise RuntimeError(f"perception unavailable: {why} (require_perception is on)")
        self.errors.append(f"perception unavailable: {why}")
        self.records.event({"kind": "perception_unavailable", "error": why})
        return None

    def conclude(self, timeout_s: float) -> dict | None:
        return self.bridge.wait_verdict(timeout_s, finish=True) or self.bridge.verdict

    # -- during the episode ----------------------------------------------------------------------
    @property
    def over(self) -> bool:
        return self.bridge.over

    @property
    def verdict(self) -> dict | None:
        return self.bridge.verdict

    #: run_native(call, args, kwargs): one native robot call, answered by the robot software's call gate
    def run_native(self, call, args: tuple, kwargs: dict) -> Any:
        return _GATE(self).run(call, args, kwargs)

    def results_shown(self) -> None:
        self.software.results_shown()

    def _latest(self, name: str):
        """A field of the robot software's latest snapshot."""
        return getattr(self.software.snap, name)

    @property
    def step(self) -> int | None:
        return self._latest("step")

    @property
    def instruction(self) -> str | None:
        """None before open()."""
        return None if not self.software else self._latest("instruction")

    #: frames(): the cameras now
    frames = functools.partialmethod(_latest, "images")

    # -- what the model is told --------------------------------------------------------------------
    def card(self, settings) -> tuple[str, dict]:
        """The task card of the first observation and its facts (task_card); ``settings`` are not needed here."""
        return task_card(self.first)

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        images = self.first.images
        shown = [cam for cam in CAMERA_NAMES if cam in images]
        return [(cam, images[cam]) for cam in shown]

    def over_text(self) -> str:
        return f"No more actions are possible: the episode has ended ({why_over(self.bridge.verdict)})."

    # -- records ---------------------------------------------------------------------------------
    def result_fields(self, verdict: dict) -> dict[str, Any]:
        """The labels, then the instruction."""
        fields = self.labels()
        fields["instruction"] = self.instruction
        return fields

    def _log_state(self, *seen) -> None:
        """on_step(number, observation, action): one line of states.jsonl."""
        self.records.state(_state_record(*seen))
