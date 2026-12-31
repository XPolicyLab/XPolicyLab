"""RoboDojo's side of an episode: XPolicyLab delivers the observations through the :class:`Bridge`.

The robot calls are answered by :class:`hexashell.robot.host.RobotHost`; the task card is
:func:`hexashell.runtime.card.task_card`; the client reports the end of the episode (``trial_end``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..robot.host import RobotHost, describe_verdict
from ..runtime import card as cards
from ..runtime import demo
from ..runtime.session import Attach, Session
from ..state import CAMERAS, Snapshot, parse_obs
from .bridge import Bridge


class RoboDojoSession(Session):
    bench = "robodojo"
    proxy = "hexashell.robot.proxy"

    def __init__(self, bridge: Bridge, info: dict[str, Any]):
        super().__init__(info)
        self.bridge = bridge
        self.host: RobotHost | None = None
        self.first: Snapshot | None = None
        self.rec = None

    # -- lifetime ------------------------------------------------------------------------------
    def open(self, settings, rec, attach: Attach) -> None:
        self.rec = rec
        seq, obs = self.bridge.latest()
        if obs is None:
            raise RuntimeError("no observation to start from")
        first = parse_obs(obs, seq, step=0)
        self._log_state(seq, obs, None)
        scene = self._scene(settings)
        self.host = RobotHost(self.bridge, first, scene=scene, log=rec.event, attach=attach,
                              on_step=self._log_state, held_width=settings.held_width, fingertips=settings.fingertips)
        self.first = first
        self.perception = scene is not None

    def _scene(self, settings):
        if not settings.sam3_url:
            return None
        try:
            from ..vision.scene import Scene
        except ImportError:
            return None
        try:
            return Scene(settings.sam3_url, log=self.rec.event)
        except Exception as exc:  # noqa: BLE001 - run without perception, and say so
            self.errors.append(f"perception unavailable: {exc}")
            self.rec.event({"kind": "perception_unavailable", "error": str(exc)})
            return None

    def conclude(self, timeout_s: float) -> dict | None:
        verdict = None
        if not self.bridge.over:
            self.bridge.finish()
            verdict = self.bridge.wait_verdict(timeout_s)
        return verdict or self.bridge.verdict

    # -- during the episode ----------------------------------------------------------------------
    @property
    def over(self) -> bool:
        return self.bridge.over

    @property
    def verdict(self) -> dict | None:
        return self.bridge.verdict

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        return self.host.dispatch(name, args, kwargs)

    def card(self, settings) -> tuple[str, dict]:
        return cards.task_card(self.first)

    def demo_video(self, settings) -> Path | None:
        return demo.video_for(self.bench, self.info.get("task_name")) if settings.demonstration else None

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        return [(cam, self.first.images[cam]) for cam in CAMERAS if cam in self.first.images]

    @property
    def step(self) -> int | None:
        """The actions sent this episode, one simulator step each (counted here, not read from RoboDojo)."""
        return self.bridge.actions_out

    @property
    def instruction(self) -> str | None:
        return self.host.snap.instruction if self.host else None

    def frames(self) -> dict[str, np.ndarray]:
        return self.host.snap.images

    def over_text(self) -> str:
        reason = describe_verdict(self.bridge.verdict)
        return "The episode is over." if reason == "the episode is over" else f"The episode is over: {reason}."

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        return {"task": self.info.get("task_name"), "seed": self.info.get("eval_seed"),
                "instruction": self.instruction}

    # -- records ---------------------------------------------------------------------------------
    def _log_state(self, seq: int, obs: dict[str, Any], action: dict | None) -> None:
        state = obs.get("state") or {}
        record = {"seq": seq, "step": self.bridge.actions_out}
        for key, value in state.items():
            if key.endswith(("_arm_joint_state", "_ee_pose", "_ee_joint_state")):
                record[key] = [round(float(v), 5) for v in np.asarray(value, float).reshape(-1)]
        if action is not None:
            record["action"] = {k: [round(float(v), 5) for v in vals] for k, vals in action.items()}
        self.rec.state(record)
