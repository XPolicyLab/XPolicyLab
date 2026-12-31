"""RPC-backed RoboDojo backend driven strictly over XPolicyLab's standard WebSocket RPC.

The policy server (``model.py``) pushes observations received via ``update_obs(obs)``
into ``RpcRoboDojoBackend`` and polls single-step action chunks from ``get_action()``.
Meanwhile, ``run_hosted_episode`` runs the zero-knowledge agent in a background worker
thread and calls ``backend.step(commands)`` synchronously without ever touching
``TASK_ENV`` directly.

Keepalive invariant:
- Standard XPolicyLab ``WsModelClient`` uses a 120 s per-request timeout.
- If the agent is still thinking when ``next_action(timeout_s)`` reaches its keepalive
  deadline (default 90 s), ``next_action`` emits a single locked joint-hold tick
  ``[locked_hold_action()]`` without marking a pending agent step as handed out.
- The subsequent ``push_obs(obs)`` refreshes ``self._last`` and ``self._ticks_used``
  without prematurely waking an in-flight ``step()`` (which waits strictly for
  ``_action_handed_out and _obs_seq >= _step_target_obs_seq``).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Mapping, Optional

import numpy as np

from knowin_agent.backends.base import ArmCommand, Observation, StepOutcome
from knowin_agent.backends.robodojo.official import FrameSink, _BaseRoboDojoBackend


class RpcRoboDojoBackend(_BaseRoboDojoBackend):
    """Thread-safe RPC bridge connecting ``model.py`` to ``RobotRuntime``."""

    def __init__(
        self,
        initial_raw_obs: Mapping[str, Any],
        *,
        task: str = "unknown",
        calibration: str = "constant",
        frame_sink: Optional[FrameSink] = None,
    ) -> None:
        super().__init__(task=task, calibration=calibration, frame_sink=frame_sink)
        self._cv = threading.Condition()
        self._obs_seq: int = 0
        self._pending_action: Optional[dict[str, np.ndarray]] = None
        self._action_handed_out: bool = False
        self._step_target_obs_seq: int = 0
        self._agent_done: bool = False
        self._keepalive_holds: int = 0
        self._post_finish_holds: int = 0
        self._init_from_raw_observation(initial_raw_obs)

    def push_obs(self, raw_obs: Mapping[str, Any]) -> Observation:
        """Deliver the next post-action observation from ``model.update_obs(obs)``."""
        with self._cv:
            if self._episode_over:
                return self._last
            self._obs_seq += 1
            self._ticks_used += 1
            obs = self.convert_observation(raw_obs, tick=self._ticks_used)
            self._last = obs
            self._cv.notify_all()
        self._emit(obs)
        return obs

    def next_action(self, *, timeout_s: float = 90.0) -> tuple[list[dict[str, np.ndarray]], str]:
        """Return ``([action_dict], kind)`` for ``model.get_action()``.

        ``kind`` is one of:
        - ``"action"``: an action emitted by the agent's ``step()`` call.
        - ``"keepalive_hold"``: a single locked joint-hold tick emitted after ``timeout_s``
          while the agent is still thinking so the WebSocket RPC stays under its timeout.
        - ``"terminal_hold"``: a single locked joint-hold tick emitted after the agent
          finished until the evaluator ends the episode.
        """
        wait_s = max(0.01, float(timeout_s))
        deadline = time.monotonic() + wait_s
        with self._cv:
            while (
                self._pending_action is None
                and not self._agent_done
                and not self._episode_over
            ):
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cv.wait(timeout=rem)

            if self._pending_action is not None and not self._episode_over:
                action = self._pending_action
                self._pending_action = None
                self._action_handed_out = True
                self._step_target_obs_seq = self._obs_seq + 1
                return [action], "action"

            hold = self.locked_hold_action()
            if self._agent_done or self._episode_over:
                self._post_finish_holds += 1
                return [hold], "terminal_hold"
            self._keepalive_holds += 1
            return [hold], "keepalive_hold"

    def step(self, commands: Mapping[str, ArmCommand]) -> StepOutcome:
        """Submit one native action tick and block until the evaluator returns the next observation."""
        action = self.build_native_action(commands)
        with self._cv:
            if self._episode_over:
                raise RuntimeError("episode is over")
            for arm in self.profile.arms:
                self._grip_commands[arm] = float(np.clip(commands[arm].gripper, 0.0, 1.0))
                if commands[arm].joints is not None:
                    self._held_joints[arm] = np.asarray(commands[arm].joints, dtype=np.float64).copy()
            self._pending_action = action
            self._action_handed_out = False
            self._cv.notify_all()
            while not self._episode_over and not (
                self._action_handed_out and self._obs_seq >= self._step_target_obs_seq
            ):
                self._cv.wait()
            obs = self._last
            if self._episode_over:
                return StepOutcome(obs, episode_over=True, reason=self._reason or "episode_ended")
            self._action_handed_out = False
            return StepOutcome(obs)

    def mark_agent_done(self) -> None:
        """Signal that the agent finished (subsequent ``next_action`` calls emit locked holds)."""
        with self._cv:
            self._agent_done = True
            self._cv.notify_all()

    def mark_episode_end(self, reason: str = "episode_ended") -> None:
        """Signal that the evaluator ended or reset the episode, unblocking any waiting ``step()``."""
        with self._cv:
            self._episode_over = True
            self._reason = str(reason)
            self._pending_action = None
            self._cv.notify_all()

    def hold_until_end(self) -> int:
        """No-op in RPC mode: ``model.get_action()`` streams locked holds directly after agent exit."""
        return 0

    def evaluation(self) -> dict[str, Any]:
        info = super().evaluation()
        info["transport"] = "ws_rpc"
        info["keepalive_holds"] = int(self._keepalive_holds)
        info["post_finish_holds"] = int(self._post_finish_holds)
        return info

    def close(self) -> None:
        self.mark_episode_end("closed")
