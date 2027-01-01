"""Thread-safe exchange of observations and actions between XPolicyLab request handlers and the episode worker.

RoboDojo's evaluation client requests a single action per call.  When the model is still busy, ``next_actions`` waits
``poll_s`` seconds and then returns WAIT, the client repeats its request, and the simulator stays frozen meanwhile.  ``act``,
called from the episode worker, stores one action and waits until the next observation is delivered.  After the client has
sent its verdict or gone away, ``act`` raises :class:`EpisodeEnded`.
"""

from __future__ import annotations

import copy
import functools
import operator
import threading
import time
from typing import Any

from ..arms.judge import EpisodeEnded

WAIT = [{"gigabrain_raasc": "wait"}]  #: what get_action answers while no action is ready
_SEEN = operator.attrgetter("_number", "_obs")  #: (number, observation) of the latest one


def _under_lock(step):
    """A Bridge method that runs ``step`` while it holds the hand-over's lock."""
    @functools.wraps(step)
    def locked(bridge, *args, **kwargs):
        with bridge._changed:
            return step(bridge, *args, **kwargs)
    return locked


class Bridge:
    def __init__(self, poll_s: float = 20.0):
        self.poll_s, self._changed = poll_s, threading.Condition()
        #: the latest observation, the action waiting for the client, the client's verdict
        self._obs = self._action = self._verdict = None
        self._number = self.actions_out = self.waits = 0  #: _number: of the latest observation
        self._no_more = self._left = False

    def _set(self, **state) -> None:
        """Change the hand-over's state under its lock and wake every thread that waits on it."""
        with self._changed:
            for name, value in state.items():
                setattr(self, name, value)
            self._changed.notify_all()

    # -- XPolicyLab's side -------------------------------------------------------------------------
    @_under_lock
    def offer_obs(self, obs: dict[str, Any]) -> int:
        """Deliver an observation; its number (1 for the first)."""
        self._set(_obs=obs, _number=self._number + 1)  # the lock is re-entrant: _set takes it again
        return self._number

    def next_actions(self) -> list:
        with self._changed:
            ready = self._changed.wait_for(lambda: self._action is not None or self._no_more or self._ended(), self.poll_s)
            if self._action is not None:
                action, self._action = self._action, None
                self.actions_out += 1
                self._changed.notify_all()
                return [action]
            if ready:
                return []
            self.waits += 1
            return WAIT

    def conclude(self, verdict: dict[str, Any]) -> None:
        given = verdict or {}
        self._set(_verdict=dict(given))

    def abandon(self) -> None:
        self._set(_left=True)

    def handed_on(self) -> Bridge:
        """Abandon this hand-over for a new one with the same poll_s (the client began a new trial)."""
        self.abandon()
        return Bridge(self.poll_s)

    # -- the episode's side ------------------------------------------------------------------------
    def _ended(self) -> bool:
        return self._verdict is not None or self._left

    def _verdict_copy(self) -> dict | None:
        return copy.copy(self._verdict)

    verdict = property(_under_lock(_verdict_copy))
    over = property(_under_lock(_ended))

    @_under_lock
    def latest(self) -> tuple[int, dict[str, Any] | None]:
        """The number of the latest observation and the observation (None before the first)."""
        return _SEEN(self)

    @_under_lock
    def act(self, action: dict) -> tuple[int, dict[str, Any]]:
        """Hand over one action and wait for the observation that follows it; returns (observation number, observation)."""
        self._check_running()
        sent_at = self._number
        self._set(_action=action)
        return self._after(sent_at)

    def _after(self, sent_at: int) -> tuple[int, dict[str, Any]]:
        """Under the lock: wait for an observation numbered past ``sent_at``; EpisodeEnded when the episode ends first."""
        self._changed.wait_for(lambda: self._number != sent_at or self._ended())
        if self._number == sent_at:  # no observation came: the episode ended
            self._check_running()
        return _SEEN(self)

    def finish(self) -> None:
        """Tell the client that no actions remain, so it closes the episode and RoboDojo scores the current scene."""
        self._set(_no_more=True, _action=None)

    def wait_verdict(self, timeout: float, *, finish: bool = False) -> dict | None:
        """The verdict once the episode is over, else what there is after ``timeout`` seconds; with ``finish``, a still running
        episode is first told that no actions remain."""
        if finish and not self.over:
            self.finish()
        with self._changed:
            self._changed.wait_for(self._ended, timeout)
            return self._verdict_copy()

    def _check_running(self) -> None:
        if self._ended():
            raise EpisodeEnded({"abandoned": True} if self._verdict is None else dict(self._verdict))
