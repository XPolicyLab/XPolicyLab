# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Hand-over between XPolicyLab request threads and the episode thread.

RoboDojo's evaluation client requests actions sequentially. While the LLM is thinking,
``next_actions`` returns a WAIT sentinel after ``poll_s`` so the client retries without
stepping the simulation. When the episode thread issues an action, it blocks until the
next observation arrives. When ``trial_end`` arrives from the client, waiting episode
threads receive :class:`EpisodeOver`.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from riemann_rua.adapters.robodojo.clean.driver import EpisodeOver

#: What get_action answers while no action is ready yet.
WAIT = [{"riemann_rua": "wait"}]


class Bridge:
    def __init__(self, poll_s: float = 20.0):
        self.poll_s = poll_s
        self._cv = threading.Condition()
        self._obs: dict[str, Any] | None = None
        self._obs_seq = 0
        self._pending: dict | None = None
        self._finished = False
        self._verdict: dict | None = None
        self._abandoned = False
        self.actions_out = 0
        self.waits = 0
        self.created = time.time()

    # -- XPolicyLab side ---------------------------------------------------------------------------
    def offer_obs(self, obs: dict[str, Any]) -> int:
        with self._cv:
            self._obs = obs
            self._obs_seq += 1
            self._cv.notify_all()
            return self._obs_seq

    def next_actions(self) -> list:
        deadline = time.monotonic() + self.poll_s
        with self._cv:
            while True:
                if self._pending is not None:
                    action, self._pending = self._pending, None
                    self.actions_out += 1
                    self._cv.notify_all()
                    return [action]
                if self._finished or self._abandoned or self._verdict is not None:
                    return []
                left = deadline - time.monotonic()
                if left <= 0:
                    self.waits += 1
                    return WAIT
                self._cv.wait(left)

    def conclude(self, verdict: dict[str, Any]) -> None:
        with self._cv:
            self._verdict = dict(verdict or {})
            self._cv.notify_all()

    def abandon(self) -> None:
        with self._cv:
            self._abandoned = True
            self._cv.notify_all()

    # -- episode side ----------------------------------------------------------------------------
    @property
    def verdict(self) -> dict | None:
        with self._cv:
            return None if self._verdict is None else dict(self._verdict)

    @property
    def over(self) -> bool:
        with self._cv:
            return self._verdict is not None or self._abandoned

    def latest(self) -> tuple[int, dict[str, Any] | None]:
        with self._cv:
            return self._obs_seq, self._obs

    def act(self, action: dict) -> tuple[int, dict[str, Any]]:
        """Send one action; block until the observation after it arrives."""
        with self._cv:
            self._raise_if_over(dispatched=False)
            seq = self._obs_seq
            self._pending = action
            self._cv.notify_all()
            while self._obs_seq == seq:
                if self._verdict is not None or self._abandoned:
                    was_dispatched = self._pending is None
                    self._pending = None
                    self._raise_if_over(dispatched=was_dispatched)
                self._cv.wait(1.0)
            return self._obs_seq, self._obs

    def finish(self) -> None:
        """No more actions: signal the client to hold position until the episode ends."""
        with self._cv:
            self._finished = True
            self._pending = None
            self._cv.notify_all()

    def wait_verdict(self, timeout: float) -> dict | None:
        end = time.monotonic() + timeout
        with self._cv:
            while self._verdict is None and not self._abandoned:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(left)
            return None if self._verdict is None else dict(self._verdict)

    def _raise_if_over(self, *, dispatched: bool = True) -> None:
        if self._verdict is not None:
            raise EpisodeOver(dict(self._verdict), dispatched=dispatched)
        if self._abandoned:
            raise EpisodeOver({"abandoned": True}, dispatched=dispatched)
