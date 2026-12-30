"""Seenton-SparkBrain policy for the standard XPolicyLab WebSocket server."""

import re

from .harness import contracts
from .harness.model import Model as HarnessModel

_DESCRIPTION = re.compile(r"^\s*##\s+Description\s*$", re.IGNORECASE | re.MULTILINE)


def _single(value):
    if isinstance(value, (tuple, list)) and len(value) == 1:
        return value[0]
    return value


def _public_text(value):
    value = _single(value)
    return value.strip() if isinstance(value, str) else ""


def _public_instruction(raw, previous):
    initial = _public_text(raw.get("instruction"))
    if not initial:
        return ""  # Keep the protocol's mandatory instruction check on every frame.
    if previous is not None:
        return previous
    info = _single(raw.get("extra_info"))
    detail = _public_text(info.get("detailed_instruction")) if isinstance(info, dict) else ""
    if not detail or detail in initial:
        return initial
    if detail.startswith(initial):
        return detail
    inline = _DESCRIPTION.search(initial)
    # Replace an inline description only when the official detail includes it.
    if inline and initial[inline.start():].strip() in detail:
        initial = initial[:inline.start()].rstrip()
    return initial + "\n\n" + detail if initial else detail


class Model(HarnessModel):
    def __init__(self, model_cfg):
        super().__init__(model_cfg)
        self._episode_instruction = None

    def reset(self):
        with self._lock:
            self._episode_instruction = None
            if self._debug:
                self._observation = None
                return {"ok": True}
            return super().reset()

    def update_obs(self, raw):
        with self._lock:
            if self._debug:
                self._observation = contracts.observation(raw, self.dims)
                return
            # The separate visual review sees only the current frame, not the initial conversation.
            observation = dict(raw)
            observation.pop("extra_info", None)
            observation["instruction"] = _public_instruction(raw, self._episode_instruction)
            result = super().update_obs(observation)
            self._episode_instruction = observation["instruction"]
            return result

    def get_action(self):
        if not self._debug:
            return super().get_action()
        with self._lock:
            if self._observation is None:
                raise RuntimeError("Debug action requires an observation")
            action = {key: self._observation["state"][key] for key in self.dims}
            return [contracts.action(action, self.dims)]
