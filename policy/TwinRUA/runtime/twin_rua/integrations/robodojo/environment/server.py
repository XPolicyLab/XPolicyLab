"""One outstanding control step per WebSocket episode."""
from threading import Condition

from twin_rua.services.environment.contracts import RequestRejected


class EpisodeBridge:
    def __init__(self):
        self.condition = Condition()
        self.obs = self.pending = self.error = None
        self.dispatched = self.ended = self.sealed = False
        self.finish_requested = False
        self.steps = 0

    def update(self, obs):
        with self.condition:
            if self.obs is not None:
                if not self.dispatched:
                    raise RuntimeError("Unexpected observation without a dispatched action")
                self.steps += 1
                self.dispatched = False
            self.obs = obs
            self.condition.notify_all()

    def step(self, action):
        with self.condition:
            if self.ended or self.sealed:
                raise RequestRejected("Episode is closed")
            before = self.steps
            self.pending = action
            self.condition.notify_all()
            self.condition.wait_for(
                lambda: self.steps > before or self.ended or self.sealed
            )
            if self.steps == before:
                raise RequestRejected("Episode closed before action dispatch")

    def get_action(self):
        with self.condition:
            self.condition.wait_for(lambda: self.pending is not None or self.sealed or self.ended, timeout=.2)
            if self.error is not None:
                raise RuntimeError("TwinRUA episode supervisor failed") from self.error
            if self.ended or self.sealed:
                return [{"twin_rua": "hold"}]
            if self.pending is None:
                return [{"twin_rua": "wait"}]
            action, self.pending = self.pending, None
            self.dispatched = True
            return [action]

    def seal(self, error=None):
        with self.condition:
            if error is not None:
                self.error = error
            self.sealed = True
            self.condition.notify_all()

    def end(self):
        with self.condition:
            if self.dispatched:
                self.steps += 1
                self.dispatched = False
            self.ended = True
            self.condition.notify_all()
