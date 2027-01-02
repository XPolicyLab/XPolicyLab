"""Experimental X5 single-finger position bias for a closing gripper.
Inputs are policy openings, never the simulator's normalized actuator command.
For receding horizon use, commit only the rows actually sent to the simulator.
"""

from collections import deque
from copy import deepcopy
import numpy as np


class Preload:
    def __init__(self, current, extra_mm=3.5):
        self.extra_mm = extra_mm
        self.side = [
            dict(
                recent=deque([float(np.clip(val, 0, 1)) * 44.0], maxlen=12),
                active=False,
                floor=44.0,
                ramp=0.0,
            )
            for val in current
        ]

    @staticmethod
    def pressure(state, mm):
        history = state["recent"]
        if not state["active"] and max(history) - mm >= 4.0:
            state.update(active=True, floor=mm, ramp=0.0)
        if state["active"]:
            state["floor"] = min(state["floor"], mm)
            rise = mm - state["floor"]
            if rise >= 1.5:
                state.update(active=False, floor=44.0, ramp=0.0)
                history.clear()
            else:
                state["ramp"] = min(1.0, state["ramp"] + 1 / 3)
        history.append(mm)
        return state["ramp"]

    def convert(self, action, executed):
        src = np.asarray(action)
        if src.ndim != 2 or src.shape[1] != 14 or not 0 < executed <= len(src) or not np.isfinite(src).all():
            raise ValueError("Expected finite [T,14] and valid execution horizon")
        out = src.copy()
        for j, column in enumerate([6, 13]):
            state = self.side[j]
            for k, value in enumerate(src[:, column]):
                if k == executed:
                    state = deepcopy(state)
                mm = float(np.clip(float(value), 0.0, 1.0)) * 44.0
                bias = self.extra_mm * self.pressure(state, mm)
                target = max(0.0, mm - bias)
                out[k, column] = (target + 10.0) / 54.0
        return out
