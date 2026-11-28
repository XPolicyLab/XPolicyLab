"""Contact-latch gripper rule.

The policy predicts measured gripper widths (the action target is the next measured width). It pre-shapes
before closing on an object and then predicts "stay at the object width", which gives almost no grip force. Width
alone cannot tell a hold from a pre-shape; contact can. Per arm and per control step, with w = predicted width
and m = measured width:

  open (w >= open) or closing ramp      -> send w unchanged
  very thin (w <= thin)                 -> send ``close`` (full close)
  a closing ramp ended on a plateau     -> probe: send w - delta for ``probe`` steps
      gripper did not follow the probe  -> contact: latch, send ``close`` until the prediction opens again
      gripper followed                  -> free space (a pre-shape): send w again
  latched                               -> send ``close`` until w >= open or w > held width + release

``grip_horizon`` > 0 also truncates each generated chunk at the first predicted gripper change larger than this
(at least 8 executed steps).
"""

import numpy as np

# gap / thin_exit = 0 disable those rules; squeeze > 0 sends (held width - squeeze) while latched.
DEFAULTS = {"delta": 0.10, "probe": 4, "drop": 0.12, "move": 0.03, "release": 0.12, "open": 0.9, "thin": 0.1,
            "close": 0.0, "gap": 0.0, "thin_exit": 0.0, "squeeze": 0.0, "mcap": 0.06}
GRIPPER_DIMS = {20: (9, 19), 80: (9, 43)}
MIN_EXECUTED = 8


def latch_parameters(overrides=None):
    params = dict(DEFAULTS)
    for key, value in (overrides or {}).items():
        if key not in params:
            raise ValueError(f"contact latch: unknown parameter {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"contact latch: parameter {key!r} must be a number")
        params[key] = float(value)
    params["probe"] = int(params["probe"])
    if not (0 < params["delta"] < 0.5 and params["probe"] >= 2 and 0 < params["move"] < params["delta"]):
        raise ValueError(f"contact latch: bad parameters {params}")
    return params


def gripper_dims(width):
    if width not in GRIPPER_DIMS:
        raise ValueError(f"contact latch: unsupported action/state width {width}")
    return GRIPPER_DIMS[width]


def gripper_horizon(chunk, horizon, threshold, margin=0, minimum=MIN_EXECUTED):
    """First step whose predicted gripper differs from step 0 by more than ``threshold`` (EEF20 only)."""
    chunk = np.asarray(chunk, dtype=np.float64)
    deviation = np.abs(chunk[:horizon, [9, 19]] - chunk[0, [9, 19]]).max(axis=1)
    hits = np.flatnonzero(deviation > threshold)
    if len(hits) == 0:
        return horizon
    return int(np.clip(hits[0] + margin, minimum, horizon))


class ArmLatch:
    """Latch state machine for one gripper. ``step(w, m, remaining)`` -> (command, event or None)."""

    def __init__(self, params):
        self.p = params
        self.reset()

    def reset(self):
        self.latched = False
        self.m_hold = 0.0
        self.ref = 1.0          # level the gripper last closed from
        self.probe_left = 0
        self.probe_m0 = 0.0
        self.probe_w = 0.0
        self.w1 = self.w2 = None  # previous two predicted widths
        self.m1 = None            # previous measured width
        self.latched_steps = 0
        self.steps = 0
        self._remaining = None
        self.thin_mode = False

    def step(self, w, m, remaining=None):
        """``remaining`` = actions left in the chunk buffer; no probe starts close to a replan, because the next
        chunk follows the measured width and would inherit the probe's narrower width."""
        self._remaining = remaining
        command, event = self._decide(float(w), None if m is None else float(m))
        self.w2, self.w1 = self.w1, float(w)
        self.m1 = None if m is None else float(m)
        self.steps += 1
        self.latched_steps += int(self.latched)
        return float(np.clip(command, 0.0, 1.0)) if command != w else command, event

    def _hold_command(self):
        p = self.p
        return p["close"] if p["squeeze"] <= 0 else max(p["close"], self.m_hold - p["squeeze"])

    def _decide(self, w, m):
        p = self.p
        if m is None:
            return w, None
        self.ref = max(self.ref, w)
        if self.latched:
            if w >= p["open"] or w > self.m_hold + p["release"]:
                self.latched = False
                self.ref = w
                return w, "release"
            return self._hold_command(), None
        if w >= p["open"]:
            self.ref = w
            self.probe_left = 0
            return w, None
        if w <= p["thin"] or (self.thin_mode and w <= p["thin_exit"]):
            self.probe_left = 0
            self.thin_mode = p["thin_exit"] > 0
            return p["close"], None
        self.thin_mode = False
        if self.probe_left > 0:
            if w < self.probe_w - 0.05:  # the plan kept closing: not a plateau, drop the probe
                self.probe_left = 0
                return w, "probe_abort"
            self.probe_left -= 1
            if self.probe_left == 0:
                probe_command = max(0.0, self.probe_w - p["delta"])
                blocked = (m - probe_command > p["gap"]) if p["gap"] > 0 else (m > self.probe_m0 - p["move"])
                if blocked:  # the gripper did not reach the narrower command: contact
                    self.latched = True
                    self.m_hold = m
                    return self._hold_command(), "latch"
                self.ref = w  # free space: a pre-shape; wait for the next closing ramp
                return w, "free"
            return max(0.0, self.probe_w - p["delta"]), None
        settled_prediction = (self.w1 is not None and self.w2 is not None
                              and abs(w - self.w1) < 0.02 and abs(w - self.w2) < 0.03)
        settled_measurement = self.m1 is not None and abs(m - self.m1) < 0.015 and m <= w + p["mcap"]
        room = self._remaining is None or self._remaining >= p["probe"] + 3
        if self.ref - w > p["drop"] and settled_prediction and settled_measurement and room:
            self.probe_left = p["probe"] - 1
            self.probe_m0 = m
            self.probe_w = w
            return max(0.0, w - p["delta"]), "probe"
        return w, None


class ContactLatch:
    """Both grippers of one environment. Applied to every emitted action after chunk execution."""

    def __init__(self, params=None):
        self.params = latch_parameters(params)
        self.arms = (ArmLatch(self.params), ArmLatch(self.params))
        self.events = {"probe": 0, "latch": 0, "free": 0, "release": 0, "probe_abort": 0}

    def apply(self, action, state, remaining=None):
        """Return a float32 copy of ``action`` with latched gripper commands.

        ``state`` is the raw (physical) proprioception of the same control step; its gripper slots give the
        measured widths. ``remaining`` is the number of buffered actions left after this one.
        """
        action = np.array(action, np.float32)
        measured = (None, None)
        if state is not None:
            state = np.asarray(state, np.float32).reshape(-1)
            dims = gripper_dims(len(state))
            measured = (float(state[dims[0]]), float(state[dims[1]]))
        dims = gripper_dims(action.shape[-1])
        for arm in (0, 1):
            width = float(action[..., dims[arm]].reshape(-1)[0])
            command, event = self.arms[arm].step(width, measured[arm], remaining=remaining)
            action[..., dims[arm]] = command
            if event:
                self.events[event] += 1
        return action

    @property
    def stats(self):
        steps = max(self.arms[0].steps + self.arms[1].steps, 1)
        latched = self.arms[0].latched_steps + self.arms[1].latched_steps
        return {"latch_fraction": round(latched / steps, 4), "latched": [int(a.latched) for a in self.arms],
                **{f"n_{key}": value for key, value in self.events.items()}}

    def reset(self):
        for arm in self.arms:
            arm.reset()
