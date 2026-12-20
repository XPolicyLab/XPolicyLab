"""Monotonic session clock and the Six Per-Action Robotics Clocks.

Adapted from Freefall's six-clock instrumentation for physical 3D manipulation:
  obs        age of newest observation snapshot when planner request is sent
  net        request sent -> HTTP response headers received
  inf        response headers -> first content token of this command line
             (plus reasoning_ms if the model emitted thinking tokens first)
  line       first token of this command line -> newline complete
  disp       line complete -> controller acceptance (includes queue_wait + gate + rebind)
  phys_resp  controller acceptance -> first measured physical motion/effect onset
  exec       controller acceptance -> primitive completion
  fb         measured effect timestamp -> next planner/decider request observing it

Overlapping intervals are stored separately and never naively summed.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field


class SessionClock:
    """Seconds since episode start on a monotonic clock."""

    def __init__(self) -> None:
        self.t0_mono = time.monotonic()
        self.t0_wall = time.time()

    def now(self) -> float:
        return time.monotonic() - self.t0_mono

    def from_mono(self, mono: float | None) -> float | None:
        if mono is None:
            return None
        return mono - self.t0_mono


def _ms(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round((b - a) * 1000.0, 1)


@dataclass
class ActionTiming:
    """Monotonic timestamps (seconds since episode start) for one streamed DSL line."""

    turn: int
    index: int
    epoch: int
    command: str
    frame_t: float | None = None
    request_t: float | None = None
    headers_t: float | None = None
    first_content_t: float | None = None
    line_start_t: float | None = None
    line_done_t: float | None = None
    gate_done_t: float | None = None
    dispatched_t: float | None = None
    phys_resp_t: float | None = None
    exec_done_t: float | None = None
    feedback_t: float | None = None
    extra: dict = field(default_factory=dict)

    def clocks(self) -> dict[str, float | None]:
        headers = self.headers_t if self.headers_t is not None else self.request_t
        return {
            "obs": _ms(self.frame_t, self.request_t),
            "net": _ms(self.request_t, self.headers_t),
            "inf": _ms(headers, self.line_start_t),
            "line": _ms(self.line_start_t, self.line_done_t),
            "disp": _ms(self.line_done_t, self.dispatched_t),
            "phys_resp": _ms(self.dispatched_t, self.phys_resp_t),
            "exec": _ms(self.dispatched_t, self.exec_done_t),
            "fb": _ms(self.exec_done_t or self.phys_resp_t, self.feedback_t),
            "frame_to_disp": _ms(self.frame_t, self.dispatched_t),
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["clocks"] = self.clocks()
        return d


def timing_table(timings: list[ActionTiming]) -> str:
    cols = ["obs", "net", "inf", "line", "disp", "phys_resp", "exec", "fb"]
    short = ["obs", "net", "inf", "line", "disp", "presp", "exec", "fb"]
    head = f"{'#':>5}  {'ep':>2}  {'command':<34}" + "".join(f"{s:>7}" for s in short) + "  status"
    rows = [head, "-" * (len(head) + 12)]
    for t in timings:
        c = t.clocks()
        cells = "".join(f"{'-' if c[k] is None else f'{c[k]:.0f}':>7}" for k in cols)
        cmd = t.command if len(t.command) <= 34 else t.command[:31] + "..."
        st = str(t.extra.get("status") or t.extra.get("verdict") or "")
        rows.append(f"{t.turn}.{t.index:<3}  {t.epoch:>2}  {cmd:<34}{cells}  {st}")
    return "\n".join(rows)
