"""Results of the composite calls (those of the robot software are in motion_, sight_ and state_reports)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .hand_math import floats, notes_text, point_text
from ..core.frames import angles_text


@dataclass
class HandPose:
    arm: str
    at: tuple
    angles: tuple
    R: np.ndarray  #: columns: pointing direction, closing direction, third axis
    gripper: float
    holding: Any

    @property
    def pointing(self):
        return floats(self.R[:, 0])

    @property
    def closing(self):
        return floats(self.R[:, 1])

    def __repr__(self):
        pitch, yaw, roll = self.angles
        return (f"Hand {self.arm}: {point_text(self.at)} with {angles_text(f'{pitch:.0f}', f'{yaw:.0f}', f'{roll:.0f}')}; "
                f"fingers point {point_text(self.pointing)}, close along {point_text(self.closing)}; gripper {self.gripper:.2f}")


@dataclass
class ChainCheck:
    """Dry runs of a chain of poses for each variant."""
    arm: str
    ok: bool
    choice: int | None
    variant: dict | None
    poses: list | None
    rows: list

    def __repr__(self):
        verdict = f"every pose is reachable with variant {self.choice} {self.variant}" if self.ok else "NO variant reaches every pose"
        return "\n  ".join([f"Plan {self.arm}: {verdict}", *self.rows])


@dataclass
class RouteReport:
    arm: str
    ok: bool
    legs: list  #: [(label, (x, y, z), steps or None)]
    steps: int
    executed: bool
    notes: list = field(default_factory=list)
    closed_fully: bool = False  #: the gripper had closed on something and reads closed fully after a leg

    def __repr__(self):
        done = "OK" if self.ok else "NOT OK" if self.closed_fully else "NOT done"
        rows = [f"{label} -> {point_text(point)}" + ("" if steps is None else f"  {steps} steps") for label, point, steps in self.legs]
        head = f"Route {self.arm} {done}{'' if self.executed else ' (plan only)'}: {len(self.legs)} leg(s), {self.steps} steps in all"
        return "\n  ".join([head, *rows]) + notes_text(self.notes)


@dataclass
class GraspChoice:
    arm: str
    xyz: tuple
    pitch: float
    yaw: float
    opening: float
    width_m: float  #: the part's width across the closing line
    clearance_m: float  #: least gap between an open finger and a neighbour, less that neighbour's measurement error (inf: none)
    shift_m: float  #: how far the grasp point moved along the closing line to make room
    steps: int | None  #: dry-run steps to above it
    above_z: float  #: the height it is approached from
    room_m: float = math.inf  #: how far each open finger is from the part, going by its measured width
    err_m: float | None = None  #: the part's own measurement error

    @property
    def tight(self) -> bool:
        """N  the room is less than the part's measurement error (in the 0.1 mm both are printed to)."""
        return self.err_m is not None and round(1000 * self.room_m, 1) < round(1000 * self.err_m, 1)

    def room_text(self) -> str:
        return f"the open fingers leave {1000 * self.room_m:.1f} mm each side of the part, which is measured to ±{1000 * self.err_m:.1f} mm"

    def __repr__(self):
        shift = "" if self.shift_m == 0.0 else f"  shifted {1000 * self.shift_m:+.0f} mm"
        clear = "no neighbour" if math.isinf(self.clearance_m) else f"{1000 * self.clearance_m:.0f} mm"
        return (f"GraspOption {self.arm}: {point_text(self.xyz)} with pitch {self.pitch:.0f}, yaw {self.yaw:.0f}  opening {self.opening:.2f}  "
                f"part {1000 * self.width_m:.0f} mm across  finger clearance {clear}{shift}  "
                f"~{self.steps} steps to approach" + (f"  ⚠ {self.room_text()}" if self.tight else ""))


class GraspChoices(list):
    """GraspChoice, best first; ``notes``: grasps left out because of the other arm."""

    def __init__(self, choices=(), notes=()):
        super().__init__(choices)
        self.notes = list(notes)

    def __repr__(self):
        return super().__repr__() if not self.notes else "\n".join([super().__repr__(), *(f"  note: {n}" for n in self.notes)])


def closed_text(width_mm, expected_mm) -> str:
    """the closed width next to the part's measured width; the model compares them."""
    return "" if width_mm is None else f"  closed on {width_mm:.0f} mm (the part measured {expected_mm:.0f} mm across)"


def grip_verdict(grip) -> str:
    """What a close did, from the gripper alone: held, empty (closed fully) or blocked (the fingers did not close)."""
    if grip.holding is None:
        return "blocked"
    return "held" if grip.holding else "empty"


@dataclass
class PickReport:
    arm: str
    verdict: str  #: held / empty / blocked / not reached (the way there failed) / not tried (no grasp)
    width_mm: float | None
    expected_mm: float | None
    option: GraspChoice | None
    steps: int
    notes: list = field(default_factory=list)
    lifted_mm: float = 0.0  #: how far the hand lifted what it holds (less than asked when the arm went no higher)

    @property
    def ok(self):
        """Held after the close (and the lift); not whether the whole lift was made: compare lifted_mm."""
        return self.verdict == "held"

    def __repr__(self):
        return (f"Grasp by the {self.arm} hand: {self.verdict.upper()}{closed_text(self.width_mm, self.expected_mm)} ({self.steps} steps)"
                f"{notes_text(self.notes)}")


@dataclass
class RotateReport:
    arm: str
    turned_deg: float
    asked_deg: float
    stopped: str
    steps: int

    def __repr__(self):
        return f"Turned {self.arm}: {self.turned_deg:+.0f}° of {self.asked_deg:+.0f}°  ({self.stopped})  {self.steps} steps"
