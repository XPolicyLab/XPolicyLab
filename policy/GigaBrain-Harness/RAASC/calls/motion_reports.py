"""What the motion calls return: plain data that prints as a line and its notes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..core import spec
from ..core.frames import angles_text


def xyz_text(v) -> str:
    return "({})".format(", ".join(map("{:.3f}".format, map(float, v))))


def deg_text(v) -> str:
    """Whole degrees, never "-0"."""
    v = float(v)
    return str(round(v)) if math.isfinite(v) else f"{v:.0f}"


def _pose_text(point, angles) -> str:
    return f"{xyz_text(point)} with {angles_text(*map(deg_text, angles))}"


def _with_notes(head: str, notes) -> str:
    return "\n".join([head, *(f"  note: {n}" for n in notes)])


@dataclass(frozen=True)
class Entry:
    """Where a planned motion goes into a measured box below its top (the dry run's "along the planned path ... may collide")."""

    kind: str  #: 'fingers' or 'held' (what the arm carries)
    depth_m: float  #: how far below the box's top
    id: int  #: the box's Located number
    label: str


@dataclass
class MoveReport:
    arm: str
    reached: bool
    moved: bool
    target: tuple[float, float, float]
    target_angles: tuple[float, float, float]
    at: tuple[float, float, float]
    angles: tuple[float, float, float]
    err_mm: float = 0.0
    err_deg: float = 0.0
    steps: int = 0
    path: str = ""
    blocked: bool = False
    closed_fully: bool = False  #: the gripper had closed on something and reads closed fully now
    lag_mm: float = 0.0  #: how far the grasp point ended behind its command (BLOCKED above free_mm)
    halt: str = ""  #: 'MoveBlocked': the error the call raises
    dry_run: bool = False
    notes: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    free_mm: float = 0.0  #: the most a free arm lags there (core: arms/judge.py free_residual); more is BLOCKED
    force_n: float = 0.0  #: estimated force at the hand when BLOCKED (arms/judge.py contact_force)
    other_arm_mm: float | None = None  #: dry run: closest distance between the two arms' centre lines on the way
    #: the stop cell's grasp-point equivalent where it ends (arms/judge.py stop_cell_m): the lag at which a joint reaches its torque
    #: limit, along the way it was held (else the way to its target; a dry run: the smallest over all directions).  The stop
    #: itself (MoveBlocked) is decided in joint space.
    stop_mm: float = 0.0
    goes_into: Entry | None = None  #: the first measured box the planned motion goes into, or None
    in_way: str = ""  #: refused: the other arm, when the move is possible with that arm at home
    stopped: bool = False  #: contact='stop' stopped it on the way (the note says where and why)
    off_line_mm: float | None = None  #: a straight move: the most its grasp point was off the planned line at the steps' ends

    @property
    def ok(self) -> bool:
        return self.reached and not self._trouble()

    def _trouble(self):
        return self.blocked or self.closed_fully

    def _headline(self) -> str:
        here, goal = _pose_text(self.at, self.angles), _pose_text(self.target, self.target_angles)
        if self.dry_run:
            verdict = f"would get there in {self.steps} steps ({self.path})" if self.reached else "NOT reachable"
            return f"Dry run of a {self.arm} move to {goal}: {verdict}"
        if not self.moved:
            return f"Move {self.arm} NOT run — nothing moved; the request was {goal}"
        if self.reached and not self.blocked and not self.stopped:
            return f"Move {self.arm} arrived at {here} in {self.steps} steps ({self.path}); the error is {self.err_mm:.0f} mm / {self.err_deg:.1f}°"
        what = "BLOCKED" if self.blocked else "STOPPED on contact" if self.stopped else "short of target"
        return (f"Move {self.arm} {what}. It halted at {here} after {self.steps} steps, still {self.err_mm:.0f} mm / "
                f"{self.err_deg:.1f}° away from {goal}")

    def __repr__(self) -> str:
        text = _with_notes(self._headline(), self.notes)
        return text + ("\n  reachable instead: " + "; ".join(self.alternatives) if self.alternatives else "")

    __str__ = __repr__


@dataclass
class GripReport:
    arm: str
    opening: float
    width_m: float
    holding: bool | None
    steps: int = 0
    goal: float = 1.0
    notes: list[str] = field(default_factory=list)

    def _outcome(self) -> str:
        wide = f"~{100 * self.width_m:.1f} cm"
        if self.goal > spec.CLOSED:
            return f"open {self.opening:.2f} (gap {wide})"
        if self.holding is None:
            return f"the fingers stayed {wide} apart and did not close"
        if self.holding:
            return f"closed, holding an object {wide} wide"
        return "closed fully - the reading says the pads hold nothing"

    def __repr__(self) -> str:
        return _with_notes(f"Gripper of the {self.arm} arm after {self.steps} steps: {self._outcome()}", self.notes)

    __str__ = __repr__


@dataclass
class HomeReport:
    arms: dict[str, tuple[float, float]]  #: arm -> (mm, degrees) from its start pose
    steps: int = 0
    notes: list[str] = field(default_factory=list)
    closed_fully: bool = False  #: as in MoveReport, for either arm
    blocked_arms: tuple = ()  #: the arms that ended BLOCKED, judged as a move is (MoveReport.blocked)
    lag_mm: dict = field(default_factory=dict)  #: arm that moved -> how far its grasp point ended behind its command
    free_mm: dict = field(default_factory=dict)  #: arm that moved -> the most a free arm lags there; more is BLOCKED
    force_n: dict = field(default_factory=dict)  #: arm -> estimated force at the hand when BLOCKED
    dry_run: bool = False  #: nothing moved: ``steps`` is what it would take, ``arms`` where they are now
    goes_into: dict = field(default_factory=dict)  #: dry run: arm -> the first measured box its way home goes into (Entry)

    @staticmethod
    def _there(offset) -> bool:
        return offset[0] <= 1000 * spec.ARRIVED_M and offset[1] <= spec.ARRIVED_DEG

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_arms)

    @property
    def ok(self) -> bool:
        return not self.closed_fully and not self.blocked and all(map(self._there, self.arms.values()))

    def __repr__(self) -> str:
        if self.dry_run:
            each = [f"{arm} home" if self._there(o) else f"{arm} off home by {o[0]:.0f} mm / {o[1]:.1f}°" for arm, o in self.arms.items()]
            return _with_notes(f"Home, dry run: would take {self.steps} steps; arms now: {', '.join(each)}", self.notes)
        each = [f"{arm} BLOCKED, off home by {o[0]:.0f} mm / {o[1]:.1f}°" if arm in self.blocked_arms else
                f"{arm} home" if self._there(o) else f"{arm} off home by {o[0]:.0f} mm / {o[1]:.1f}°" for arm, o in self.arms.items()]
        return _with_notes(f"Home: {', '.join(each)}  {self.steps} steps", self.notes)

    __str__ = __repr__
