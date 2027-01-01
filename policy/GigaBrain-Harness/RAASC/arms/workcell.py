"""The two-arm work cell that motions are planned for."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from ..core import scene_facts as facts
from ..core import spec

_ASSETS = Path(__file__).resolve().parents[1] / "assets"


@dataclass(frozen=True, eq=False)
class FingerModel:
    """Pad gap, shut and jammed marks, and the reverse mapping of one gripper type, all in terms of its 0..1 reading."""

    gap: Callable[[float, bool], float]  #: (reading, squeezing) -> metres between the pads
    closed: float  #: squeezing at or below this reading: nothing is between the pads
    jammed: float  #: squeezing at or above this reading: the fingers are blocked
    leads: bool  #: while opening, the reading is ahead of the fingers
    open_gap_m: float  #: pad gap when fully open
    reading: Callable[[float], float]  #: metres between the pads -> the free (not squeezing) reading that leaves them so


@dataclass(frozen=True, eq=False)
class Workcell:
    """The scene motions are planned in: a pair of X5 arms and the table before them.  Equality is identity (eq=False), which lets lru_cache key on it."""

    name: str
    bases: dict[str, tuple[tuple[float, float, float], float]]  #: arm -> (position, heading about world z)
    urdf: Path
    tips: dict[str, str]  #: arm -> last link of its chain
    joint_ranges: tuple[tuple[float, float], ...]  #: (low, high) of joint1..joint6, radians
    grasp_reach: float  #: along the flange's x axis
    tip_reach: float
    table_z: float
    table_x: tuple[float, float]
    table_y: tuple[float, float]
    gripper: FingerModel
    step_s: float
    arms: tuple[str, ...] = ("left", "right")

    def with_table(self, z: float, x: tuple | None = None, y: tuple | None = None) -> "Workcell":
        """A copy whose table surface lies at height ``z``; ``x`` and ``y`` replace its extent when given."""
        changes = {"table_z": float(z)}
        for name, given in (("table_x", x), ("table_y", y)):
            changes[name] = tuple(given or getattr(self, name))
        return replace(self, **changes)


DOJO = Workcell(
    "robodojo", dict(facts.MOUNTS), _ASSETS / "x5" / "X5A.urdf", {side: "link6" for side in facts.SIDES}, facts.JOINT_SPANS,
    facts.GRASP_OFFSET, facts.TIP_OFFSET, facts.TABLE.height, facts.TABLE.span_x, facts.TABLE.span_y,
    # the reading is the command clamped to within GRIPPER_EPS of the fingers (core/spec.py), so it leads opening fingers
    FingerModel(gap=spec.pad_gap, closed=spec.CLOSED_READING, jammed=spec.JAMMED_READING, leads=True, open_gap_m=spec.OPEN_GAP_M,
                reading=spec.pad_reading),
    spec.ACTION_SECONDS, facts.SIDES)
