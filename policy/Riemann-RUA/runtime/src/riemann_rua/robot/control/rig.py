# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Static physical description of RoboDojo's dual-arm ARX X5 table rig.

All constants in this module are static mechanical/URDF properties of the ARX X5 arms
and the RoboDojo table workspace (arm base frames, joint limits, link6-to-grasp-point
and fingertip offsets, linear parallel-jaw stroke, and step duration).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from riemann_rua.resources import ASSETS_ROOT

ASSETS = ASSETS_ROOT

ARMS = ("left", "right")

#: Height of the table top (world z, metres); the arm bases stand on it.
TABLE_Z = 0.765
#: Extent of the table top in world x and y (metres).
TABLE_X = (-0.70, 0.70)
TABLE_Y = (-0.60, 0.50)

#: Static arm base poses on the table: position (m) and heading about world z (rad).
ARM_BASES = {
    "left": ((-0.30, -0.45, 0.765), math.pi / 2.0),
    "right": ((0.30, -0.45, 0.765), math.pi / 2.0),
}

#: Joint ranges from the ARX X5 URDF with static boundary margin (radians, joint1..joint6).
JOINT_RANGES = (
    (-3.1, 3.1),
    (-0.2, 3.1),
    (0.0, 3.1),
    (-1.75, 1.75),
    (-1.52, 1.52),
    (-3.1, 3.1),
)

#: Grasp point: distance along link6's +x axis (midpoint between the finger pads, m).
GRASP_REACH = 0.145
#: Fingertips: distance along link6's +x axis (m).
TIP_REACH = 0.158
#: Parallel-jaw full opening span from ARX X5 URDF (2 x 0.044 m finger stroke = 0.088 m).
OPEN_GAP_M = 0.088


def finger_gap(reading: float, squeezing: bool = True) -> float:
    """Linear ARX X5 parallel-jaw pad separation (metres) for a 0..1 gripper reading."""
    del squeezing
    return max(0.0, min(OPEN_GAP_M, OPEN_GAP_M * float(reading)))


#: One RoboDojo action step duration (simulated seconds).
SECONDS_PER_ACTION = 0.04

DEG = math.pi / 180.0


@dataclass(frozen=True, eq=False)
class GripperModel:
    """How a gripper's reading (0 closed .. 1 open) relates to its fingers."""

    #: metres between the finger pads for a reading, while squeezing (True) or not
    gap: Callable[[float, bool], float]
    #: a squeezing gripper reading at most this has closed fully: there is nothing between the pads
    closed: float
    #: a squeezing gripper reading at least this has hardly closed: the fingers are blocked
    jammed: float
    #: whether opening commands lead the physical finger position during rapid opening
    leads: bool
    #: the gap between the pads when fully open (m)
    open_gap_m: float


@dataclass(frozen=True, eq=False)
class Rig:
    """Two arms of the ARX X5 family on a table. Compared by identity so it can key caches."""

    name: str
    #: arm name -> (base position (x, y, z), heading about world z in radians) in the world
    bases: dict
    #: the URDF with each arm's chain, and the chain's last link (the flange) per arm
    urdf: Path
    tips: dict
    #: joint ranges the motions keep to (radians), joint1..joint6
    joint_ranges: tuple
    #: the grasp point (between the pads) and the fingertips: this far along the flange's x axis
    grasp_reach: float
    tip_reach: float
    #: the table top: height and extent in world x and y (metres)
    table_z: float
    table_x: tuple
    table_y: tuple
    gripper: GripperModel
    #: simulated seconds one step of ``wait`` holds still
    step_s: float
    arms: tuple = ("left", "right")

    def on_table(self, z: float, x: tuple | None = None, y: tuple | None = None) -> "Rig":
        """The same rig with the table top at height ``z`` (and, given, another extent)."""
        return dataclasses.replace(
            self,
            table_z=float(z),
            table_x=tuple(x or self.table_x),
            table_y=tuple(y or self.table_y),
        )


ROBODOJO = Rig(
    name="robodojo",
    bases=dict(ARM_BASES),
    urdf=ASSETS / "X5A.urdf",
    tips={"left": "link6", "right": "link6"},
    joint_ranges=JOINT_RANGES,
    grasp_reach=GRASP_REACH,
    tip_reach=TIP_REACH,
    table_z=TABLE_Z,
    table_x=TABLE_X,
    table_y=TABLE_Y,
    gripper=GripperModel(gap=finger_gap, closed=0.01, jammed=0.90, leads=True, open_gap_m=OPEN_GAP_M),
    step_s=SECONDS_PER_ACTION,
    arms=ARMS,
)
