"""Low-level robot feedback, tactile frame, and real-time control schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np


class ContactMode(IntEnum):
    FREE = 0
    APPROACH = 1
    STABLE_CONTACT = 2
    SLIP_TRANSITION = 3


@dataclass
class TactileFrame:
    """Raw 3-axis dual-pad tactile array frame at f_tac >= 100 Hz."""

    timestamp_s: float
    # shape (2, M, 3): pad_idx in {0, 1}, taxel_idx in 0..M-1, [fx, fy, fz(normal)]
    pads: np.ndarray
    # shape (M, 2): normalized taxel (x, y) coordinates on each pad in [-1, 1]
    pad_coords: np.ndarray
    # Optional high-frequency vibration energy reading per pad (from 200Hz bandpass)
    hf_vibration: Optional[np.ndarray] = None  # shape (2,)


@dataclass
class TactileDescriptor:
    """16D analytic contact descriptor c_t and deterministic contact mode m_t."""

    vector: np.ndarray  # shape (16,) float32
    mode: ContactMode
    normal_force_total: float
    shear_force_total: float
    hf_energy_total: float


@dataclass
class RobotFeedback:
    """Real-time proprioception + raw tactile stream at f_rt."""

    timestamp_s: float
    q: np.ndarray  # shape (DOF,)
    dq: np.ndarray  # shape (DOF,)
    tau: np.ndarray  # shape (DOF,)
    grip_pos: float  # normalized [0, 1]
    grip_vel: float
    tactile: TactileFrame
    estop: bool = False
    object_lifted: bool = False
    object_height_m: float = 0.0
    extra: dict = field(default_factory=dict)


@dataclass
class ControlOutput:
    """Safe physical joint command u_safe output by Diff-IK QP + SafetyGuard."""

    q_des: np.ndarray  # shape (DOF,)
    dq_des: np.ndarray  # shape (DOF,)
    grip_des: float
    force_des: float
    ok: bool = True
    solve_time_ms: float = 0.0
    reason: str = ""
