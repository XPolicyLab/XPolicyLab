"""Cross-layer IPC message schemas (Slow Loop <-> Fast Loop)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np


class ExecutionStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    SOFT_FAIL = "SOFT_FAIL"
    HARD_STOP = "HARD_STOP"


class FailureType(str, Enum):
    NONE = "NONE"
    MISS_GRASP = "MISS_GRASP"
    SLIP_DROP = "SLIP_DROP"
    TIMEOUT = "TIMEOUT"
    COLLISION = "COLLISION"
    IK_INFEASIBLE = "IK_INFEASIBLE"
    HARDWARE_TIMEOUT = "HARDWARE_TIMEOUT"
    OVERLOAD = "OVERLOAD"
    CONTACT_ANOMALY = "CONTACT_ANOMALY"
    PRECONDITION = "PRECONDITION"


@dataclass(frozen=True)
class SE3Waypoint:
    """Single SE(3) + gripper waypoint on a nominal atomic skill trajectory."""

    t_sec: float
    position: np.ndarray  # shape (3,)
    rotation: np.ndarray  # shape (3, 3) in SO(3)
    grip_width: float  # normalized [0.0=closed, 1.0=open]
    nominal_force: float  # normalized [0.0, 1.0]
    phase: str = "move"  # approach | pregrasp | grasp | lift | move | release | retract | push
    check_contact: bool = False
    # v6.5: verify the ACTUAL end-effector reached this waypoint (FK of measured q) before continuing
    check_arrival: bool = False


@dataclass(frozen=True)
class SkillCommand:
    """Command dispatched from Slow Loop StateGraph to Fast Loop runtime."""

    cmd_id: int
    skill_name: str
    waypoints: List[SE3Waypoint]
    o_grasp_compact: np.ndarray  # shape (4,) float32
    target_obj_pos: np.ndarray  # shape (3,) float64 for relative TCP pose
    enable_ppo_residual: bool = True
    is_preparatory: bool = False
    timeout_s: float = 8.0
    # v6.5 parameterized-skill metadata (termination conditions + which residual dims are consumed)
    skill_params: dict = field(default_factory=dict)
    termination: dict = field(default_factory=dict)
    action_mask: Optional[np.ndarray] = None  # (8,) float32; None -> all dims
    defer_trace_commit: bool = False  # True when StateGraph commits trace ONLY after VerifyEffect


@dataclass(frozen=True)
class ExecutionEvent:
    """Asynchronous preemption / completion callback from Fast Loop to Slow Loop."""

    cmd_id: int
    status: ExecutionStatus
    failure_type: FailureType = FailureType.NONE
    episode_trace_path: Optional[str] = None
    peak_surprise: float = 0.0
    max_slip_prob: float = 0.0
    duration_s: float = 0.0
    message: str = ""
    metrics: dict = field(default_factory=dict)
