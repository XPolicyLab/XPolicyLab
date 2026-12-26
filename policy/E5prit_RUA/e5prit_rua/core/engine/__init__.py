"""Engine package combining spatial state, closed-loop servoing, coordination, and session wiring."""

from e5prit_rua.core.engine.bootstrap import SessionBundle, build_session
from e5prit_rua.core.engine.controller import ManipulationEngine
from e5prit_rua.core.engine.wam_guard import GuardedWamController
from e5prit_rua.core.engine.motion_exec import (
    Executor,
    SessionTerminated,
    TrajectoryServo,
)
from e5prit_rua.core.engine.world_state import (
    CachedPoint,
    World4D,
    MilestoneError,
    MilestoneTracker,
    ObstacleRecord,
    PaceMonitor,
    SpatialCache,
)

__all__ = [
    "Executor",
    "CachedPoint",
    "GuardedWamController",
    "World4D",
    "ManipulationEngine",
    "MilestoneError",
    "MilestoneTracker",
    "ObstacleRecord",
    "PaceMonitor",
    "SessionBundle",
    "SessionTerminated",
    "SpatialCache",
    "TrajectoryServo",
    "build_session",
]
