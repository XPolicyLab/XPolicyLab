"""SE(3) / SO(3) Lie algebra, trajectory interpolation, and geometry utilities."""

from tvwla.math_utils.geometry import kabsch_se3, segment_segment_distance
from tvwla.math_utils.lie import (
    exp_so3,
    hat,
    invert_se3,
    log_so3,
    make_se3,
    pose_error_6d,
    project_so3,
    rpy_to_rot,
    slerp_so3,
    vee,
)
from tvwla.math_utils.trajectory import InterpolatedTarget, SE3TrajectoryInterpolator

__all__ = [
    "InterpolatedTarget",
    "SE3TrajectoryInterpolator",
    "exp_so3",
    "hat",
    "invert_se3",
    "kabsch_se3",
    "log_so3",
    "make_se3",
    "pose_error_6d",
    "project_so3",
    "rpy_to_rot",
    "segment_segment_distance",
    "slerp_so3",
    "vee",
]
