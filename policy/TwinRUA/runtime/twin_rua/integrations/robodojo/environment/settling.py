"""Generic endpoint-settling modes and motion-phase diagnostics."""

from collections.abc import Mapping

import numpy as np

from .safe_path import _errors


SETTLE_MODES = {"off", "all", "transit", "cap2", "cap4"}
OPEN_COMMAND = .95
RECENT_OPEN_TICKS = 6
CLEARANCE_FROM_MOUNT_M = .13
OPENING_TOLERANCE_M = .003


def settle_budget(mode: str, remaining: int, phases: Mapping[str, str]) -> int:
    if mode == "off" or (mode == "transit" and set(phases.values()) != {"free_space_transit"}):
        return 0
    if mode in ("cap2", "cap4"):
        return min(remaining, int(mode[-1]))
    return remaining


def phase(start, measured, target, last_open_step: int, step: int) -> str:
    """Describe motion using measured robot state and command intent.

    A gap under commanded closure can indicate obstruction, including a held
    body. A low move can involve contact. Neither is a force measurement.
    """
    if step - last_open_step <= RECENT_OPEN_TICKS or target.gripper > start.gripper_command + .08:
        return "just_opened"
    if (start.gripper_command < OPEN_COMMAND or target.gripper < OPEN_COMMAND
            or measured.gripper_command < OPEN_COMMAND):
        opening_m = measured.metadata.get("gripper_opening_m")
        applied_m = measured.metadata.get("gripper_applied_target_opening_m")
        if opening_m is not None and applied_m is not None and opening_m > applied_m + OPENING_TOLERANCE_M:
            if target.pose.position[2] < start.control_pose.position[2] - .02:
                return "descent_with_possible_hold"
            return "possible_hold"
        return "narrow_or_closed"
    opening_m = measured.metadata.get("gripper_opening_m")
    target_m = measured.metadata.get("gripper_target_opening_m")
    matrix = measured.metadata.get("T_world_from_root")
    if opening_m is None or target_m is None or matrix is None:
        return "unknown"
    if opening_m < target_m - OPENING_TOLERANCE_M:
        return "opening_incomplete"
    z_min = min(start.control_pose.position[2], measured.control_pose.position[2], target.pose.position[2])
    if z_min < matrix[2][3] + CLEARANCE_FROM_MOUNT_M:
        return "open_near_surface"
    return "free_space_transit"


def residuals(targets, state):
    return {
        name: _errors(
            np.r_[state.arms[name].control_pose.position, state.arms[name].control_pose.quaternion],
            np.r_[target.pose.position, target.pose.quaternion],
        )
        for name, target in targets.items()
    }
