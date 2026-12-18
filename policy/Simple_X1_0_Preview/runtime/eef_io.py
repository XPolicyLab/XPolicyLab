from __future__ import annotations

import numpy as np
from .eef import normalized_grip, matrix_to_pose7, matrix_to_pose9, pose7_to_matrix, pose9_to_matrix


def simulator_eef_state(obs):
    state = obs["state"]
    parts = []
    for side in ("right", "left"):
        pose = np.asarray(state[f"{side}_ee_pose"], dtype=float)
        grip = np.asarray(state[f"{side}_ee_joint_state"], dtype=float)
        if pose.shape != (7,) or grip.shape != (1,):
            raise ValueError("expected a pose7 and one gripper value per arm")
        parts.extend((matrix_to_pose9(pose7_to_matrix(pose)), normalized_grip(grip)))
    return np.concatenate(parts)


def official_eef_actions(physical, *, clip_gripper=True):
    physical = np.asarray(physical)
    if physical.ndim != 2 or physical.shape[1] != 20 or (not np.isfinite(physical).all()):
        raise ValueError("official EEF actions require finite [T,20]")
    actions = []
    for frame in physical:
        command = {}
        for side, offset in (("right", 0), ("left", 10)):
            command[f"{side}_ee_pose"] = matrix_to_pose7(
                pose9_to_matrix(frame[offset : offset + 9])
            ).tolist()
            grip = frame[offset + 9]
            command[f"{side}_ee_joint_state"] = [
                float(np.clip(grip, 0, 1) if clip_gripper else grip)
            ]
        actions.append(command)
    return actions
