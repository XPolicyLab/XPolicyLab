"""Generate synchronized straight grasp-site paths for solve-only preflight."""
import math

import numpy as np

from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.contracts import ArmCommand, Pose, PosePathRequest
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.gripper.pose import orientation_waypoint, quaternion_distance, rpy_to_quaternion


def contact_path(state, targets, descriptions, profile, budget):
    segments = {}
    count = 1
    for name, target in targets.items():
        start = state.arms[name].control_pose
        delta = np.subtract(target.pose[:3], start.position)
        rotation = rpy_to_quaternion(target.pose[3:])
        angle = quaternion_distance(start.quaternion, rotation)
        travel = np.linalg.norm(delta) + descriptions[name].rotation_radius_m * angle
        count = max(count, math.ceil(travel / min(.025, profile.max_step_m)), math.ceil(angle / math.radians(8)))
        segments[name] = start, delta, rotation, angle
    if count > budget:
        return None, count
    waypoints = []
    for index in range(1, count + 1):
        fraction = index / count
        waypoint = {}
        for name, (start, delta, rotation, angle) in segments.items():
            opening = targets[name].gripper
            waypoint[name] = ArmCommand(pose=Pose(position=start.position + fraction * delta,
                quaternion=orientation_waypoint(start.quaternion, rotation, angle * fraction)),
                gripper=state.arms[name].gripper_command if opening is None else opening)
        waypoints.append(waypoint)
    return PosePathRequest(waypoints=waypoints, expected_state_version=state.state_version), count
