"""Compact physical measurements for model-facing tool results."""

from copy import deepcopy


def round_physical(value):
    """Copy physical values with at most five decimal places and positive zero."""
    if isinstance(value, float):
        return round(value, 5) or 0.0
    if isinstance(value, dict):
        return {key: round_physical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(round_physical(item) for item in value)
    return value


def state_for_model(state, *, twin=False):
    """Keep provenance and timing intact while formatting measured robot state."""
    result = deepcopy(state)
    if result.get("kind") == "devices":
        result["devices"] = round_physical(result["devices"])
        return result
    wrist_map = {}
    if twin:
        from .scene.wrist_orientation import state_wrist_orientations
        wrist_map = state_wrist_orientations(result)
    for arm_name, arm in result["arms"].items():
        if twin:
            import numpy as np
            from .gripper.pose import quaternion_to_rpy, rotate_vector
            pose = arm["control_pose"]
            q = pose["quaternion"]
            rpy_rad = quaternion_to_rpy(q)
            pose.update(rpy_xyz_rad=rpy_rad.tolist(), euler_deg=np.degrees(rpy_rad).tolist(),
                        approach_axis=rotate_vector(q, [1, 0, 0]).tolist(), closing_axis=rotate_vector(q, [0, 1, 0]).tolist())
            if arm_name in wrist_map:
                pose["wrist_view_vs_head"] = wrist_map[arm_name]
        for key in ("control_pose", "joints", "gripper", "gripper_command"):
            arm[key] = round_physical(arm[key])
        for key in ("gripper_opening_m", "gripper_target_opening_m", "gripper_applied_command",
                    "gripper_applied_target_opening_m", "T_world_from_root"):
            if key in arm["metadata"]:
                arm["metadata"][key] = round_physical(arm["metadata"][key])
    for key in ("policy_state", "eef_pos", "eef_quat_xyzw", "gripper_qpos", "actor_observation_state"):
        if key in result["metadata"]:
            result["metadata"][key] = round_physical(result["metadata"][key])
    for camera in result["metadata"].get("camera_provenance", {}).values():
        alignments = list(camera.get("actor_joint_alignment", {}).values())
        if "joint_alignment" in camera:
            alignments.append(camera["joint_alignment"])
        for aligned in alignments:
            aligned["joint_position_rad"] = round_physical(aligned["joint_position_rad"])
    return result
