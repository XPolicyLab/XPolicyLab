"""Translate decoded RoboDojo observations to model inputs."""

from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .control import ENV_FROM_HEAD_CAMERA, encode_observation

CAMERAS = (
    ("cam_head", "head_camera"),
    ("cam_left_wrist", "left_camera"),
    ("cam_right_wrist", "right_camera"),
)


def validate_config(model_cfg):
    if model_cfg["env_cfg_type"] != "arx_x5" or model_cfg["action_type"] != "ee":
        raise ValueError("HWM0 expects RoboDojo arx_x5 / ee")
    dims = get_robot_action_dim_info(model_cfg["env_cfg_type"])
    if list(dims["arm_dim"]) != [6, 6] or list(dims["ee_dim"]) != [1, 1]:
        raise ValueError("Expected two X5 arms with parallel grippers")


def model_input(obs):
    cameras = [next(obs["vision"][name] for name in options if name in obs["vision"]) for options in CAMERAS]
    state = encode_observation(obs, ENV_FROM_HEAD_CAMERA)
    instruction = obs.get("instruction") or obs["instructions"]
    if isinstance(instruction, (tuple, list)):
        instruction = instruction[0]
    return dict(
        state=state,
        lang=instruction,
        image=[c["color"] for c in cameras],
        memory_images=obs["memory_images"],
        memory_frame_offsets=obs["memory_frame_offsets"],
        memory_time_offsets_seconds=obs["memory_time_offsets_seconds"],
    )
