"""Adapt standard XPolicyLab observations without simulator/model dependencies."""

import numpy as np
from XPolicyLab.utils.process_data import get_robot_action_dim_info
from ...processing.history import VisualMemoryBuffer

CAMERAS = (("cam_head", "head_camera"), ("cam_left_wrist", "left_camera"), ("cam_right_wrist", "right_camera"))


def validate_config(config):
    if config["env_cfg_type"] != "aloha_agilex" or config["action_type"] != "joint":
        raise ValueError("RoboTwin HWM0 supports aloha_agilex / joint; RoboDojo retains arx_x5 / ee")
    dims = get_robot_action_dim_info(config["env_cfg_type"])
    if list(dims["arm_dim"]) != [6, 6] or list(dims["ee_dim"]) != [1, 1]:
        raise ValueError("Expected two six-joint ALOHA arms with parallel grippers")


class ObservationBuffer:
    """One standard-RPC observation per executed 15 Hz control, per episode."""

    def __init__(self, kinematics, memory_config):
        if memory_config.source_fps != 30:
            raise ValueError("RoboTwin requires the saved 30 Hz model history clock")
        self.kinematics = kinematics
        self.memory = VisualMemoryBuffer(memory_config)
        self.step = 0

    def prepare(self, obs):
        images = [next(obs["vision"][k]["color"] for k in aliases if k in obs["vision"]) for aliases in CAMERAS]
        qpos = np.concatenate([
            np.asarray(obs["state"][f"{side}_{kind}"], np.float32).reshape(-1)
            for side in ("left", "right") for kind in ("arm_joint_state", "ee_joint_state")
        ])
        state = self.kinematics.encode(qpos)
        # The official bridge's frequency metadata does not set the control rate.
        # Each executed 15 Hz control advances two ticks on the model's 30 Hz clock.
        tick = 2 * self.step
        self.memory.add(tick, images[0])
        history = self.memory.sample(tick)
        self.step += 1
        instruction = obs.get("instruction") or obs.get("instructions")
        if isinstance(instruction, (tuple, list)):
            instruction = instruction[0]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("RoboTwin requires a nonempty task instruction")
        return dict(
            image=images, state=state, lang=instruction,
            joint_state=np.concatenate((qpos[:6], qpos[7:13]))[None], **history,
        )
