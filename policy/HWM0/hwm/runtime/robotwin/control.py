"""Clean ALOHA geometry and the trained 30 Hz to 15 Hz action phase.

The FK contract follows HWM MultiArmKinematics and Robotwin/eef_rollout.py:
link6 origins, fixed TCP axes, and odd-indexed future targets.
"""

from pathlib import Path
import numpy as np


class AlohaKinematics:
    def __init__(self, bundle, config):
        import torch
        import pytorch_kinematics as pk

        self.chain = pk.build_chain_from_urdf((Path(bundle) / config["urdf"]).read_bytes())
        self.chain.to(dtype=torch.float32, device="cpu")
        self.indices = config["arm_joint_indices"]
        self.links = config["end_links"]
        self.camera_from_base = torch.as_tensor(config["base_to_camera"], dtype=torch.float32)
        if self.camera_from_base.shape != (4, 4) or len(self.links) != 2 or any(len(x) != 6 for x in self.indices):
            raise ValueError("Invalid clean ALOHA calibration")
        self.size = len(self.chain.get_joint_parameter_names())

    def encode(self, qpos):
        import torch

        qpos = np.asarray(qpos, np.float32).reshape(1, -1)
        if qpos.shape != (1, 14) or not np.isfinite(qpos).all():
            raise ValueError("Expected fourteen finite ALOHA joint/gripper values")
        joints = torch.zeros(1, self.size, dtype=torch.float32)
        for indices, values in zip(self.indices, (qpos[:, :6], qpos[:, 7:13]), strict=True):
            joints[:, indices] = torch.from_numpy(values)
        poses = self.chain.forward_kinematics(joints)
        result = np.empty((1, 20), np.float32)
        for side, link in enumerate(self.links):
            pose = (self.camera_from_base @ poses[link].get_matrix()).numpy()
            offset = side * 10
            result[:, offset:offset + 3] = pose[:, :3, 3]
            result[:, offset + 3:offset + 9] = pose[:, :3, :2].transpose(0, 2, 1).reshape(1, 6)
            result[:, offset + 9] = np.clip(qpos[:, 6 + 7 * side], 0, 1)
        return result


def validate_replan_steps(value):
    if type(value) is not int or not 1 <= value <= 24:
        raise ValueError("RoboTwin replan steps must be an integer in 1..24")
    return value


def control_chunk(actions, replan_steps=24):
    """Combine Joint12 arms and EEF20 grippers, keeping the 1,3,...,47 phase."""
    validate_replan_steps(replan_steps)
    actions = np.asarray(actions, np.float32)
    if actions.shape != (48, 32) or not np.isfinite(actions).all():
        raise ValueError("RoboTwin Joint control requires finite [48, EEF20 + Joint12] predictions")
    result = []
    for row in actions[1::2][:replan_steps]:
        result.append({
            "left_arm_joint_state": row[20:26].tolist(),
            "left_ee_joint_state": [float(np.clip(row[9], 0, 1))],
            "right_arm_joint_state": row[26:32].tolist(),
            "right_ee_joint_state": [float(np.clip(row[19], 0, 1))],
        })
    return result
