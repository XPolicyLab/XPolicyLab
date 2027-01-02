"""Reconstruct the 30 Hz state stream using only public 50-row RPC packets."""

from collections import deque
import math
from pathlib import Path

import numpy as np
import torch

from ..observations import History, VIEWS, head_pose, image_tokens
from .camera_pitch import infer_head_pitch
from .mind2act_x5_kinematics import X5Kinematics, _quaternion_matrix

SIDES = ("left", "right")
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
HORIZON = 50
FPS = 30
WINDOW = 20 * FPS
URDF = Path(__file__).with_name("X5A.urdf")
MOUNTS = {s: [x, -0.45, 0.765, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)] for s, x in zip(SIDES, (-0.3, 0.3))}


def camera_transform(pitch):
    """OpenCV world-to-camera, given the public Clean station USD mount."""
    angle = math.radians(pitch)
    c, s = math.cos(angle), math.sin(angle)
    mount = np.array([[1, 0, 0, 0], [0, c, -s, -0.41], [0, s, c, 1.308], [0, 0, 0, 1]], np.float32)
    return torch.from_numpy(np.diag(np.array([1, -1, -1, 1], np.float32)) @ np.linalg.inv(mount))


def measured_vector(packet):
    if set(packet) != {"images", "state", "task", "frequency", "embodiment_type"}:
        raise ValueError("Expected the five public Mind2Act observation fields")
    if packet["frequency"] != FPS or packet["embodiment_type"] != "robodojo":
        raise ValueError("Expected the 30 Hz ARX X5 station")
    if not isinstance(packet["task"], str) or not packet["task"].strip():
        raise ValueError("Missing instruction")
    if set(packet["images"]) != set(CAMERAS) or any(
        np.shape(x) != (3, 480, 640) or np.asarray(x).dtype != np.uint8 for x in packet["images"].values()
    ):
        raise ValueError("Expected three CHW 640x480 uint8 RGB images")
    values = []
    for side in SIDES:
        for kind, width in (("arm", 6), ("gripper", 1)):
            a = np.asarray(packet["state"][f"{side}_{kind}"], dtype=float)
            if a.shape != (width,) or not np.isfinite(a).all():
                raise ValueError(f"Malformed {side} {kind}")
            if kind == "gripper" and not 0 <= a[0] <= 1:
                raise ValueError("Invalid measured finger opening")
            values.extend(a)
    return np.array(values)


def training_opening(value):
    # The public packet reports (q7_mm + 10) / 54. Training uses
    # (q7_mm + q8_mm) / 88 with equal finger travel.
    return max(0.0, min(1.0, (54.0 * float(value) - 10.0) / 44.0))


def prompt(instruction, step, grids, tokenizer, indices):
    """Prompt-09789 puts the task after proprioception and groups all state patches."""
    text = (
        "<|im_start|>system\nYou are a robot control model.\n<|im_end|>\n\n"
        "<|im_start|>user\nEmbodiment: ARX X5\nAction: joint_eef\nObservation:\n\n"
    )
    counts = (grids.prod(-1) // 4).tolist()
    if step:
        text += "History:\n<|history_start|>\n"
        if len(indices) > 1:
            text += "Vision history:\n"
        for i, t in enumerate(indices):
            label = "Episode start, head camera" if t == 0 else "Head camera"
            text += f"{label}, {(step-t)/FPS:g} s before: {image_tokens(counts[i])}\n"
        text += (
            "Past states, oldest to newest: "
            + "<|fim_pad|>" * (min(step, WINDOW) // 5)
            + "\n<|history_end|>\n\n"
        )
    text += "Current:\n<|current_observation|>\n"
    for view, count in zip(VIEWS, counts[-3:], strict=True):
        text += f"{view}: {image_tokens(count)}\n"
    text += "\n<|proprio_start|>\n"
    insert = len(text)
    text += f"<|proprio_end|>\n\nInstruction:\n{instruction}\n<|im_end|>\n<|im_start|>assistant\n"
    encoded = tokenizer.encode(text, add_special_tokens=False)
    position = encoded.char_to_token(insert)
    if position is None or encoded.ids[position] != tokenizer.token_to_id("<|proprio_end|>"):
        raise ValueError("Missing proprioception boundary")
    if len(encoded.ids) > 4096:
        raise ValueError("Mind2Act prompt exceeds 4096 tokens")
    return torch.tensor([encoded.ids]), torch.zeros((1, 2), dtype=torch.long), torch.tensor([position])


class PublicMemory:
    def __init__(self, pitch="auto"):
        if pitch not in ("auto", 30, 35):
            raise ValueError("Expected camera pitch auto, 30 or 35")
        self.setting = pitch
        self.kin = X5Kinematics(URDF, MOUNTS, strict=True)
        self.reset()

    def reset(self):
        self.frame = 0
        self.plan = None
        self.pitch = None
        self.heads = {}
        self.measured = deque(maxlen=WINDOW + 1)

    def measurement(self, vector):
        """Convert measured or reconstructed joint14 to the common ARX head-frame input."""
        joints = np.array(vector, dtype=np.float32)
        state = {}
        poses = []
        for i, side in enumerate(SIDES):
            part = vector[7 * i : 7 * i + 7]
            tcp = self.kin.flange_pose(side, part[:6])
            tcp[:3] += 0.145 * _quaternion_matrix(tcp[3:])[:, 0]
            joints[7 * i + 6] = training_opening(part[6])
            state[side + "_arm_joint_state"] = joints[7 * i : 7 * i + 6]
            state[side + "_ee_pose"] = tcp.astype(np.float32)
            state[side + "_ee_joint_state"] = joints[7 * i + 6 : 7 * i + 7]
            poses.append(head_pose(tcp, self.camera))
        return (joints, torch.cat(poses)), state

    def observe(self, packet):
        vector = measured_vector(packet)
        if self.frame == 0:
            self.pitch = (
                infer_head_pitch(packet["images"]["cam_high"])[0] if self.setting == "auto" else self.setting
            )
            self.camera = camera_transform(self.pitch)
        else:
            if self.plan is None:
                raise RuntimeError("Missing previous action plan")
            # Anchor the estimated states to the next measured boundary.
            # Never feed the fitted 120 Hz target or preload back into MeM.
            residual = vector - self.plan[-1]
            for i in range(1, HORIZON):
                row = self.plan[i - 1] + (i / HORIZON) * residual
                self.measured.append(self.measurement(row)[0])
            self.plan = None
        current, self.state = self.measurement(vector)
        self.measured.append(current)
        self.current = current
        self.heads[self.frame] = packet["images"]["cam_high"].copy()
        self.heads = {t: x for t, x in self.heads.items() if t == 0 or t >= self.frame - WINDOW}

    def batch(self, packet, tokenizer, stats, processor, device="cuda"):
        step = self.frame
        # Only retain available real images on the 1 Hz grid plus episode start.
        indices = [t for t in self.heads if t < step and (t == 0 or (step - t) % FPS == 0)]
        views = [self.heads[t] for t in indices] + [packet["images"][k] for k in CAMERAS]
        batch = History.encode(
            [np.moveaxis(v, 0, -1) for v in views],
            indices,
            packet["task"],
            step,
            self.measured,
            tokenizer,
            stats,
            processor,
            device,
            fps=FPS,
            format_prompt=prompt,
        )
        # Match the recorded float32 timestamps used by StaticMemoryV3.
        n = len(self.measured) - 1
        times = torch.arange(step - n, step + 1, dtype=torch.float64).div_(FPS).float()
        batch.key_states_age_s[0, :n] = times[-1] - times[:-1]
        return batch

    def remember_plan(self, native):
        q = np.array(native, dtype=float, copy=True)
        if q.shape != (HORIZON, 14) or not np.isfinite(q).all():
            raise ValueError("Invalid nominal IK plan")
        q[:, [6, 13]] = (44 * np.clip(q[:, [6, 13]], 0.0, 1.0) + 10) / 54
        self.plan = q
        self.frame += HORIZON
