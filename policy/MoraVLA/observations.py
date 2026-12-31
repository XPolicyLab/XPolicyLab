from collections import deque
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
VIEWS = ("Head camera", "Left wrist camera", "Right wrist camera")
FPS = 25
WINDOW = 20 * FPS
COS = np.sqrt(0.75)
HEAD_TO_ENV = np.array([[1, 0, 0, 0], [0, COS, -0.5, -0.41], [0, 0.5, COS, 1.308], [0, 0, 0, 1]], np.float32)
ENV_TO_CAMERA = torch.from_numpy(np.diag(np.array([1, -1, -1, 1], np.float32)) @ np.linalg.inv(HEAD_TO_ENV))


def head_pose(pose):
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-6:
        raise ValueError("Invalid end effector pose")
    w, x, y, z = pose[3:] / np.linalg.norm(pose[3:])
    col1 = torch.tensor([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], dtype=torch.float32)
    col2 = torch.tensor([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], dtype=torch.float32)
    first = F.normalize(col1, dim=0)
    second = F.normalize(col2 - (first * col2).sum() * first, dim=0)
    rotation = ENV_TO_CAMERA[:3, :3]
    position = rotation @ torch.tensor(pose[:3]) + ENV_TO_CAMERA[:3, 3]
    return torch.cat([position, rotation @ first, rotation @ second])


def normalize(rows, stats, *, joint=False):
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)
    return (rows - mean) / (torch.where(std > 1e-6, std, 1.0) if joint else std + 1e-6)


def states(measurements, stats):
    joints, poses = zip(*measurements)
    normalized = normalize(torch.from_numpy(np.stack(joints)), stats["observation.state"], joint=True)
    eef = torch.stack(poses).reshape(-1, 2, 9)
    pose_grip = torch.cat((eef, torch.zeros(len(joints), 2, 1)), dim=-1)
    head = normalize(pose_grip.flatten(1), stats["observation.states.eef"]).view(-1, 2, 10)
    result = torch.zeros(len(joints), 3, 50)
    result[:, :2, :9] = head[:, :, :9]
    result[:, :2, [12, 16]] = 1.0
    result[:, :2, 18:24] = normalized.view(-1, 2, 7)[:, :, :6]
    result[:, :2, 25] = normalized.view(-1, 2, 7)[:, :, 6]
    return result.flatten(1)


def image_tokens(count):
    return "<|vision_start|>" + "<|image_pad|>" * count + "<|vision_end|>"


def prompt(instruction, step, grids, tokenizer):
    text = (
        "<|im_start|>system\nYou are a robot control model.\n<|im_end|>\n\n"
        "<|im_start|>user\nEmbodiment: ARX X5\nAction: joint_eef\n\n"
        f"Instruction:\n{instruction}\n\nObservation:\n\n"
    )
    counts = (grids.prod(-1) // 4).tolist()
    start = len(text)
    if step:
        text += "History:\n<|history_start|>\n"
        text += f"Episode start, head camera, {step / FPS:g} s before: {image_tokens(counts[0])}\n"
        first = max(0, step - WINDOW)
        for t in range(first, step):
            if t and (step - t) % FPS == 0:
                text += f"Head camera, {(step - t) // FPS} s before: {image_tokens(16)}\n"
            if t == first or (step - t) % FPS == 0:
                group = (step - t) % FPS or FPS
                text += "States: " + "<|fim_pad|>" * ((group + 4) // 5) + "\n"
        text += "<|history_end|>\n\n"
    stop = len(text)
    text += "Current:\n<|current_observation|>\n"
    for view, count in zip(VIEWS, counts[-3:], strict=True):
        text += f"{view}: {image_tokens(count)}\n"
    text += "\n<|proprio_start|>\n<|proprio_end|>\n<|im_end|>\n<|im_start|>assistant\n"
    encoding = tokenizer.encode(text, add_special_tokens=False)
    ids = torch.tensor([encoding.ids])
    if ids.shape[1] > 4096:
        raise ValueError("MoraVLA prompt exceeds 4096 tokens")
    span = [encoding.char_to_token(start), encoding.char_to_token(stop)] if step else [0, 0]
    insertion = encoding.char_to_token(text.rindex("<|proprio_end|>"))
    if insertion is None or encoding.ids[insertion] != tokenizer.token_to_id("<|proprio_end|>"):
        raise ValueError("Missing current-state token boundary")
    return ids, torch.tensor([span]), torch.tensor([insertion])


class History:
    def __init__(self, schema):
        self.schema = schema
        self.step = -1
        self.measured = deque(maxlen=WINDOW + 1)
        self.heads = {}
        self.instruction = None

    @staticmethod
    def prepare(obs, schema):
        instruction = obs.get("instruction") or obs.get("instructions")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Missing instance instruction")

        state = obs["state"]
        values = []
        for key, width in schema.items():
            value = np.asarray(state[key], dtype=np.float32).reshape(-1)
            if value.size != width or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key}")
            values.append(value.clip(0, 1) if key.endswith("_ee_joint_state") else value)
        joints = np.concatenate(values)
        poses = torch.cat([head_pose(state[side + "_ee_pose"]) for side in ("left", "right")])
        views = tuple(np.asarray(obs["vision"][key]["color"]) for key in CAMERAS)
        if any(v.shape != (480, 640, 3) or v.dtype != np.uint8 for v in views):
            raise ValueError("Expected three 640x480 RGB uint8 images")
        return instruction.strip(), joints, poses, tuple(view.copy() for view in views)

    def record(self, obs):
        self.append(self.prepare(obs, self.schema))

    def append(self, measurement):
        self.instruction, joints, poses, views = measurement
        self.step += 1
        self.measured.append((joints, poses))
        self.joints = joints
        self.current = views
        self.heads[self.step] = views[0]
        if self.step > WINDOW + 1:
            self.heads.pop(self.step - WINDOW - 1)

    def batch(self, tokenizer, stats, image_processor, device="cuda"):
        step = self.step
        if step < 0:
            raise ValueError("No observations since reset")
        indices = [0] if step else []
        indices.extend(t for t in range(step - min(20, step // FPS) * FPS, step, FPS) if t > 0)
        views = [self.heads[t] for t in indices] + list(self.current)
        rgb = torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2).float() / 255.0
        resized = F.interpolate(rgb, size=(360, 480), mode="bilinear", align_corners=False).clamp(0, 1)
        processed = image_processor(resized, do_rescale=False, return_tensors="pt")
        grids = processed.image_grid_thw
        compress = torch.zeros(len(views), dtype=torch.bool)
        compress[1 : len(indices)] = True
        positions = grids.clone()
        positions[compress] = torch.tensor([1, 8, 8], dtype=positions.dtype)
        ids, span, insertion = prompt(self.instruction, step, positions, tokenizer)
        history = states(self.measured, stats)
        n = len(history) - 1
        past = torch.zeros(600, 150)
        past[:n] = history[:-1]
        ages = torch.zeros(600)
        ages[:n] = torch.arange(n, 0, -1) / FPS
        patches = torch.full((120, 5), -1, dtype=torch.long)
        if n:
            width = (n + 4) // 5
            patches[:width].view(-1)[-n:] = torch.arange(n)
        valid = torch.zeros((1, 3, 50), dtype=torch.bool)
        valid[:, :2, :24] = True
        valid[:, :2, 25] = True
        valid = valid.flatten(1)
        fields = dict(
            pixel_values=processed.pixel_values[None],
            image_grid_thw=grids[None],
            position_grid_thw=positions[None],
            image_compression_mask=compress[None],
            lang_tokens=ids,
            lang_masks=torch.ones_like(ids),
            state=history[-1:],
            state_valid_mask=valid,
            state_observation_offset_seconds=torch.zeros(1),
            state_token_insert_index=insertion,
            action_availability_mask=valid[:, None, :].expand(-1, 50, -1),
            action_expert_position_anchor_index=torch.tensor([ids.size(1) - 1]),
            key_states=past[None],
            key_states_mask=(torch.arange(600) < n)[None],
            key_states_age_s=ages[None],
            memory_token_span=span,
            key_state_patch_indices=patches[None],
            prefix_memory_mask=torch.tensor([step > 0]),
        )
        return SimpleNamespace(**{k: v.to(device) for k, v in fields.items()})
