from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

VIEWS = ("Head camera", "Left wrist camera", "Right wrist camera")


def head_pose(pose, world_to_camera):
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-6:
        raise ValueError("Invalid end effector pose")
    w, x, y, z = pose[3:] / np.linalg.norm(pose[3:])
    col1 = torch.tensor([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], dtype=torch.float32)
    col2 = torch.tensor([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], dtype=torch.float32)
    first = F.normalize(col1, dim=0)
    second = F.normalize(col2 - (first * col2).sum() * first, dim=0)
    rotation = world_to_camera[:3, :3]
    position = rotation @ torch.tensor(pose[:3]) + world_to_camera[:3, 3]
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


class History:
    @staticmethod
    def encode(views, indices, instruction, step, measurements, tokenizer, stats, image_processor, device,
               *, fps, format_prompt):
        """Pack RGB observations and up to 600 synchronized states for the shared backbone."""
        rgb = torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2).float() / 255.0
        resized = F.interpolate(rgb, size=(360, 480), mode="bilinear", align_corners=False).clamp(0, 1)
        processed = image_processor(resized, do_rescale=False, return_tensors="pt")
        grids = processed.image_grid_thw
        compress = torch.zeros(len(views), dtype=torch.bool)
        compress[1 : len(indices)] = True
        positions = grids.clone()
        positions[compress] = torch.tensor([1, 8, 8], dtype=positions.dtype)
        ids, span, insertion = format_prompt(instruction, step, positions, tokenizer, indices)
        history = states(measurements, stats)
        n = len(history) - 1
        past = torch.zeros(600, 150)
        past[:n] = history[:-1]
        ages = torch.zeros(600)
        ages[:n] = torch.arange(n, 0, -1) / fps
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
