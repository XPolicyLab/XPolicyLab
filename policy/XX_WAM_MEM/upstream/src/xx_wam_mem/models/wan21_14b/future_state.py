"""Training-only EE16 readout of predicted clean future video latents."""
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

POSITION = (0, 1, 2, 8, 9, 10)
QUATERNION = (3, 4, 5, 6, 11, 12, 13, 14)
GRIPPER = (7, 15)
OFFSETS = (4, 8, 12, 16, 20, 24, 28, 32)
DEFAULTS = dict(enabled=False, width=256, layers=2, heads=8, ffn_dim=1024,
                loss_weight=0.1, warmup_steps=200, learning_rate=1e-4,
                stats_path=None)


def head_config(value=None):
    config = {**DEFAULTS, **dict(value or {})}
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown future_state_head options: {sorted(unknown)}")
    if not isinstance(config['enabled'], bool):
        raise ValueError('future_state_head.enabled must be a boolean')
    for key in ("width", "layers", "heads", "ffn_dim"):
        if int(config[key]) != config[key] or int(config[key]) <= 0:
            raise ValueError(f"future_state_head.{key} must be a positive integer")
        config[key] = int(config[key])
    if config['width'] % config['heads']:
        raise ValueError("future_state_head.width must be divisible by heads")
    for key in ("loss_weight", "learning_rate"):
        config[key] = float(config[key])
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"Invalid future_state_head.{key}")
    if config['learning_rate'] == 0:
        raise ValueError("future_state_head.learning_rate must be positive")
    if int(config['warmup_steps']) != config['warmup_steps'] or config['warmup_steps'] < 0:
        raise ValueError("future_state_head.warmup_steps must be a nonnegative integer")
    config['warmup_steps'] = int(config['warmup_steps'])
    return config


def head_enabled(config):
    return bool(config['enabled']) and config['loss_weight'] > 0


def load_statistics(path):
    if not path or not Path(path).is_file():
        raise ValueError("Missing future_state_stats.json; run prepare-future-state and select its data directory")
    stats = json.loads(Path(path).read_text())
    for key in ('position_mean', 'position_std'):
        values = torch.tensor(stats[key], dtype=torch.float32)
        if values.shape != (6,) or not torch.isfinite(values).all():
            raise ValueError(f"Invalid future state {key}")
    if min(stats['position_std']) <= 0:
        raise ValueError("Future state position scales must be positive")
    return stats


class FutureStateHead(nn.Module):
    """Four native-time queries per future latent group; no state conditioning."""

    def __init__(self, config, statistics):
        super().__init__()
        self.config = dict(config)
        self.statistics = statistics
        width = config['width']
        self.input_projection = nn.Linear(16, width)
        self.spatial_projection = nn.Linear(2, width)
        self.time_projection = nn.Linear(1, width)
        self.queries = nn.Parameter(torch.randn(4, width) * 0.02)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(width, config['heads'], config['ffn_dim'],
                                       dropout=0, activation='gelu', batch_first=True,
                                       norm_first=True)
            for _ in range(config['layers'])
        ])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 16))
        # Start rotations near identity; avoid the singular zero-quaternion origin.
        with torch.no_grad():
            self.output[-1].bias.zero_()
            self.output[-1].bias[[3, 11]] = 1
            self.output[-1].bias[[7, 15]] = 0.5

    def forward(self, latents):
        if latents.ndim != 5 or latents.shape[1:3] != (16, 2):
            raise ValueError("FutureStateHead requires [B,16,2,H,W] future latents")
        batch, _, _, height, width = latents.shape
        # Match DeepSpeed's parameter dtype for the small readout. Geometry below
        # is always FP32, including statistics kept as serialized Python floats.
        dtype = self.input_projection.weight.dtype
        tokens = latents.permute(0, 2, 3, 4, 1).reshape(batch * 2, height * width, 16)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, height, device=latents.device),
                                torch.linspace(-1, 1, width, device=latents.device), indexing='ij')
        grid = torch.stack((xx, yy), -1).reshape(height * width, 2).to(dtype)
        memory = self.input_projection(tokens.to(dtype)) + self.spatial_projection(grid)
        times = latents.new_tensor(OFFSETS).reshape(2, 4, 1).to(dtype) / 32
        queries = self.queries[None] + self.time_projection(times)
        queries = queries[None].expand(batch, -1, -1, -1).reshape(batch * 2, 4, -1)
        for layer in self.layers:
            queries = layer(queries, memory)
        state = self.output(queries).reshape(batch, 8, 16).float()
        mean = state.new_tensor(self.statistics['position_mean'])
        scale = state.new_tensor(self.statistics['position_std'])
        # Avoid in-place edits of the tensor used to compute normalized rotations.
        position = state[..., list(POSITION)] * scale + mean
        quaternion = F.normalize(state[..., list(QUATERNION)].reshape(batch, 8, 2, 4), dim=-1, eps=1e-6)
        return torch.cat((position[..., :3], quaternion[..., 0, :], state[..., 7:8],
                          position[..., 3:], quaternion[..., 1, :], state[..., 15:16]), -1)


def state_loss(prediction, target, valid, position_std):
    """Equal semantic weights, per-sample valid-time means, FP32 geometry."""
    prediction, target = prediction.float(), target.float()
    valid = valid.bool()
    # Invalid values cannot contaminate a loss through NaN * zero.
    prediction = torch.where(valid[..., None], prediction, torch.zeros_like(prediction))
    target = torch.where(valid[..., None], target, torch.zeros_like(target))
    scale = prediction.new_tensor(position_std)
    delta = prediction[..., list(POSITION)] - target[..., list(POSITION)]
    position = F.smooth_l1_loss(delta / scale, torch.zeros_like(delta), reduction='none').mean(-1)
    qp = F.normalize(prediction[..., list(QUATERNION)].reshape(*valid.shape, 2, 4), dim=-1, eps=1e-6)
    qt = F.normalize(target[..., list(QUATERNION)].reshape(*valid.shape, 2, 4), dim=-1, eps=1e-6)
    dot = (qp * qt).sum(-1).clamp(-1, 1)
    rotation = (1 - dot.square()).mean(-1)
    gripper = F.smooth_l1_loss(prediction[..., list(GRIPPER)], target[..., list(GRIPPER)],
                              reduction='none').mean(-1)

    def reduce(values):
        return ((values * valid).sum(-1) / valid.sum(-1).clamp_min(1)).mean()

    parts = dict(position=reduce(position), rotation=reduce(rotation), gripper=reduce(gripper))
    diagnostics = dict(position_mae=reduce(delta.abs().mean(-1)),
                       rotation_deg=reduce(2 * torch.acos(dot.detach().abs()).mean(-1) * (180 / math.pi)),
                       gripper_mae=reduce((prediction[..., list(GRIPPER)] - target[..., list(GRIPPER)]).abs().mean(-1)))
    return sum(parts.values()), {**parts, **diagnostics}


def auxiliary_loss(head, noisy_video, predicted_flow, timestep, num_timesteps, sample, optimizer_step):
    if noisy_video.shape[2] != 5:
        raise ValueError("Future state supervision requires the history9 + future8 video recipe")
    offsets = sample['future_offsets'].to(noisy_video.device)
    if offsets.shape != (noisy_video.shape[0], 8) or not torch.all(offsets == offsets.new_tensor(OFFSETS)):
        raise ValueError("Future state offsets must be [4,8,...,32]")
    target = sample['future_state'].to(device=noisy_video.device, dtype=torch.float32)
    state_pad = sample['future_state_is_pad']
    image_pad = sample['image_is_pad']
    if target.shape != (noisy_video.shape[0], 8, 16) or state_pad.shape != target.shape[:2]:
        raise ValueError("Future state label/mask shapes must be [B,8,16] / [B,8]")
    if image_pad.shape != (noisy_video.shape[0], 17):
        raise ValueError('Future state supervision requires image padding shape [B,17]')
    valid = ~state_pad.to(device=noisy_video.device, dtype=torch.bool)
    valid = valid & ~image_pad[:, 9:17].to(device=noisy_video.device, dtype=torch.bool)
    sigma = timestep.float().reshape(-1, 1, 1, 1, 1) / float(num_timesteps)
    clean = noisy_video[:, :, 3:].float() - sigma * predicted_flow[:, :, 3:].float()
    # A fully padded latent group is excluded even as a readout input.
    group_valid = valid.reshape(-1, 2, 4).any(-1)[:, None, :, None, None]
    clean = torch.where(group_valid, clean, torch.zeros_like(clean))
    predicted_state = head(clean)
    loss, metrics = state_loss(predicted_state, target, valid, head.statistics['position_std'])
    warmup = head.config['warmup_steps']
    ramp = min(max(float(optimizer_step), 0) / warmup, 1.) if warmup else 1.
    weighted = loss * (head.config['loss_weight'] * ramp)
    metrics = {f'future_state/{key}': float(value.detach()) for key, value in metrics.items()}
    metrics.update({'future_state/loss': float(loss.detach()),
                    'future_state/weighted_loss': float(weighted.detach()),
                    'future_state/ramp': ramp, 'future_state/valid_count': float(valid.sum())})
    return weighted, metrics


def training_signature(config):
    if not head_enabled(config):
        return None
    value = {key: val for key, val in config.items() if key != 'stats_path'}
    value['statistics'] = load_statistics(config['stats_path'])
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
