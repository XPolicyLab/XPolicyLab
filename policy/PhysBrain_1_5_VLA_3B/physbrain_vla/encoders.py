# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) StarVLA Team.
#
# Positional encoding and swish are derived from NVIDIA GR00T through starVLA
# under Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0
# ActionEncoder and MLP are derived from starVLA under the MIT license:
# https://github.com/starVLA/starVLA/blob/main/LICENSE
# Adapted for FP32 action encoding and decoding.

import math
import torch
from torch import nn
from torch.nn import functional as F
from .dit import KVCondition

def swish(x):
    return x * torch.sigmoid(x)

class SinusoidalPositionalEncoding(nn.Module):
    """
    Produces a sinusoidal encoding of shape (B, T, w)
    given timesteps of shape (B, T).
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps):
        # timesteps: shape (B, T)
        # We'll compute sin/cos frequencies across dim T
        timesteps = timesteps.float()  # ensure float

        B, T = timesteps.shape
        device = timesteps.device

        half_dim = self.embedding_dim // 2
        # typical log space frequencies for sinusoidal encoding
        exponent = -torch.arange(half_dim, dtype=torch.float, device=device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        # Expand timesteps to (B, T, 1) then multiply
        freqs = timesteps.unsqueeze(-1) * exponent.exp()  # (B, T, half_dim)

        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        enc = torch.cat([sin, cos], dim=-1)  # (B, T, w)

        return enc

class MLP(nn.Module):

    def __init__(self, input_dim, hidden_dim=1024, output_dim=2048):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = F.relu(F.linear(x.float(), self.layer1.weight.float(), self.layer1.bias.float()))
            return F.linear(h, self.layer2.weight.float(), self.layer2.bias.float())

class ActionEncoder(nn.Module):

    def __init__(self, action_dim, hidden_size=1024):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        with torch.autocast(device_type=actions.device.type, enabled=False):
            (B, T, _) = actions.shape
            if timesteps.ndim == 1:
                timesteps = timesteps[:, None].expand(-1, T)
            a_emb = F.linear(actions.float(), self.layer1.weight.float(), self.layer1.bias.float())
            tau_emb = self.pos_encoding(timesteps).float()
            x = swish(F.linear(torch.cat([a_emb, tau_emb], -1), self.layer2.weight.float(), self.layer2.bias.float()))
            x = F.linear(x, self.layer3.weight.float(), self.layer3.bias.float())
        return x.to(self.layer3.weight.dtype)



def _time_encoding(positions, dim):
    positions = positions.to(torch.float32)[:, None]
    frequencies = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) * (-math.log(10000.0) / dim))
    encoding = torch.zeros(len(positions), dim, dtype=torch.float32, device=positions.device)
    encoding[:, 0::2] = torch.sin(positions * frequencies)
    encoding[:, 1::2] = torch.cos(positions * frequencies)
    return encoding

def prepare_condition(head, layers, history, history_mask, vl_mask):
    """Preserve evaluation-time grouping, masking and FP32 time encoding."""
    device, dtype = layers[0][0].device, layers[0][0].dtype
    b = history.shape[0]
    history = history.to(device=device, dtype=torch.float32)
    history_mask = history_mask.to(device=device, dtype=torch.bool)
    current = history[:, -1:, :]
    history = history[:, :-1, :]
    history_mask = history_mask[:, :-1]
    history = history.masked_fill(~history_mask[..., None], 0)
    grouped = history.reshape(b, head.num_history_tokens,
                              head.frames_per_token * head.history_dim)
    group_valid = history_mask.reshape(b, head.num_history_tokens, head.frames_per_token).any(-1)
    with torch.autocast(device_type=device.type, enabled=False):
        first, last = head.history_encoder[0], head.history_encoder[2]
        encoded = F.silu(F.linear(grouped.float(), first.weight.float(), first.bias.float()))
        encoded = F.linear(encoded, last.weight.float(), last.bias.float())
    head._history_time_fp32 = head._history_time_fp32.to(device=device)
    encoded = encoded + head._history_time_fp32
    encoded = encoded.masked_fill(~group_valid[..., None], 0).to(dtype)
    # Encode the current state as a separate token.
    with torch.autocast(device_type=device.type, enabled=False):
        first, last = head.current_state_encoder[0], head.current_state_encoder[2]
        current_encoded = F.silu(F.linear(current, first.weight.float(), first.bias.float()))
        current_encoded = F.linear(current_encoded, last.weight.float(), last.bias.float())
    current_encoded = current_encoded + _time_encoding(torch.zeros(1, device=device), current_encoded.shape[-1])
    encoded = torch.cat([encoded, current_encoded.to(dtype)], dim=1)
    group_valid = torch.cat([group_valid, torch.ones((b, 1), device=device, dtype=torch.bool)], dim=1)
    if vl_mask is None:
        vl_mask = torch.ones((b, layers[0][0].shape[2]), device=device, dtype=torch.bool)
    mask = torch.cat([vl_mask.bool(), group_valid], dim=1)[:, None, :]
    return [KVCondition(k, v, encoded) for k, v in layers], mask
