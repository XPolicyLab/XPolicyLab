# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License; see LICENSE.
"""Wan video expert with three-view mosaic history and directed temporal keys."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from wax.model.modules.mot_model.mot import MoTExpertState, MoTTokenLayout
from wax.model.modules.mot_model.temporal_rope import temporal_frequencies
from wax.model.modules.world_model.WanMoT import WanVideoDiT


class WanMemoryVideoDiT(WanVideoDiT):
    """Add history after loading native Wan weights; preserve native parameter names."""

    bidirectional_cross_rotary = False

    def prepare(self, *args, history_context=None, **kwargs) -> MoTExpertState:
        state = super().prepare(*args, **kwargs)
        if history_context is None:
            raise ValueError("Memory video expert requires request-local history, including empty history")
        batch, length, _ = state.tokens.shape
        frames, height, width = state.payload["grid_size"]
        if (height, width) != self.history_packing.grid_shape:
            raise ValueError("WAXMemory requires 384x320 piper_mosaic video for history and current/future frames")
        packed = self.history_packing(
            history_context,
            state.tokens,
            cross_time_scale=self.cross_temporal_history_scale,
        )
        tokens, freqs, valid = packed[:3]
        history_length = tokens.shape[1]
        original_valid = state.layout.valid_mask
        original_frames = state.layout.frame_ids
        groups = {
            "history": F.pad(valid, (0, length)),
            "video": F.pad(original_valid, (history_length, 0)),
        }
        for name, condition in (("current", original_frames == 0), ("future", original_frames != 0)):
            groups[name] = F.pad(original_valid & condition, (history_length, 0))
        payload = dict(state.payload)
        native = payload["freqs"].unsqueeze(0).expand(batch, -1, -1, -1)
        payload["freqs"] = torch.cat((freqs, native), dim=1)
        payload["history_length"] = history_length
        if self.cross_temporal_history_scale is not None:
            positions = torch.tensor(
                self.cross_temporal_positions[:frames], device=state.tokens.device, dtype=torch.float32
            )
            cross = temporal_frequencies(positions, self.attn_head_dim)
            cross = cross[:, None, None].expand(frames, height, width, -1).reshape(length, 1, -1)
            payload["cross_freqs"] = torch.cat((packed[3], cross[None].expand(batch, -1, -1, -1)), dim=1)
            payload["cross_query_rope"] = self.bidirectional_cross_rotary
        for key in ("t_mod", "head_t_mod", "context_mask"):
            value = payload[key]
            payload[key] = torch.cat((value[:, :1].expand(-1, history_length, *value.shape[2:]), value), dim=1)
        layout = MoTTokenLayout(
            groups=groups,
            valid_mask=torch.cat((valid, original_valid), dim=1),
            frame_ids=F.pad(original_frames, (history_length, 0), value=-1),
        )
        return MoTExpertState(tokens=torch.cat((tokens, state.tokens), dim=1), layout=layout, payload=payload)

    def mot_finalize(self, state: MoTExpertState) -> torch.Tensor:
        start = state.payload["history_length"]
        payload = dict(state.payload)
        payload["head_t_mod"] = payload["head_t_mod"][:, start:]
        return super().mot_finalize(MoTExpertState(tokens=state.tokens[:, start:], layout=state.layout, payload=payload))
