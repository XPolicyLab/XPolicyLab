# Copyright (C) 2026 Xiaomi Corporation.
# Modified by Ola Dimensions.
# Licensed under Apache-2.0.

"""Mona action sampler."""

import torch
from torch import nn
from transformers import Qwen3VLConfig, Qwen3VLModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

from .actions import ACTION_DIM, STATE_DIM
from .cache import prepare_cache
from .layers import HIDDEN_SIZE, MODULATION_COUNT, DiT, Projector, TimestepEmbedder


class Sampler(nn.Module):
    def __init__(self, processor_path, revision=None):
        super().__init__()
        config = Qwen3VLConfig.from_pretrained(processor_path, revision=revision)
        self.encoder = Qwen3VLModel._from_config(
            config, attn_implementation="flash_attention_2", dtype=torch.bfloat16
        )
        prepare_cache(self.encoder.language_model)
        self.decoder = DiT()
        self.state_input = Projector(STATE_DIM, HIDDEN_SIZE, hidden_dim=HIDDEN_SIZE)
        self.action_input = Projector(ACTION_DIM, HIDDEN_SIZE, hidden_dim=HIDDEN_SIZE)
        self.readout = Projector(HIDDEN_SIZE, ACTION_DIM, hidden_dim=HIDDEN_SIZE)
        self.clock = TimestepEmbedder(HIDDEN_SIZE)
        self.modulation = Projector(
            HIDDEN_SIZE, MODULATION_COUNT * HIDDEN_SIZE, bias=True
        )
        self.rotation = Qwen3VLTextRotaryEmbedding(self.encoder.config.text_config)
        self.start = nn.Embedding(1, HIDDEN_SIZE)

    @torch.inference_mode()
    def generate(self, inputs):
        batch = {
            k: v.bfloat16()
            if isinstance(v, torch.Tensor) and v.dtype == torch.float32
            else v
            for k, v in inputs.items()
        }
        template = batch.pop("action")
        mask = batch.pop("action_mask")
        state = batch.pop("state")
        coords, _ = self.encoder.get_rope_index(
            batch["input_ids"],
            batch["image_grid_thw"],
            attention_mask=batch["attention_mask"],
        )
        context = self.encoder(**batch, use_cache=True, position_ids=coords)
        cache = list(context.past_key_values)
        b, horizon, _ = template.shape
        length = 1 + state.shape[1] + horizon
        positions = (
            torch.arange(length, device=template.device).view(1, 1, -1).repeat(3, b, 1)
        )
        positions += coords.max(dim=-1).values[..., None] + 1
        positions[:, :, -horizon:] += 10
        rotation = self.rotation(template, positions)
        visible = batch["attention_mask"][:, None, :].expand(-1, length, -1)
        causal = torch.ones(b, length, length, device=template.device).tril()
        attention = torch.cat([visible, causal], dim=-1)[:, None].bool()
        prefix = [self.start.weight[None].repeat(b, 1, 1), self.state_input(state)]
        sample = torch.randn_like(template)
        for step in range(5):
            t = sample.new_ones(b) * step / 5
            scale = self.modulation(self.clock(t * 1000)).view(
                -1, MODULATION_COUNT, HIDDEN_SIZE
            )
            tokens = torch.cat(
                [*prefix, self.action_input(sample * mask)], dim=1
            ).contiguous()
            hidden = self.decoder(tokens, cache, attention, rotation, scale)
            sample = sample + self.readout(hidden[:, -horizon:]) * 0.2
        return sample
