# Copyright (C) 2026 Ola Dimensions.
# Licensed under Apache-2.0.

"""Restore the packed Mona inference checkpoint. See LICENSE and NOTICE."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.modeling_utils import no_init_weights

from .actions import build_action_mask, validate_quantiles, validate_stats


def load_model(directory, device, processor, revision=None):
    from .network import Sampler

    root = Path(directory)
    cfg = json.loads((root / "runtime.json").read_text())
    with no_init_weights():
        model = Sampler(processor, revision=revision)
    weights = load_file(str(root / "weights.safetensors"))
    # Keep the evaluated GEMM dimensions and RNG stream. Unsupported coordinates
    # are zero at the inputs and masked away at the output.
    lo, hi = validate_quantiles(cfg["q01"], cfg["q99"])
    state = torch.as_tensor(hi[0] > lo[0])
    action = torch.as_tensor(build_action_mask(1)[0]).bool()
    for key, dim, channels in (
        ("state_input.layers.0.weight", 1, state),
        ("action_input.layers.0.weight", 1, action),
        ("readout.layers.2.weight", 0, action),
    ):
        packed = weights[key]
        idx = channels.nonzero().flatten()
        if packed.shape[dim] != len(idx):
            raise ValueError(f"Incompatible channel mask for {key}")
        size = list(packed.shape)
        size[dim] = channels.numel()
        weights[key] = packed.new_zeros(size).index_copy_(dim, idx, packed)
    # The processor always produces 14 x 20 patches. Restore exactly the
    # position rows reached by bilinear interpolation of the 48 x 48 table.
    if cfg["image_size"] != [320, 224] or model.encoder.visual.config.patch_size != 16:
        raise ValueError("Expected a fixed 320 x 224 image and 16-pixel patches")

    def used_axis(n):
        points = torch.linspace(0, 47, n)
        return torch.cat((points.floor(), points.ceil())).long().unique()

    rows = (used_axis(14)[:, None] * 48 + used_axis(20)).flatten()
    name = "encoder.visual.pos_embed.weight"
    table = weights[name]
    full_shape = model.encoder.visual.pos_embed.weight.shape
    if table.shape != (rows.numel(), full_shape[1]):
        raise ValueError(f"Incompatible position embedding shape {table.shape}")
    weights[name] = table.new_zeros(full_shape).index_copy_(0, rows, table)
    model.load_state_dict(weights, strict=True, assign=True)
    return cfg, model.eval().to(device=device, dtype=torch.bfloat16)


def load_stats(cfg, device):
    mean, std = validate_stats(cfg["mean"], cfg["std"], cfg["action_length"])
    low, high = validate_quantiles(cfg["q01"], cfg["q99"])
    return tuple(
        torch.as_tensor(v, device=device)
        for v in (mean, std, low, high, build_action_mask(cfg["action_length"]))
    )
