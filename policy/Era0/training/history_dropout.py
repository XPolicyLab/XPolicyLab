'Training-only removal of valid past frames, before visual encoding.'
from __future__ import annotations

import math

import torch

MASK_KEY = "observation.images.history_mask"

def validate_history_dropout(full_probability, partial_probability):
    full, partial = float(full_probability), float(partial_probability)
    if (not math.isfinite(full) or not math.isfinite(partial)
            or full < 0 or partial < 0 or full + partial > 1):
        raise ValueError("History dropout probabilities must be finite, nonnegative and sum to <=1.")
    return full, partial

def dropout_history_batch(batch, *, full_probability=0.0,
                          partial_probability=0.0, rank=0):
    'Return a shallow batch copy with only the CPU validity mask changed.'
    full, partial = validate_history_dropout(full_probability, partial_probability)
    if full + partial == 0:
        return batch
    mask = batch.get(MASK_KEY)
    if not isinstance(mask, torch.Tensor) or mask.ndim != 3:
        raise ValueError("History dropout requires [B,V,K] history_mask metadata.")
    if mask.dtype != torch.bool:
        raise ValueError("History dropout requires boolean history_mask.")

    mask = mask.detach().cpu()
    seed = int(torch.randint(0, 2**62, ()).item())
    generator = torch.Generator().manual_seed((seed + int(rank) * 1000003) % (2**63 - 1))
    category = torch.rand(mask.shape[0], generator=generator)
    changed = mask.clone()
    for index in range(mask.shape[0]):
        past = mask[index, :, :-1].reshape(-1).nonzero().flatten()
        count = past.numel()
        if category[index] < full:
            changed[index, :, :-1] = False
        elif category[index] < full + partial and count >= 2:
            remove_count = int(torch.randint(1, count, (), generator=generator))
            removed = past[torch.randperm(count, generator=generator)[:remove_count]]

            width = mask.shape[-1] - 1
            changed[index, removed // width, removed % width] = False
    result = dict(batch)
    result[MASK_KEY] = changed
    size_key = "observation.images.history_size"
    if isinstance(batch.get(size_key), torch.Tensor):

        result[size_key] = batch[size_key].detach().cpu()
    return result
