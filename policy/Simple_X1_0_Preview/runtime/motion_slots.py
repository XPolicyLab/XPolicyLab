from __future__ import annotations

import torch


def scatter_motion_features(embeddings, slots, features, motion_mask, *, non_blocking=False):
    """Write into the caller's cloned embeddings using the existing slot mask.

    Prepared batches already carry the mask on CPU. Resolve its integer
    positions there before transferring them. GPU masks remain supported.
    Invalid slots (including -1) are never written.
    """
    selected = motion_mask.to(dtype=torch.bool).reshape(-1).nonzero().flatten()
    selected = selected.to(device=embeddings.device, non_blocking=non_blocking)
    rows = selected.div(slots.shape[1], rounding_mode="floor")
    columns = slots.reshape(-1).index_select(0, selected)
    embeddings[rows, columns] = features.flatten(0, 1).index_select(0, selected)
    return embeddings
