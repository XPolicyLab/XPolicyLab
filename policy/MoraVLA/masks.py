from __future__ import annotations

import torch


def make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    if pad_masks.ndim != 2:
        raise ValueError(f"pad_masks must have shape [B, L], got {tuple(pad_masks.shape)}")
    if att_masks.ndim != 2:
        raise ValueError(f"att_masks must have shape [B, L], got {tuple(att_masks.shape)}")
    if pad_masks.shape != att_masks.shape:
        raise ValueError(
            f"pad_masks and att_masks must match, got {tuple(pad_masks.shape)} and {tuple(att_masks.shape)}"
        )

    cumulative_attention = torch.cumsum(att_masks, dim=1)
    causal_visibility = cumulative_attention[:, None, :] <= cumulative_attention[:, :, None]
    physical_visibility = pad_masks[:, None, :] * pad_masks[:, :, None]
    return causal_visibility & physical_visibility


__all__ = ["make_att_2d_masks"]
