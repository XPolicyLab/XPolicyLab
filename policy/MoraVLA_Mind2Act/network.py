from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .backbone import Qwen35DualStreamVLAModel
from .masks import make_att_2d_masks
from .vlm_state_tokens import insert_mrope_positions


class MoraVLACore(nn.Module):
    def __init__(self, config, key_state_token_id):
        super().__init__()
        self.backbone = Qwen35DualStreamVLAModel(config, key_state_token_id)

    def _validate_vlm_state_sync(self, batch) -> None:
        offset = getattr(batch, "state_observation_offset_seconds", None)
        if offset is None:
            raise ValueError(
                "vlm_state_tokens is enabled but state_observation_offset_seconds is missing; "
                "the current-state-only path requires an explicit state/image time contract"
            )
        offset = torch.as_tensor(
            offset,
            device=batch.state.device,
            dtype=torch.float32,
        ).reshape(-1)
        if offset.shape != (batch.state.shape[0],):
            raise ValueError(
                "state_observation_offset_seconds must have shape [B], "
                f"got {tuple(offset.shape)} for batch {batch.state.shape[0]}"
            )
        if not bool(torch.isfinite(offset).all()):
            raise ValueError("state_observation_offset_seconds must contain only finite values")
        tolerance = 0.0
        if bool(offset.abs().gt(tolerance).any()):
            maximum = float(offset.abs().max().item())
            raise ValueError(
                "current VLM state must be synchronized with the current observation: "
                f"max |state_offset|={maximum:g}s exceeds tolerance {tolerance:g}s. "
                "Use the current observation for the current-state token."
            )

    def _resolve_vlm_state_insert_indices(
        self,
        batch,
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        self._validate_vlm_state_sync(batch)
        state_valid_mask = getattr(batch, "state_valid_mask", None)
        if state_valid_mask is None:
            raise ValueError(
                "vlm_state_tokens is enabled but state_valid_mask is missing; "
                "provide a validity mask for the measured state"
            )
        state_valid_mask = state_valid_mask.to(
            device=batch.state.device,
            dtype=torch.bool,
        )
        if state_valid_mask.shape != batch.state.shape:
            raise ValueError(
                "state_valid_mask must match state shape "
                f"{tuple(batch.state.shape)}, got {tuple(state_valid_mask.shape)}"
            )
        source_insert = getattr(batch, "state_token_insert_index", None)
        if source_insert is None:
            raise ValueError(
                "vlm_state_tokens is enabled but state_token_insert_index is missing; "
                "provide the position of the current-state token in the prompt"
            )
        source_insert = source_insert.to(device=batch.lang_tokens.device, dtype=torch.long).reshape(-1)
        if source_insert.shape != (batch.lang_tokens.shape[0],):
            raise ValueError(
                "state_token_insert_index must have shape [B], "
                f"got {tuple(source_insert.shape)} for batch {batch.lang_tokens.shape[0]}"
            )
        if bool(source_insert.lt(0).any()) or bool(source_insert.gt(batch.lang_tokens.shape[1]).any()):
            raise ValueError(f"state_token_insert_index must be in [0, {batch.lang_tokens.shape[1]}]")
        valid_lengths = batch.lang_masks.to(dtype=torch.bool).sum(dim=1)
        if bool(source_insert.ge(valid_lengths).any()):
            raise ValueError(
                "state_token_insert_index must point before a valid proprio_end token, "
                f"got {source_insert.tolist()} for valid lengths {valid_lengths.tolist()}"
            )
        state_token_count = 1
        return source_insert, state_token_count, state_valid_mask

    @staticmethod
    def _causal_prefix_block(prefix_pad: torch.Tensor) -> torch.Tensor:
        prefix_len = prefix_pad.shape[1]
        positions = torch.arange(prefix_len, device=prefix_pad.device)
        causal = positions[None, :] <= positions[:, None]
        return prefix_pad[:, None, :] & prefix_pad[:, :, None] & causal

    @staticmethod
    def _without_memory(batch, pad: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        span = getattr(batch, "memory_token_span", None)
        if span is None or span.dtype != torch.long or span.shape != (pad.shape[0], 2):
            raise ValueError("Expected memory_token_span with shape [B, 2] for the history prompt")
        if allowed.shape != pad.shape:
            raise ValueError("action_expert_context_mask must match the expanded prefix")
        start, end = span.to(pad.device).unbind(-1)
        empty = (start == 0) & (end == 0)
        valid = empty | ((start > 0) & (start < end) & (end < pad.sum(-1)))
        insertion = getattr(batch, "state_token_insert_index", None)
        if insertion is not None:
            valid &= end <= insertion.to(pad.device).reshape(-1)
        has_memory = getattr(batch, "prefix_memory_mask", None)
        if has_memory is None or has_memory.shape != (pad.shape[0],):
            raise ValueError(
                "history_to_current_fusion requires prefix_memory_mask [B] to distinguish empty and missing history"
            )
        valid &= has_memory.to(pad.device).bool() == ~empty
        if not valid.all():
            raise ValueError(
                "memory_token_span must be [0,0] for empty history or cover History before Current and proprioception"
            )
        positions = torch.arange(pad.shape[1], device=pad.device)
        memory = (positions >= start[:, None]) & (positions < end[:, None])
        return allowed.bool() & pad.bool() & ~memory

    def _get_prefix_position_ids(
        self,
        batch,
        state_insert_indices: torch.Tensor | None,
        state_token_count: int,
        *,
        source_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pad_masks = getattr(batch, "lang_masks", source_pad)
        if pad_masks is None:
            raise ValueError("lang_masks is required to build prefix position IDs")
        source_positions = self._get_position_ids(
            batch.lang_tokens,
            getattr(batch, "position_grid_thw", None)
            if getattr(batch, "position_grid_thw", None) is not None
            else batch.image_grid_thw,
            pad_masks,
        )
        if state_insert_indices is None:
            return source_positions.clone()
        return insert_mrope_positions(
            source_positions,
            state_insert_indices,
            state_token_count,
        )

    @torch.inference_mode()
    def predict_action(self, batch, initial_noise, *, history_to_current_fusion=True):
        state = batch.state
        shape = (state.shape[0], 50, 150)
        availability_mask = self._align_action_mask(
            getattr(batch, "action_availability_mask", None),
            torch.empty(shape, device=state.device, dtype=torch.float32),
            "action_availability_mask",
        )
        source_insert, state_token_count, state_valid_mask = self._resolve_vlm_state_insert_indices(batch)
        prefix_embs, prefix_pad, prefix_att, state_insert_indices = self.backbone.encode_prefix_with_state(
            batch.pixel_values,
            batch.image_grid_thw,
            batch.lang_tokens,
            batch.lang_masks,
            batch.state,
            state_valid_mask,
            source_insert,
            **self._prefix_memory_kwargs(batch),
        )
        prefix_pos = self._get_prefix_position_ids(
            batch,
            state_insert_indices,
            state_token_count,
        )
        # Prompt-09789 Mind2Act checkpoints allow direct attention to the
        # memory prefix. RoboDojo distills it into current tokens instead.
        expert_context = (
            self._without_memory(batch, prefix_pad, prefix_pad) if history_to_current_fusion else prefix_pad
        )
        max_position_ids = prefix_pos[:, :, -1:]
        prefix_mask_2d = self._causal_prefix_block(prefix_pad)
        context = self.backbone.encode_prefix_cache(
            prefix_embs,
            self._prepare_4d_mask(prefix_mask_2d),
            prefix_pos,
            prefix_pad,
            max_position_ids,
        )

        context = context.for_action(expert_context)
        expert_context = context.pad_mask
        num_slots = 3
        offsets = torch.arange(2, 52, device=state.device).repeat_interleave(num_slots)
        suffix_position_ids = max_position_ids + torch.cat((offsets.new_ones(1), offsets))

        def _denoise(x_t, t):
            if availability_mask is not None:
                x_t = x_t * availability_mask
            suffix_embs, suffix_pad, suffix_att, condition = self.backbone.embed_suffix(state, x_t, t)
            prefix_visible = expert_context[:, None, :].expand(state.shape[0], suffix_embs.shape[1], -1)
            suffix_visible = make_att_2d_masks(suffix_pad, suffix_att)
            mask = self._prepare_4d_mask(torch.cat((prefix_visible, suffix_visible), dim=-1))
            hidden = self.backbone.forward_action_cached(
                suffix_embs, mask, suffix_position_ids, condition, context, suffix_pad=suffix_pad
            )
            token_count = 50 * num_slots
            velocity = self.backbone.action_out_proj(
                hidden[:, -token_count:].to(dtype=self.backbone.action_out_proj.weight.dtype)
            ).reshape(
                state.shape[0],
                50,
                150,
            )
            return velocity if availability_mask is None else velocity * availability_mask

        if tuple(initial_noise.shape) != shape:
            raise ValueError("Invalid initial noise shape")
        x = initial_noise.to(state.device) * availability_mask
        t = torch.ones(state.shape[0], device=state.device)
        for _ in range(10):
            velocity = _denoise(x, t)
            x = x - 0.1 * velocity
            t = t - 0.1
        return (x * availability_mask).cpu().numpy()

    @staticmethod
    def _align_action_mask(mask: torch.Tensor | None, target: torch.Tensor, name: str) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = torch.as_tensor(mask, device=target.device, dtype=target.dtype)
        if mask.ndim == 1:
            mask = mask.view(1, 1, -1).expand(target.shape[0], target.shape[1], -1)
        elif mask.ndim == 2:
            if mask.shape[0] not in (1, target.shape[0]):
                raise ValueError(f"{name} must have shape [D], [B,D], or [B,T,D], got {tuple(mask.shape)}")
            mask = mask[:, None, :].expand(target.shape[0], target.shape[1], -1)
        elif mask.ndim == 3:
            if mask.shape[0] not in (1, target.shape[0]):
                raise ValueError(f"{name} batch dimension must match target, got {tuple(mask.shape)}")
            if mask.shape[1] == 1:
                mask = mask.expand(target.shape[0], target.shape[1], -1)
            elif mask.shape[1] == target.shape[1]:
                mask = mask.expand(target.shape[0], -1, -1)
            elif mask.shape[1] > target.shape[1]:
                mask = mask[:, -target.shape[1] :]
            else:
                raise ValueError(f"{name} temporal dimension must cover target chunk, got {tuple(mask.shape)}")
        else:
            raise ValueError(f"{name} must have shape [D], [B,D], or [B,T,D], got {tuple(mask.shape)}")
        if mask.shape[-1] > target.shape[-1]:
            mask = mask[..., : target.shape[-1]]
        elif mask.shape[-1] < target.shape[-1]:
            mask = torch.nn.functional.pad(mask, (0, target.shape[-1] - mask.shape[-1]))
        return mask

    def _get_position_ids(self, lang_tokens, image_grid_thw, pad_masks):
        pseudo = torch.full_like(pad_masks, 777, dtype=torch.long)
        pseudo[:, : lang_tokens.shape[1]] = lang_tokens
        return self.backbone.und_expert.model.get_rope_index(
            mm_token_type_ids=(pseudo == self.backbone.und_expert.config.image_token_id).long(),
            input_ids=pseudo,
            image_grid_thw=image_grid_thw.reshape(-1, 3) if image_grid_thw is not None else None,
            attention_mask=pad_masks.long(),
        )[0]

    @staticmethod
    def _prepare_4d_mask(mask_2d, dtype=torch.float32):
        return torch.where(
            mask_2d[:, None],
            torch.zeros((), device=mask_2d.device, dtype=dtype),
            torch.full((), torch.finfo(dtype).min, device=mask_2d.device, dtype=dtype),
        )

    @staticmethod
    def _prefix_memory_kwargs(batch) -> dict[str, Any]:
        names = (
            "position_grid_thw",
            "image_compression_mask",
            "key_states",
            "key_states_mask",
            "key_states_age_s",
            "key_state_patch_indices",
        )
        return {name: value for name in names if (value := getattr(batch, name, None)) is not None}
