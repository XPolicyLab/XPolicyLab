"""Mixture-of-Transformers (MoT) joint Video-Action backbone with cached per-layer video K/V."""
from __future__ import annotations

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn

from bagel_robotics.model.video_dit import flash_attention, modulate, rope_apply

logger = logging.getLogger(__name__)


class MoT(nn.Module):
    """40-layer Mixture-of-Transformers coupling WanVideoDiT and ActionDiT via shared self-attention K/V."""

    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
    ):
        super().__init__()
        if not mixtures or "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.use_fixed_video_layers = None
        self.use_video_tokens = False

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    f"All experts must have same attn_head_dim; got {self.attn_head_dim} and {expert.attn_head_dim}"
                )

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(
            6, dim=chunk_dim
        )
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        num_heads: Optional[int] = None,
    ) -> torch.Tensor:
        attn_mask = None if attention_mask is None else attention_mask.to(device=q_cat.device)
        attention_heads = self.num_heads if num_heads is None else int(num_heads)

        return flash_attention(
            q=q_cat, k=k_cat, v=v_cat, num_heads=attention_heads, ctx_mask=attn_mask
        )

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)
        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        return block.gate(x, gate_mlp, block.ffn(mlp_input))

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(
            block, t_mod
        )
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)
        q = rope_apply(block.self_attn.norm_q(block.self_attn.q(attn_input)), freqs, block.num_heads)
        k = rope_apply(block.self_attn.norm_k(block.self_attn.k(attn_input)), freqs, block.num_heads)
        v = block.self_attn.v(attn_input)
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            False,  # FastExact consumes a nine-item tuple.
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Keep the FastExact graph interface and execute the block directly."""
        return self._apply_expert_post_block(
            block=block,
            residual_x=residual_x,
            mixed_attn_out=mixed_slice,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            context_payload=context_payload,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: Optional[torch.Tensor],
        return_final_tokens: bool = False,
        max_layers: Optional[int] = None,
    ) -> list[dict[str, torch.Tensor]] | tuple[list[dict[str, torch.Tensor]], torch.Tensor]:
        if video_attention_mask is not None:
            if video_attention_mask.ndim != 2 or video_attention_mask.shape[0] != video_attention_mask.shape[1]:
                raise ValueError(
                    f"`video_attention_mask` must be square 2D [S,S], got {tuple(video_attention_mask.shape)}"
                )
            if video_attention_mask.shape[0] != video_tokens.shape[1]:
                raise ValueError(
                    f"`video_attention_mask` seq length mismatch: mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
                )
        layer_count = self.num_layers if max_layers is None else int(max_layers)
        if not 1 <= layer_count <= self.num_layers:
            raise ValueError(f"`max_layers` must be in [1, {self.num_layers}], got {layer_count}.")

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(layer_count):
            block = expert.blocks[layer_idx]
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                _,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
                num_heads=expert.num_heads,
            )
            x = self._apply_expert_post_block(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                mixed_attn_out=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        if return_final_tokens:
            return kv_cache, x
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: Optional[torch.Tensor],
        video_seq_len: int,
        *,
        max_layers: Optional[int] = None,
    ) -> torch.Tensor:
        layer_count = self.num_layers if max_layers is None else int(max_layers)
        if not 1 <= layer_count <= self.num_layers:
            raise ValueError(f"`max_layers` must be in [1, {self.num_layers}], got {layer_count}.")
        if len(video_kv_cache) < layer_count:
            raise ValueError(
                f"`video_kv_cache` must contain at least {layer_count} layers, got {len(video_kv_cache)}."
            )
        video_seq_len = int(video_seq_len)
        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = video_seq_len + action_seq_len
        if attention_mask is None:
            action_attention_mask = None
        else:
            if attention_mask.ndim != 2 or attention_mask.shape != (total_seq_len, total_seq_len):
                raise ValueError(
                    f"`attention_mask` must be [{total_seq_len}, {total_seq_len}], got {tuple(attention_mask.shape)}"
                )
            action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(layer_count):
            block = expert.blocks[layer_idx]
            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`.")
            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                _,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
                num_heads=expert.num_heads,
            )
            x = self._apply_expert_post_block(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                mixed_attn_out=mixed,
                context_payload=action_context_payload,
            )
        return x
