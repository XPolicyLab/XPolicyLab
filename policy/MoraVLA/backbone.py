from __future__ import annotations

import copy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5TextModel
from transformers.models.qwen3_5 import modeling_qwen3_5

from .history_compressor import HistoryCompressor
from .key_state_prefix import KeyStatePrefixProjector
from .layers import StateActionEmbedding, qwen35_layer_block_type, residual_add_adarms_gate
from .vlm_state_tokens import VLMStateTokenEncoder, insert_prefix_tokens


def vision_image_embeddings(vision, pixels, grid):
    return vision(pixels, grid_thw=grid).pooler_output


class _MemoryImageLayout:
    def __init__(self, grids, positions, mask, merge):
        grids = grids.reshape(-1, 3)
        positions = positions.reshape(-1, 3)
        if positions.shape != grids.shape:
            raise ValueError("position grids must match the number of real images")
        if mask is None or mask.numel() != len(grids):
            raise ValueError("compression mask must have one entry per image")

        self.patch_counts = []
        self.token_counts = []
        self.full = []
        self.history = []
        self.by_shape = {}
        metadata = torch.cat((grids, positions, mask.reshape(-1, 1).bool()), dim=1).tolist()
        for index, (t, h, w, pt, ph, pw, compressed) in enumerate(metadata):
            self.patch_counts.append(t * h * w)
            self.token_counts.append(t * h * w // merge**2)
            if compressed:
                if (pt, ph, pw) != (1, 4 * merge, 4 * merge):
                    raise ValueError("compressed memory position grids must describe 4x4 tokens")
                if t != 1:
                    raise ValueError("memory compression requires individual still images")
                self.by_shape.setdefault((h // merge, w // merge), []).append(len(self.history))
                self.history.append(index)
            else:
                if (pt, ph, pw) != (t, h, w):
                    raise ValueError("uncompressed images must preserve their real position grids")
                self.full.append(index)


def _pool_history_frames(rows, layout):
    ordered = [None] * len(layout.history)
    for (height, width), offsets in layout.by_shape.items():
        frames = [rows[layout.history[i]].detach().reshape(height, width, -1).permute(2, 0, 1) for i in offsets]
        pooled = F.adaptive_avg_pool2d(torch.stack(frames), (16, 16))
        if len(layout.by_shape) == 1:
            return pooled
        for i, frame in zip(offsets, pooled, strict=True):
            ordered[i] = frame
    return torch.stack(ordered)


@dataclass(frozen=True)
class PrefixContext:
    full_attention_kv: Tuple[Tuple[torch.Tensor, torch.Tensor] | None, ...]
    gdn_states: Tuple[dict[str, torch.Tensor] | None, ...]
    pad_mask: torch.Tensor
    max_position_ids: torch.Tensor
    cache_length: int

    def for_action(self, visible: torch.Tensor) -> PrefixContext:
        if visible.dtype != torch.bool or visible.shape != self.pad_mask.shape:
            raise ValueError("visible must be a bool mask matching prefix pad_mask [B,L]")
        visible = visible & self.pad_mask.bool()
        if visible.shape[0] == 1:
            indices = visible[0].nonzero(as_tuple=True)[0].unsqueeze(0)
            width = indices.shape[1]
            if width == 0:
                raise ValueError("Each action must have at least one visible prefix token")
            if width == visible.shape[1]:
                return self
            pad = visible.new_ones((1, width))
            invalid = None
        else:
            lengths = visible.sum(-1)
            sizes = lengths.tolist()
            if not sizes or min(sizes) == 0:
                raise ValueError("Each action must have at least one visible prefix token")
            width = max(sizes)
            if min(sizes) == visible.shape[1]:
                return self
            positions = torch.arange(visible.shape[1], device=visible.device)
            indices = positions.expand_as(visible).masked_fill(~visible, visible.shape[1]).argsort(dim=1)[:, :width]
            pad = positions[:width] < lengths[:, None]
            invalid = ~pad[:, None, :, None] if min(sizes) != width else None

        def gather(tensor):
            index = indices[:, None, :, None].expand(-1, tensor.shape[1], -1, tensor.shape[3])
            packed = tensor.gather(2, index)
            return packed.masked_fill_(invalid, 0) if invalid is not None else packed

        return PrefixContext(
            full_attention_kv=tuple(
                None if kv is None else (gather(kv[0]), gather(kv[1])) for kv in self.full_attention_kv
            ),
            gdn_states=(None,) * len(self.gdn_states),
            pad_mask=pad,
            max_position_ids=self.max_position_ids,
            cache_length=width,
        )


class Qwen35DualStreamVLAModel(nn.Module):
    def __init__(self, config, key_state_token_id):
        super().__init__()
        config._attn_implementation = "sdpa"
        self.und_expert = Qwen3_5ForConditionalGeneration(config)
        text = config.text_config
        action = copy.deepcopy(text)
        action.hidden_size = 1024
        action.intermediate_size = 3072
        action.vocab_size = 1
        action.tie_word_embeddings = False
        action._attn_implementation = "sdpa"
        self.act_expert = Qwen3_5TextModel(action)
        self.act_expert.embed_tokens = None
        for layer in self.act_expert.layers:
            if qwen35_layer_block_type(layer) == "linear_attention":
                layer.linear_attn = nn.Identity()
        self.state_proj = nn.Linear(150, 1024)
        self.action_in_proj = nn.Linear(50, 1024)
        self.action_out_proj = nn.Linear(1024, 50)
        self.time_mlp_in = nn.Linear(1024, 1024)
        self.time_mlp_out = nn.Linear(1024, 1024)
        self.vlm_state_encoder = VLMStateTokenEncoder(
            input_dim=150,
            hidden_dim=1024,
            vlm_hidden_size=text.hidden_size,
            num_tokens=1,
            dropout=0.0,
            init_scale=0.0,
            slot_spans=None,
            slot_names=None,
        )
        self.state_action_embedding = StateActionEmbedding(
            chunk_size=50, hidden_size=1024, num_action_slots=3, action_slot_dim=50, min_period=0.004, max_period=4.0
        )
        self.key_state_token_id = key_state_token_id
        self.key_state_proj = KeyStatePrefixProjector(150, text.hidden_size, patch_size=5, max_tokens=120)
        self.history_compressor = HistoryCompressor(text.hidden_size)
        self._convert_to_adarms()
        self._install_non_joint_self_attention()

    def _install_non_joint_self_attention(self) -> None:
        self.non_joint_self_attentions = nn.ModuleDict()
        if self._action_uses_gdn():
            return

        non_joint_indices = [
            layer_idx
            for layer_idx, layer in enumerate(self.act_expert.layers)
            if qwen35_layer_block_type(layer) == "linear_attention"
        ]
        active_indices = []
        interval_start = 0
        for interval_end in range(1, len(non_joint_indices) + 1):
            interval_finished = interval_end == len(non_joint_indices)
            if not interval_finished:
                interval_finished = non_joint_indices[interval_end] != non_joint_indices[interval_end - 1] + 1
            if interval_finished:
                interval = non_joint_indices[interval_start:interval_end]
                active_indices.append(interval[len(interval) // 2])
                interval_start = interval_end

        templates = [
            layer.self_attn
            for layer in self.act_expert.layers
            if qwen35_layer_block_type(layer) == "full_attention" and layer.self_attn is not None
        ]
        if not templates:
            templates = [modeling_qwen3_5.Qwen3_5Attention(self.act_expert.config, 0)]

        for ordinal, layer_idx in enumerate(active_indices):
            mixer = copy.deepcopy(templates[ordinal % len(templates)])
            mixer.layer_idx = layer_idx
            self.non_joint_self_attentions[str(layer_idx)] = mixer

    def _non_joint_self_attention(self, layer_idx: int) -> nn.Module | None:
        key = str(layer_idx)
        attention_modules = getattr(self, "non_joint_self_attentions", None)
        if attention_modules is None or key not in attention_modules:
            return None
        return attention_modules[key]

    def _action_uses_gdn(self) -> bool:
        return False

    @property
    def visual(self):
        return self.und_expert.model.visual

    @property
    def language_model(self):
        return self.und_expert.model.language_model

    def _convert_to_adarms(self):
        from .layers import AdaRMSDecoderLayer, AdaRMSFinalNorm

        self.act_expert.layers = nn.ModuleList(
            [
                AdaRMSDecoderLayer(layer, SimpleNamespace(hidden_size=1024, cond_dim=1024, eps=1e-6))
                for layer in self.act_expert.layers
            ]
        )
        self.act_expert.norm = AdaRMSFinalNorm(SimpleNamespace(hidden_size=1024, cond_dim=1024, eps=1e-6))

    @staticmethod
    def _module_dtype(module: nn.Module) -> torch.dtype:
        for parameter in module.parameters():
            if parameter.is_floating_point():
                return parameter.dtype
        return torch.float32

    @classmethod
    def _decoder_compute_dtype(cls, layer: nn.Module) -> torch.dtype:
        if qwen35_layer_block_type(layer) == "linear_attention":
            projection = getattr(layer.linear_attn, "in_proj_qkv", layer.linear_attn)
        else:
            projection = getattr(layer.self_attn, "q_proj", layer.self_attn)
        return cls._module_dtype(projection)

    @staticmethod
    def _normalize_attention_mask(mask: torch.Tensor | None, dtype: torch.dtype):
        if mask is None or mask.dtype == torch.bool or mask.dtype == dtype:
            return mask
        if not mask.is_floating_point():
            raise TypeError(f"attention mask must be bool or floating point, got {mask.dtype}")
        return mask.clamp(min=torch.finfo(dtype).min).to(dtype)

    @staticmethod
    def _qwen35_qkv(attention: nn.Module, hidden_states: torch.Tensor):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attention.head_dim)
        query_and_gate = attention.q_proj(hidden_states).view(
            *input_shape,
            -1,
            attention.head_dim * 2,
        )
        query_states, gate = torch.chunk(query_and_gate, 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        query_states = attention.q_norm(query_states).transpose(1, 2)
        key_states = attention.k_norm(attention.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        return query_states, key_states, value_states, gate

    def _attention(self, attention: nn.Module, query, key, value, mask):
        query = query.to(dtype=value.dtype)
        key = key.to(dtype=value.dtype)
        mask = self._normalize_attention_mask(mask, query.dtype)

        if mask is not None:
            width = mask.shape[-1]
            mask = F.pad(mask, (0, (-width) % 8))[..., :width]
        key = modeling_qwen3_5.repeat_kv(key, attention.num_key_value_groups)
        value = modeling_qwen3_5.repeat_kv(value, attention.num_key_value_groups)
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=0.0,
            scale=attention.scaling,
        )
        return output.transpose(1, 2).reshape(query.shape[0], query.shape[2], -1).contiguous()

    def _apply_mlp(
        self,
        layer,
        hidden_states: torch.Tensor,
        condition,
        use_adarms: bool,
        *,
        allow_checkpoint: bool = True,
        prev_update: torch.Tensor | None = None,
        prev_gate: torch.Tensor | None = None,
        defer_residual: bool = False,
    ):
        if use_adarms and prev_update is not None and prev_gate is not None:
            residual, normalized, gate = layer.post_attention_layernorm.forward_with_residual_gate(
                hidden_states,
                prev_update,
                prev_gate,
                condition,
                compact_gate=True,
            )
        elif use_adarms:
            residual = hidden_states
            normalized, gate = layer.post_attention_layernorm(
                hidden_states,
                condition,
                compact_gate=True,
            )
        else:
            residual = hidden_states if prev_update is None else hidden_states + prev_update
            normalized, gate = layer.post_attention_layernorm(residual), None
        if normalized.dtype != layer.mlp.up_proj.weight.dtype:
            normalized = normalized.to(dtype=layer.mlp.up_proj.weight.dtype)
        update = layer.mlp(normalized)
        if defer_residual and use_adarms and gate is not None:
            return residual, update, gate
        return residual_add_adarms_gate(residual, update, gate)

    def encode_prefix_embeddings(
        self,
        prefix_embs,
        attention_mask,
        position_ids,
        pad_mask,
        max_position_ids,
    ) -> PrefixContext:
        if prefix_embs.ndim != 3:
            raise ValueError(f"prefix_embs must have shape [B, L, H], got {tuple(prefix_embs.shape)}")
        if position_ids.ndim != 3 or position_ids.shape[0] != 3:
            raise ValueError(f"Qwen3.5 position_ids must be [3, B, L] MRoPE positions, got {tuple(position_ids.shape)}")
        if pad_mask is not None and tuple(pad_mask.shape) != tuple(prefix_embs.shape[:2]):
            raise ValueError(f"pad_mask must have shape {tuple(prefix_embs.shape[:2])}, got {tuple(pad_mask.shape)}")
        attention_impl = "sdpa"
        language_model = self.language_model
        native_attention_impl = language_model.config._attn_implementation
        try:
            language_model.config._attn_implementation = attention_impl
            mask_mapping = {
                "full_attention": self._normalize_attention_mask(attention_mask, prefix_embs.dtype),
                "linear_attention": None if pad_mask is None else pad_mask.to(dtype=torch.long),
            }
            output = language_model(
                inputs_embeds=prefix_embs,
                attention_mask=mask_mapping,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=True,
            )
        finally:
            language_model.config._attn_implementation = native_attention_impl
        cache = output.past_key_values
        if cache is None:
            raise RuntimeError("prefix encoding did not return a cache despite use_cache=True")
        full_attention_kv = []
        gdn_states = []
        for layer_idx, layer_type in enumerate(self.language_model.config.layer_types):
            cache_layer = cache.layers[layer_idx]
            if layer_type == "full_attention":
                full_attention_kv.append((cache_layer.keys, cache_layer.values))
                gdn_states.append(None)
            else:
                full_attention_kv.append(None)
                conv_state = None
                recurrent_state = None
                if getattr(cache_layer, "conv_states", None) is not None:
                    conv_state = cache_layer.conv_states.get(0)
                if getattr(cache_layer, "recurrent_states", None) is not None:
                    recurrent_state = cache_layer.recurrent_states.get(0)
                gdn_states.append({"conv": conv_state, "recurrent": recurrent_state})
        return PrefixContext(
            full_attention_kv=tuple(full_attention_kv),
            gdn_states=tuple(gdn_states),
            pad_mask=pad_mask,
            max_position_ids=max_position_ids,
            cache_length=int(pad_mask.shape[1]) if pad_mask is not None else int(prefix_embs.shape[1]),
        )

    def encode_prefix_cache(self, prefix_embs, attention_mask, position_ids, pad_mask, max_position_ids):
        return self.encode_prefix_embeddings(
            prefix_embs,
            attention_mask,
            position_ids,
            pad_mask,
            max_position_ids,
        )

    @torch._dynamo.disable
    def encode_prefix(
        self,
        pixel_values,
        image_grid_thw,
        lang_tokens,
        lang_masks,
        position_grid_thw=None,
        image_compression_mask=None,
        *,
        key_states=None,
        key_states_mask=None,
        key_states_age_s=None,
        key_state_patch_indices=None,
    ):
        if pixel_values is None or image_grid_thw is None:
            raise ValueError("Qwen3.5 MoraVLA prefix encoding requires pixel_values and image_grid_thw")
        if lang_tokens.ndim != 2 or lang_masks.shape != lang_tokens.shape:
            raise ValueError("lang_tokens and lang_masks must both have shape [B, L]")
        image_token_id = self.und_expert.config.image_token_id
        pixel_values = pixel_values.reshape(-1, pixel_values.shape[-1])
        image_grid_thw = image_grid_thw.reshape(-1, 3)
        visual_parameter = next(
            (parameter for parameter in self.visual.parameters() if parameter.is_floating_point()),
            None,
        )
        if visual_parameter is not None:
            pixel_values = pixel_values.to(device=visual_parameter.device, dtype=visual_parameter.dtype)
        layout = None
        if key_state_patch_indices is not None:
            if image_compression_mask is None or position_grid_thw is None or key_states is None:
                raise ValueError("history encoding requires compression flags, position grids and measured-state tensors")
            layout = _MemoryImageLayout(
                image_grid_thw, position_grid_thw, image_compression_mask, self.visual.spatial_merge_size
            )
        image_embs = vision_image_embeddings(self.visual, pixel_values, image_grid_thw)
        if position_grid_thw is not None:
            image_embs = self._compress_memory_images(
                image_embs,
                image_grid_thw,
                position_grid_thw,
                image_compression_mask,
                layout=layout,
            )
        text_embs = self.und_expert.get_input_embeddings()(lang_tokens).clone()
        batch_size, seq_len, dim = text_embs.shape
        flat_embs = text_embs.view(-1, dim)
        image_mask = lang_tokens.view(-1).eq(image_token_id)
        if int(image_mask.sum()) != image_embs.shape[0]:
            merge_size = self.und_expert.config.vision_config.spatial_merge_size
            token_grids = image_grid_thw if position_grid_thw is None else position_grid_thw.reshape(-1, 3)
            expected = int((token_grids.prod(-1) // merge_size**2).sum())
            raise ValueError(
                f"image token count mismatch: tokens={int(image_mask.sum())}, "
                f"visual={image_embs.shape[0]}, grid={expected}"
            )
        flat_embs[image_mask] = image_embs.to(flat_embs.dtype)
        embs = flat_embs.view(batch_size, seq_len, dim)
        embs = self._add_key_state_embeddings(
            embs,
            lang_tokens,
            key_states,
            key_states_mask,
            key_states_age_s,
            key_state_patch_indices,
        )
        pad = lang_masks.bool()
        att = torch.zeros_like(pad)
        return embs, pad, att

    def encode_prefix_with_state(
        self,
        pixel_values,
        image_grid_thw,
        lang_tokens,
        lang_masks,
        state,
        state_valid_mask,
        state_token_insert_index,
        state_drop_mask=None,
        position_grid_thw=None,
        image_compression_mask=None,
        key_states=None,
        key_states_mask=None,
        key_states_age_s=None,
        key_state_patch_indices=None,
    ):
        if self.vlm_state_encoder is None:
            raise ValueError("encode_prefix_with_state requires framework.action_model.vlm_state_tokens.enabled=true")
        embeddings, pad_mask, attention_mask = self.encode_prefix(
            pixel_values,
            image_grid_thw,
            lang_tokens,
            lang_masks,
            position_grid_thw=position_grid_thw,
            image_compression_mask=image_compression_mask,
            key_states=key_states,
            key_states_mask=key_states_mask,
            key_states_age_s=key_states_age_s,
            key_state_patch_indices=key_state_patch_indices,
        )
        insert_indices = state_token_insert_index.to(device=embeddings.device, dtype=torch.long).reshape(-1)
        if insert_indices.shape[0] != embeddings.shape[0]:
            raise ValueError(
                "state_token_insert_index must have shape [B], "
                f"got {tuple(insert_indices.shape)} for batch {embeddings.shape[0]}"
            )
        state_embeddings = self.embed_vlm_state_tokens(state, state_valid_mask)
        if state_drop_mask is not None:
            state_drop_mask = state_drop_mask.to(device=state_embeddings.device, dtype=torch.bool).reshape(-1)
            if state_drop_mask.shape != (embeddings.shape[0],):
                raise ValueError(
                    f"state_drop_mask must have shape [{embeddings.shape[0]}], got {tuple(state_drop_mask.shape)}"
                )
            state_embeddings = torch.where(
                state_drop_mask[:, None, None],
                torch.zeros_like(state_embeddings),
                state_embeddings,
            )
        inserted_pad = torch.ones(
            embeddings.shape[0],
            state_embeddings.shape[1],
            dtype=pad_mask.dtype,
            device=pad_mask.device,
        )
        inserted_attention = torch.zeros(
            embeddings.shape[0],
            state_embeddings.shape[1],
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        return (
            insert_prefix_tokens(embeddings, insert_indices, state_embeddings),
            insert_prefix_tokens(pad_mask, insert_indices, inserted_pad),
            insert_prefix_tokens(attention_mask, insert_indices, inserted_attention),
            insert_indices,
        )

    def embed_vlm_state_tokens(self, state, state_valid_mask):
        if self.vlm_state_encoder is None:
            raise ValueError("VLM state soft tokens are disabled")
        batch_size = state.shape[0]
        if state.shape != (batch_size, 150):
            raise ValueError(f"state must have shape [{batch_size}, {150}], got {tuple(state.shape)}")
        embeddings = self.vlm_state_encoder(state, state_valid_mask)
        decoder_dtype = self._decoder_compute_dtype(self.language_model.layers[0])
        return embeddings.to(dtype=decoder_dtype)

    def embed_suffix(self, state, noisy_actions, timestep):
        return self.state_action_embedding(
            state,
            noisy_actions,
            timestep,
            state_proj=self.state_proj,
            action_in_proj=self.action_in_proj,
            time_mlp=lambda values: F.silu(
                self.time_mlp_out(F.silu(self.time_mlp_in(values.to(dtype=self.time_mlp_in.weight.dtype))))
            ),
        )

    def forward_action_cached(
        self,
        suffix_embs,
        attention_mask,
        position_ids,
        condition,
        context: PrefixContext,
        suffix_pad=None,
    ):
        if suffix_embs.ndim != 3:
            raise ValueError(f"suffix_embs must have shape [B, S, H], got {tuple(suffix_embs.shape)}")
        if position_ids.ndim != 3 or position_ids.shape[0] != 3:
            raise ValueError(
                f"Qwen3.5 action position_ids must be [3, B, S] MRoPE positions, got {tuple(position_ids.shape)}"
            )
        if position_ids.shape[1:] != suffix_embs.shape[:2]:
            raise ValueError("action position_ids must match the suffix batch and sequence dimensions")
        if len(context.full_attention_kv) != len(self.act_expert.layers):
            raise ValueError(
                "prefix cache layer count does not match the action expert: "
                f"{len(context.full_attention_kv)} != {len(self.act_expert.layers)}"
            )
        if suffix_pad is not None and tuple(suffix_pad.shape) != tuple(suffix_embs.shape[:2]):
            raise ValueError(
                f"suffix_pad must have shape {tuple(suffix_embs.shape[:2])}, got {tuple(suffix_pad.shape)}"
            )
        for layer in self.act_expert.layers:
            layer.set_condition(condition)
        self.act_expert.norm.set_condition(condition)
        try:
            target_dtype = self._module_dtype(self.act_expert.layers[0])
            hidden_states = suffix_embs.to(dtype=target_dtype)
            cos, sin = self.language_model.rotary_emb(hidden_states, position_ids)
            for layer_idx, layer in enumerate(self.act_expert.layers):
                residual = hidden_states
                normalized, adarms_gate = layer.input_layernorm(
                    hidden_states,
                    condition,
                    compact_gate=True,
                )
                if qwen35_layer_block_type(layer) == "full_attention":
                    attention = layer.self_attn
                    if normalized.dtype != attention.q_proj.weight.dtype:
                        normalized = normalized.to(dtype=attention.q_proj.weight.dtype)
                    query, key, value, attention_gate = self._qwen35_qkv(attention, normalized)
                    query, key = modeling_qwen3_5.apply_rotary_pos_emb(query, key, cos, sin)
                    prefix_kv = context.full_attention_kv[layer_idx]
                    if prefix_kv is None:
                        raise ValueError(f"missing prefix K/V for full-attention layer {layer_idx}")
                    prefix_key, prefix_value = prefix_kv
                    key = torch.cat([prefix_key.to(dtype=key.dtype), key], dim=2)
                    value = torch.cat([prefix_value.to(dtype=value.dtype), value], dim=2)
                    update = self._attention(attention, query, key, value, attention_mask)
                    update = update * torch.sigmoid(attention_gate)
                    update = attention.o_proj(update.to(dtype=attention.o_proj.weight.dtype))
                else:
                    non_joint_attention = self._non_joint_self_attention(layer_idx)
                    if non_joint_attention is not None:
                        if normalized.dtype != non_joint_attention.q_proj.weight.dtype:
                            normalized = normalized.to(dtype=non_joint_attention.q_proj.weight.dtype)
                        query, key, value, attention_gate = self._qwen35_qkv(non_joint_attention, normalized)
                        query, key = modeling_qwen3_5.apply_rotary_pos_emb(query, key, cos, sin)
                        suffix_mask = attention_mask[:, :, :, -hidden_states.shape[1] :]
                        update = self._attention(non_joint_attention, query, key, value, suffix_mask)
                        update = update * torch.sigmoid(attention_gate)
                        update = non_joint_attention.o_proj(update.to(dtype=non_joint_attention.o_proj.weight.dtype))
                    elif self._action_uses_gdn():
                        if normalized.dtype != layer.linear_attn.in_proj_qkv.weight.dtype:
                            normalized = normalized.to(dtype=layer.linear_attn.in_proj_qkv.weight.dtype)
                        suffix_mask = None if suffix_pad is None else suffix_pad.to(dtype=torch.long)
                        update = layer.linear_attn(
                            hidden_states=normalized,
                            cache_params=None,
                            attention_mask=suffix_mask,
                        )
                    else:
                        update = normalized
                hidden_states = self._apply_mlp(
                    layer,
                    residual,
                    condition,
                    True,
                    prev_update=update,
                    prev_gate=adarms_gate,
                )
            return self.act_expert.norm(hidden_states)
        finally:
            for layer in self.act_expert.layers:
                layer.set_condition(None)
            self.act_expert.norm.set_condition(None)

    def _add_key_state_embeddings(
        self, embs, lang_tokens, key_states, key_states_mask, key_states_age_s, key_state_patch_indices=None
    ):
        projector = getattr(self, "key_state_proj", None)
        token_id = getattr(self, "key_state_token_id", None)
        if projector is None:
            if key_states is not None:
                raise ValueError(
                    "batch contains key states but framework.key_state_prefix.enabled=false; "
                    "enable it or remove loader.key_state_history"
                )
            return embs
        if token_id is None:
            raise RuntimeError("key_state_token_id is unbound; construct through MoraVLAFramework")
        if key_states is None:
            if bool(lang_tokens.eq(token_id).any()):
                raise ValueError("prompt contains key-state placeholders but the batch has no observation.key_states")
            return embs
        if key_states_mask is None or key_states_age_s is None:
            raise ValueError("observation.key_states requires key_states_mask and key_states_age_s")
        from .key_state_prefix import add_key_state_embeddings

        return add_key_state_embeddings(
            embs,
            lang_tokens,
            token_id,
            key_states,
            key_states_mask,
            key_states_age_s,
            projector,
            key_state_patch_indices,
        )

    def _compress_memory_images(self, embeddings, real_grids, position_grids, compression_mask, *, layout=None):
        if layout is None:
            layout = _MemoryImageLayout(real_grids, position_grids, compression_mask, self.visual.spatial_merge_size)
        if not layout.history:
            return embeddings
        if self.history_compressor is None:
            raise ValueError("compressed memory requires action_model.enable_history_compressor=true")
        rows = list(embeddings.split(layout.token_counts))
        compressed = self.history_compressor(_pool_history_frames(rows, layout))
        for index, frame in zip(layout.history, compressed.to(dtype=embeddings.dtype), strict=True):
            rows[index] = frame
        return torch.cat(rows)
