"""Video and action DiT layers for joint HWM0 inference."""

import logging
from dataclasses import dataclass
from functools import lru_cache

import torch
from einops import rearrange
from .packing import HistoryPacking
from .attention import (
    CrossAttention,
    Head,
    SelfAttention,
    modulate,
    precompute_freqs_cis,
    rope_apply,
    sinusoidal_embedding_1d,
)
from .types import MoTExpertConditioning, MoTExpertState, MoTLayerIO, MoTTokenLayout
from ..loading import build_model_for_loading
from torch import nn
from torch.nn import functional as F


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    assert dim % 2 == 0
    half = dim // 2
    h_half = half // 3
    w_half = half // 3
    f_half = half - h_half - w_half
    f_freqs_cis = precompute_freqs_cis(2 * f_half, end, theta)
    h_freqs_cis = precompute_freqs_cis(2 * h_half, end, theta)
    w_freqs_cis = precompute_freqs_cis(2 * w_half, end, theta)

    return f_freqs_cis, h_freqs_cis, w_freqs_cis


# Copyright (c) 2023-2025 Songlin Yang, Yu Zhang.
def _build_gated_delta(dim, num_heads, eps, layer_idx):
    from fla.layers import GatedDeltaNet
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from torch.nn import functional as F

    class HWM0GatedDeltaNet(GatedDeltaNet):
        """Keep HWM0 gating precision and short-sequence training on FLA 0.3/0.5.

        FLA 0.3 selects inference for <=64 tokens even during training; 0.5
        fuses gating before the original BF16 rounding. Only this small forward
        adapter is specific to HWM0; parameters and kernels belong to FLA.
        """

        def forward(self, hidden_states, past_key_values=None, use_cache=False):
            previous = past_key_values or None
            conv_state = (None, None, None) if previous is None else previous["conv_state"]
            q, cq = self.q_conv1d(
                self.q_proj(hidden_states),
                cache=conv_state[0],
                output_final_state=use_cache,
            )
            k, ck = self.k_conv1d(
                self.k_proj(hidden_states),
                cache=conv_state[1],
                output_final_state=use_cache,
            )
            v, cv = self.v_conv1d(
                self.v_proj(hidden_states),
                cache=conv_state[2],
                output_final_state=use_cache,
            )
            q = rearrange(q, "b t (h d) -> b t h d", d=self.head_k_dim)
            k = rearrange(k, "b t (h d) -> b t h d", d=self.head_k_dim)
            v = rearrange(v, "b t (h d) -> b t h d", d=self.head_v_dim)
            beta = self.b_proj(hidden_states).sigmoid()
            g = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias)
            kernel = (
                chunk_gated_delta_rule
                if self.training or hidden_states.shape[1] > 64
                else fused_recurrent_gated_delta_rule
            )
            out, recurrent = kernel(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=None if previous is None else previous["recurrent_state"],
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
            )
            if past_key_values is not None:
                past_key_values.update(
                    recurrent_state=recurrent,
                    conv_state=(cq, ck, cv),
                )
            gate = rearrange(self.g_proj(hidden_states), "b t (h d) -> b t h d", d=self.head_v_dim)
            out = rearrange(self.o_norm(out, gate), "b t h d -> b t (h d)")
            return self.o_proj(out), None, past_key_values

    return HWM0GatedDeltaNet(
        hidden_size=dim,
        num_heads=num_heads,
        mode="chunk",
        use_gate=True,
        norm_eps=eps,
        layer_idx=layer_idx,
    )


class HWM0DiTBlock(nn.Module):
    def __init__(self, dim, attn_hidden_dim, num_heads, ffn_dim, eps, kind, gated_index, chunk_size):
        super().__init__()
        if num_heads <= 0 or attn_hidden_dim % num_heads:
            raise ValueError("HWM0 attention width must be divisible by a positive head count")
        self.num_heads = num_heads
        self.use_linear_attn = kind == "GATED"
        self.gated_delta_chunk_size = chunk_size
        self.use_seq_parallel = False
        self.use_tp_in_getaeddeltanet = False
        self.use_tp_in_self_attn = False
        if self.use_linear_attn:
            self.gated_delta = _build_gated_delta(dim, num_heads, eps, gated_index)
        else:
            self.self_attn = SelfAttention(dim, attn_hidden_dim // num_heads, num_heads, eps)
        self.cross_attn = CrossAttention(dim, attn_hidden_dim // num_heads, num_heads, eps)
        self.self_attn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.cross_attn_norm = nn.LayerNorm(dim, eps=eps)
        self.ffn_norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.SiLU(), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    @staticmethod
    def gate(x, gate, residual):
        return x + gate * residual

    def _gated_forward(self, inputs):
        if inputs.shape[1] > self.gated_delta_chunk_size:
            cache, outputs = {}, []
            for start in range(0, inputs.shape[1], self.gated_delta_chunk_size):
                chunk = inputs[:, start : start + self.gated_delta_chunk_size, :]
                out, _, cache = self.gated_delta(chunk, past_key_values=cache, use_cache=True)
                outputs.append(out)
            return torch.cat(outputs, dim=1)
        return self.gated_delta(inputs)[0]

    def prepare_attention(self, tokens, t_mod, freqs, history_length=0, cross_freqs=None):
        has_seq = t_mod.ndim == 4
        scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
            self.modulation.to(t_mod) + t_mod
        ).chunk(6, dim=2 if has_seq else 1)
        if has_seq:
            scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
                value.squeeze(2) for value in (scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp)
            )
        inputs = modulate(self.self_attn_norm(tokens), shift_msa, scale_msa)
        payload = {"gate_msa": gate_msa, "shift_mlp": shift_mlp, "scale_mlp": scale_mlp, "gate_mlp": gate_mlp}
        if self.use_linear_attn:
            if history_length:
                # Independent recurrent/conv states, shared weights. History is
                # right-padded, so padding cannot feed back into valid history.
                gated = torch.cat(
                    (
                        self._gated_forward(inputs[:, :history_length]),
                        self._gated_forward(inputs[:, history_length:]),
                    ),
                    dim=1,
                )
            else:
                gated = self._gated_forward(inputs)
            return None, None, None, payload, gated
        if cross_freqs is None:
            q, k, v = self.self_attn.project_qkv(inputs, freqs)
        else:
            # Both rotations start from the same normalized projections.
            q = self.self_attn.norm_q(self.self_attn.q(inputs))
            k = self.self_attn.norm_k(self.self_attn.k(inputs))
            payload["cross_k"] = rope_apply(k, cross_freqs, self.num_heads)
            q, k = rope_apply(q, freqs, self.num_heads), rope_apply(k, freqs, self.num_heads)
            v = self.self_attn.v(inputs)
        return q, k, v, payload, None

    def post_attention(self, residual, attention_output, payload, context, context_mask, subtask=None):
        if not self.use_linear_attn:
            attention_output = self.self_attn.o(attention_output)
        x = self.gate(residual, payload["gate_msa"], attention_output)
        mask = None if context_mask is None else context_mask[:, None, None, :]
        x = x + self.cross_attn(self.cross_attn_norm(x), context, ctx_mask=mask)
        if subtask is not None:
            attention, condition, history_length = subtask
            # CFG batches are [negative, positive]; condition only has positive rows.
            batch = condition.size(0)
            video = x[-batch:, history_length:]
            delta = attention(F.layer_norm(video, (video.size(-1),)), condition.to(video))
            x = x + F.pad(delta, (0, 0, history_length, 0, x.size(0) - batch, 0))
        ffn_input = modulate(self.ffn_norm(x), payload["shift_mlp"], payload["scale_mlp"])
        return self.gate(x, payload["gate_mlp"], self.ffn(ffn_input))


class HWM0DiT(nn.Module):
    """Shared HWM0 embeddings, blocks and MoT protocol; subclasses own tokenization."""

    def __init__(
        self,
        dim,
        ffn_dim,
        text_dim,
        freq_dim,
        eps,
        patch_size,
        num_heads,
        num_layers,
        layers_settings,
        seperated_timestep=True,
        attn_hidden_dim=None,
        gated_delta_chunk_size=10240,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.eps = eps
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.attn_hidden_dim = dim if attn_hidden_dim is None else attn_hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.layers_settings = list(layers_settings)
        self.gated_delta_chunk_size = gated_delta_chunk_size
        if len(layers_settings) != num_layers:
            raise ValueError("HWM0 requires one layer setting per layer")

    def _init_embeddings(self):
        self.text_embedding = nn.Sequential(
            nn.Linear(self.text_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(self.dim, self.dim * 6))

    def _init_blocks(self):
        blocks, gated_index = [], 0
        for kind in self.layers_settings:
            if kind not in {"FA", "GATED"}:
                raise ValueError(f"Invalid HWM0 layer: {kind}")
            blocks.append(
                HWM0DiTBlock(
                    self.dim,
                    self.attn_hidden_dim,
                    self.num_heads,
                    self.ffn_dim,
                    self.eps,
                    kind,
                    gated_index,
                    self.gated_delta_chunk_size,
                )
            )
            gated_index += kind == "GATED"
        self.blocks = nn.ModuleList(blocks)

    @property
    def mot_num_layers(self):
        return self.num_layers

    @property
    def mot_num_heads(self):
        return self.num_heads

    @property
    def mot_head_dim(self):
        return self.attn_hidden_dim // self.num_heads

    def _prepare_conditioning(self, inputs, context, context_mask, layout, **payload):
        if context_mask is None:
            context_mask = torch.ones(context.shape[:2], device=context.device, dtype=torch.bool)
        payload.update(context=self.text_embedding(context), context_mask=context_mask)
        return MoTExpertConditioning(layout, payload, tuple(inputs.shape), inputs.device, inputs.dtype)

    def _embed_step(self, inputs, timestep, conditioning):
        raise NotImplementedError

    def prepare_step(self, inputs, timestep, conditioning):
        conditioning.validate_input(inputs)
        tokens, payload = self._embed_step(inputs, timestep, conditioning)
        return MoTExpertState(tokens, conditioning.layout, {**conditioning.payload, **payload})

    def prepare(self, inputs, timestep, context, context_mask, valid_mask=None, frame_ids=None, **kwargs):
        return self.prepare_step(
            inputs,
            timestep,
            self.prepare_conditioning(inputs, context, context_mask, valid_mask, frame_ids, **kwargs),
        )

    def mot_layer_qkv(self, layer_idx, state):
        q, k, v, payload, gated = self.blocks[layer_idx].prepare_attention(
            state.tokens,
            state.payload["t_mod"],
            state.payload["freqs"],
            state.payload.get("history_length", 0),
            state.payload.get("cross_freqs"),
        )
        if gated is not None:
            # Gated output is in model width, not necessarily QKV width.
            return MoTLayerIO(None, None, None, state.tokens, payload, attention_output=gated)

        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], self.num_heads, -1).transpose(1, 2)

        return MoTLayerIO(
            heads(q),
            heads(k),
            heads(v),
            state.tokens,
            payload,
            cross_k=heads(payload["cross_k"]) if "cross_k" in payload else None,
        )

    def mot_layer_post_attention(self, layer_idx, attention_output, layer_io, state):
        if layer_io.attention_output is None:
            attention_output = attention_output.transpose(1, 2).flatten(2)
        subtask = state.payload.get("subtask_condition")
        if subtask is not None:
            layers, condition = subtask
            subtask = layers[layer_idx], condition, state.payload["history_length"]
        tokens = self.blocks[layer_idx].post_attention(
            layer_io.residual,
            attention_output,
            layer_io.payload,
            state.payload["context"],
            state.payload["context_mask"],
            subtask,
        )
        return MoTExpertState(tokens, state.layout, state.payload)


class HWM0VideoDiT(HWM0DiT):
    def __init__(self, in_dim, out_dim, enable_history_packing=False, **kwargs):
        super().__init__(**kwargs)
        self.in_dim = in_dim
        self.enable_history_packing = enable_history_packing
        self.action_dim = None
        # Preserve parameter registration and seeded initialization order.
        self.patch_embedding = nn.Conv3d(
            in_dim, self.dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self._init_embeddings()
        self.proprio_encoder = self.action_encoder = None
        self._init_blocks()
        self.freqs = precompute_freqs_cis_3d(self.dim // self.num_heads)
        self.head = Head(self.dim, out_dim, self.patch_size, self.eps)
        if self.enable_history_packing:
            self.history_packing = HistoryPacking(
                in_dim,
                self.dim,
                self.mot_head_dim,
                rope_axis_dims=tuple(axis.shape[-1] * 2 for axis in self.freqs),
            )
            if not self.patch_embedding.weight.is_meta:
                self.history_packing.initialize_from_weights(
                    self.patch_embedding.weight, self.patch_embedding.bias
                )

    def patchify(self, x, control_camera_latents_input=None):
        x = self.patch_embedding(x)
        return rearrange(x, "b c f h w -> b (f h w) c").contiguous(), x.shape[2:]

    def unpatchify(self, x, grid_size):
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0],
            h=grid_size[1],
            w=grid_size[2],
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

    def build_token_layout(self, inputs, frame_pad=None):
        b, _, t, h, w = inputs.shape
        if t % self.patch_size[0] or h % self.patch_size[1] or w % self.patch_size[2]:
            raise ValueError("Video latent dimensions must be divisible by the DiT patch size")
        if (
            t > len(self.freqs[0])
            or h // self.patch_size[1] > len(self.freqs[1])
            or w // self.patch_size[2] > len(self.freqs[2])
        ):
            raise ValueError("Video exceeds HWM0 RoPE capacity")
        per_frame = (h // self.patch_size[1]) * (w // self.patch_size[2])
        frames = torch.arange(t, device=inputs.device)[None, :, None].expand(b, -1, per_frame).reshape(b, -1)
        valid = torch.ones_like(frames, dtype=torch.bool)
        if frame_pad is not None:
            valid = (~frame_pad[:, :, None]).expand(-1, -1, per_frame).reshape(b, -1)
        return valid, frames

    def prepare_conditioning(
        self,
        inputs,
        context,
        context_mask,
        valid_mask=None,
        frame_ids=None,
        *,
        history_context=None,
        latent_timestamps=None,
        subtask_condition=None,
    ):
        if valid_mask is None:
            valid_mask, frame_ids = self.build_token_layout(inputs)
        f, h, w = (size // patch for size, patch in zip(inputs.shape[2:], self.patch_size, strict=True))
        freqs = (
            torch.cat(
                [
                    self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(f * h * w, 1, -1)
            .to(inputs.device)
        )
        history_tokens = None
        history_length = 0
        if latent_timestamps is not None:
            if (
                latent_timestamps.shape != (inputs.shape[0], f)
                or not torch.is_floating_point(latent_timestamps)
                or not torch.isfinite(latent_timestamps).all()
                or (latent_timestamps[:, 1:] < latent_timestamps[:, :-1]).any()
            ):
                raise ValueError(
                    "latent_timestamps must be finite, nondecreasing floating point [B,T] seconds"
                )
            # Subtract in source precision before casting: absolute timestamps
            # can be too large for FP32 to preserve subsecond intervals.
            seconds = (latent_timestamps - latent_timestamps[:, :1]).to(
                device=inputs.device, dtype=torch.float32
            )
            inverse_freqs = self.freqs[0][1].angle().to(inputs.device)
            phases = seconds[:, :, None] * inverse_freqs
            temporal = (
                torch.polar(torch.ones_like(phases), phases).repeat_interleave(h * w, dim=1).unsqueeze(2)
            )
            spatial = freqs[None, :, :, inverse_freqs.numel() :].expand(inputs.shape[0], -1, -1, -1)
            freqs = torch.cat((temporal, spatial), dim=-1)
        groups = {"video": valid_mask}
        if self.enable_history_packing:
            if (h, w) != (12, 10) or history_context is None:
                raise ValueError(
                    "HWM0 history packing requires a 12x10 mosaic grid and request-local history"
                )
            reference = inputs.new_empty((inputs.shape[0], 0, self.dim))
            history_tokens, history_freqs, history_valid = self.history_packing(history_context, reference)
            history_length = history_tokens.shape[1]
            video_freqs = freqs if freqs.ndim == 4 else freqs[None].expand(inputs.shape[0], -1, -1, -1)
            freqs = torch.cat((history_freqs, video_freqs), dim=1)
            head = (torch.arange(f * h * w, device=inputs.device) % (h * w) < 8 * w)[None]
            groups = {
                "history": F.pad(history_valid, (0, f * h * w)),
                "video": F.pad(valid_mask, (history_length, 0)),
                "head": F.pad(valid_mask & head, (history_length, 0)),
                "current_head": F.pad(valid_mask & head & (frame_ids == 0), (history_length, 0)),
            }
            valid_mask = torch.cat((history_valid, valid_mask), dim=1)
            frame_ids = F.pad(frame_ids, (history_length, 0), value=-1)
        elif history_context is not None:
            raise ValueError("History payload requires enabled HWM0 history packing")
        cross_freqs = None
        if getattr(self, "action_clock_hz", None) is not None:
            if latent_timestamps is None:
                raise ValueError("Action-clock RoPE requires video latent timestamps")
            positions = seconds * self.action_clock_hz
            omega = 1 / (
                10000
                ** (torch.arange(0, self.mot_head_dim, 2, device=inputs.device).float() / self.mot_head_dim)
            )
            phase = positions[..., None] * omega
            cross_freqs = (
                torch.polar(torch.ones_like(phase), phase).repeat_interleave(h * w, dim=1).unsqueeze(2)
            )
            # History is never a direct action key. Identity phases keep the
            # full video layout aligned without assigning it fake action time.
            cross_freqs = F.pad(cross_freqs, (0, 0, 0, 0, history_length, 0), value=1)
        layout = MoTTokenLayout(groups, frame_ids, valid_mask)
        return self._prepare_conditioning(
            inputs,
            context,
            context_mask,
            layout,
            freqs=freqs,
            grid_size=(f, h, w),
            subtask_condition=subtask_condition,
            history_tokens=history_tokens,
            history_length=history_length,
            cross_freqs=cross_freqs,
        )

    def _embed_step(self, inputs, timestep, conditioning):
        with torch.amp.autocast("cuda", dtype=torch.float32):
            if self.seperated_timestep:
                if timestep is None:
                    assert inputs.shape[2] == 1, "predict future video, should set timestep"
                    timestep = torch.zeros(inputs.shape[0], dtype=inputs.dtype, device=inputs.device)
                if timestep.ndim == 0:
                    timestep = timestep.unsqueeze(0)
                if timestep.shape[0] == 1 and inputs.shape[0] > 1:
                    timestep = timestep.expand(inputs.shape[0])
                if timestep.shape != (inputs.shape[0],):
                    raise ValueError(
                        f"Video timestep must have shape [{inputs.shape[0]}], got {tuple(timestep.shape)}"
                    )
                _, h, w = conditioning.payload["grid_size"]
                tokens_per_frame = h * w
                timestep = torch.cat(
                    [
                        torch.zeros(
                            (inputs.shape[0], tokens_per_frame + conditioning.payload["history_length"]),
                            dtype=inputs.dtype,
                            device=inputs.device,
                        ),
                        timestep[:, None].expand(-1, (inputs.shape[2] - 1) * tokens_per_frame),
                    ],
                    dim=1,
                )
                embedding = sinusoidal_embedding_1d(self.freq_dim, timestep.flatten()).view(
                    inputs.shape[0],
                    -1,
                    self.freq_dim,
                )
                t = self.time_embedding(embedding)
                t_mod = self.time_projection(t).unflatten(2, (6, self.dim))
            else:
                t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
                t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        tokens, _ = self.patchify(inputs)
        if conditioning.payload["history_tokens"] is not None:
            tokens = torch.cat((conditioning.payload["history_tokens"], tokens), dim=1)
        return tokens, {"t": t.to(dtype=inputs.dtype), "t_mod": t_mod.to(dtype=inputs.dtype)}

    def mot_finalize(self, state):
        start = state.payload["history_length"]
        t = state.payload["t"]
        if t.ndim == 3:
            t = t[:, start:]
        return self.unpatchify(self.head(state.tokens[:, start:], t), state.payload["grid_size"])


class HWM0ActionDiT(HWM0DiT):
    def __init__(self, action_dim, state_dim, state_as_action_token=False, specified_action_dim=0, **kwargs):
        super().__init__(**kwargs)
        self.action_dim = action_dim + specified_action_dim  # total width for the shared flow scheduler
        self.specified_action_dim = specified_action_dim
        self.state_as_action_token = state_as_action_token
        self._init_embeddings()
        self.proprio_encoder = (
            None
            if state_as_action_token
            else nn.Sequential(
                nn.Linear(state_dim, self.text_dim),
                nn.SiLU(),
                nn.Linear(self.text_dim, self.text_dim),
            )
        )
        self.action_encoder = nn.Linear(action_dim, self.dim)
        self._init_blocks()
        self.freqs = precompute_freqs_cis(self.attn_hidden_dim // self.num_heads)
        self.head = nn.Linear(self.dim, action_dim)
        if specified_action_dim:
            self.specified_encoder = nn.Linear(specified_action_dim, self.dim, bias=False)
            nn.init.zeros_(self.specified_encoder.weight)
            self.specified_head = nn.Linear(self.dim, specified_action_dim)

    def new_action_adapter_weights(self):
        """Materialize just the new weights when the EEF20 expert was built on meta."""
        encoder, head = self.specified_encoder, self.specified_head
        fresh_head = nn.Linear(head.in_features, head.out_features, device="cpu", dtype=head.weight.dtype)
        return {
            "specified_encoder.weight": torch.zeros_like(encoder.weight, device="cpu"),
            "specified_head.weight": fresh_head.weight.detach(),
            "specified_head.bias": fresh_head.bias.detach(),
        }

    def prepare_conditioning(
        self, inputs, context, context_mask, valid_mask=None, frame_ids=None, *, condition=None
    ):
        seq_len = inputs.shape[1] + int(self.state_as_action_token)
        if seq_len > self.freqs.shape[0]:
            raise ValueError("Action token length exceeds RoPE cache")
        extra = {}
        if self.state_as_action_token:
            if condition is None:
                raise ValueError("State-prefix action requires request-local state and dimension masks")
            state, state_mask, action_mask = (condition[k] for k in ("state", "state_mask", "action_mask"))
            if (
                state.shape != (inputs.shape[0], 1, self.action_dim)
                or state_mask.shape != state.shape
                or action_mask.shape != inputs.shape
            ):
                raise ValueError("State-prefix condition shapes do not match actions")
            if self.specified_action_dim:
                extra["specified_action_mask"] = torch.cat(
                    (
                        state_mask[..., -self.specified_action_dim :],
                        action_mask[..., -self.specified_action_dim :],
                    ),
                    1,
                )
            valid = torch.cat((state_mask.any(-1), action_mask.any(-1)), 1)
            if valid_mask is not None:
                valid[:, 1:] &= valid_mask
            extra["observed_state"] = torch.where(state_mask, state, 0)
        else:
            # Preserve the legacy action padding contract.
            valid = torch.ones(inputs.shape[:2], device=inputs.device, dtype=torch.bool)
        layout = MoTTokenLayout({"action": valid}, frame_ids, valid)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(inputs.device)
        return self._prepare_conditioning(inputs, context, context_mask, layout, freqs=freqs, **extra)

    def _embed_step(self, inputs, timestep, conditioning):
        if self.state_as_action_token:
            inputs = torch.cat((conditioning.payload["observed_state"], inputs), 1)
            timestep = timestep[:, None].expand(-1, inputs.shape[1]).clone()
            timestep[:, 0] = 0
        with torch.amp.autocast("cuda", dtype=torch.float32):
            t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep.flatten()))
            t_mod = self.time_projection(t).reshape(*timestep.shape, 6, self.dim)
        if self.specified_action_dim:
            inputs, extra = inputs.split((self.action_encoder.in_features, self.specified_action_dim), dim=-1)
            extra = torch.where(conditioning.payload["specified_action_mask"], extra, 0)
        tokens = self.action_encoder(inputs)
        if self.specified_action_dim:
            tokens = tokens + self.specified_encoder(extra)
        return tokens, {"t_mod": t_mod.to(dtype=inputs.dtype)}

    def mot_finalize(self, state):
        tokens = state.tokens[:, 1:] if self.state_as_action_token else state.tokens
        eef = self.head(tokens)
        return torch.cat((eef, self.specified_head(tokens)), -1) if self.specified_action_dim else eef


@lru_cache(maxsize=32)
def _flash_available(device, dtype, head_dim, *, varlen=False):
    """Probe both directions without consuming RNG or retaining model gradients."""
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        from flash_attn import flash_attn_func

        # The cached probe must not add saved tensors to an enclosing model
        # checkpoint: recomputation skips the probe and would otherwise disagree.
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor, lambda tensor: tensor),
        ):
            q = torch.zeros(1, 8, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros_like(q, requires_grad=True)
            v = torch.zeros_like(q, requires_grad=True)
            if varlen:
                from flash_attn import flash_attn_varlen_func

                cu = torch.tensor([0, 8], device=device, dtype=torch.int32)
                flash_attn_varlen_func(q[0], k[0], v[0], cu, cu, 8, 8).sum().backward()
            else:
                flash_attn_func(q, k, v).sum().backward()
            torch.cuda.synchronize(device)
    except (ImportError, OSError) as exc:
        logging.getLogger(__name__).warning("Flash unavailable; using SDPA: %s", exc)
        return False
    except RuntimeError as exc:
        if not any(
            marker in str(exc).lower()
            for marker in (
                "no kernel image",
                "invalid device function",
                "flashattention only supports",
                "unsupported compute capability",
                "not compiled with cuda",
            )
        ):
            raise
        logging.getLogger(__name__).warning("Flash incompatible; using SDPA: %s", exc)
        return False
    return True


@dataclass
class _AttentionLayout:
    query_valid: torch.Tensor
    key_valid: torch.Tensor
    backend: str = "sdpa"
    mask: torch.Tensor | None = None
    query_indices: torch.Tensor | None = None
    key_indices: torch.Tensor | None = None
    cu_query: torch.Tensor | None = None
    cu_key: torch.Tensor | None = None
    max_query: int = 0
    max_key: int = 0


class HWM0LayerAttention:
    """Full video attention with request-local history visibility and padding masks."""

    def __init__(self, backend="flash"):
        self.backend = backend
        self._layouts = {}
        self._history_visibility = None

    def _layout(self, query_valid, key_valid, dtype, head_dim):
        """Resolve kernels/packing once, excluding padded keys."""
        layout = _AttentionLayout(query_valid, key_valid)
        device = key_valid.device
        if self.backend == "flash" and _flash_available(device, dtype, head_dim):
            if bool(key_valid.all()):
                layout.backend = "flash"
                return layout
            if _flash_available(device, dtype, head_dim, varlen=True):
                layout.backend = "varlen"
                q_lengths = query_valid.sum(-1, dtype=torch.int32)
                k_lengths = key_valid.sum(-1, dtype=torch.int32)
                active = (q_lengths > 0) & (k_lengths > 0)
                layout.query_indices = (query_valid & active[:, None]).flatten().nonzero().flatten()
                layout.key_indices = (key_valid & active[:, None]).flatten().nonzero().flatten()
                q_lengths, k_lengths = q_lengths[active], k_lengths[active]
                layout.cu_query = F.pad(q_lengths.cumsum(0, dtype=torch.int32), (1, 0))
                layout.cu_key = F.pad(k_lengths.cumsum(0, dtype=torch.int32), (1, 0))
                if q_lengths.numel():
                    layout.max_query = int(q_lengths.max())
                    layout.max_key = int(k_lengths.max())
                return layout
        layout.mask = key_valid[:, None, None, :]
        return layout

    @staticmethod
    def _attention_dtype(expert, state):
        # AMP may produce BF16 tokens while FP32 RMSNorm weights promote Q/K
        # back to FP32. Plan conservatively for every layer, as _attend used to
        # do from actual Q.dtype. Inspecting dtype metadata never synchronizes.
        dtype = state.tokens.dtype
        for block in expert.blocks:
            if not block.use_linear_attn:
                dtype = torch.promote_types(dtype, block.self_attn.norm_q.weight.dtype)
                dtype = torch.promote_types(dtype, block.self_attn.norm_k.weight.dtype)
        return dtype

    def prepare(self, branches, *, caches=()):
        """Return forward-local plans; checkpoint closures never mutate/rebuild them."""
        prepared = HWM0LayerAttention(self.backend)
        by_name = {branch.name: branch for branch in branches}
        video = by_name.get("video")
        video_valid = None
        video_dtype = None
        if video is not None:
            expert, state = video.expert, video.state
            history_length = state.payload.get("history_length", 0)
            dtype = video_dtype = self._attention_dtype(expert, state)
            video_valid = state.layout.valid_mask[:, history_length:]
            if history_length:
                prepared._history_visibility = self._history_mask(state)
            else:
                prepared._layouts["video"] = self._layout(
                    video_valid, video_valid, dtype, expert.mot_head_dim
                )
        elif caches:
            if len(caches) != 1 or caches[0].source_branch != "video" or set(by_name) != {"action"}:
                raise ValueError("HWM0 cached attention requires one action branch and one video cache")
            video_valid = caches[0].valid_mask
            for layer in caches[0].layers:
                if layer is not None:
                    video_dtype = (
                        layer.k.dtype
                        if video_dtype is None
                        else torch.promote_types(video_dtype, layer.k.dtype)
                    )
        action = by_name.get("action")
        if action is not None:
            valid = action.state.layout.valid_mask
            dtype, head_dim = self._attention_dtype(action.expert, action.state), action.expert.mot_head_dim
            prepared._layouts["action"] = self._layout(valid, valid, dtype, head_dim)
            if video_valid is not None:
                prepared._layouts["action_video"] = self._layout(
                    valid,
                    torch.cat((video_valid, valid), 1),
                    dtype if video_dtype is None else torch.promote_types(dtype, video_dtype),
                    head_dim,
                )
        return prepared

    def _attend(self, q, k, v, key_valid, query_valid, *, layout=None):
        if layout is None:
            layout = self._layout(query_valid, key_valid, q.dtype, q.shape[-1])
        if layout.backend == "flash":
            from flash_attn import flash_attn_func

            result = flash_attn_func(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
            )
            return result.transpose(1, 2) * layout.query_valid[:, None, :, None]
        if layout.backend == "varlen":
            from flash_attn import flash_attn_varlen_func

            if layout.max_query == 0:
                # Empty reductions retain zero K/V gradients without overflow
                # (or reading masked values) in low-precision tensors.
                return q * 0 + k[:, :, :0].sum() + v[:, :, :0].sum()
            queries = q.transpose(1, 2)
            packed = flash_attn_varlen_func(
                queries.flatten(0, 1).index_select(0, layout.query_indices),
                k.transpose(1, 2).flatten(0, 1).index_select(0, layout.key_indices),
                v.transpose(1, 2).flatten(0, 1).index_select(0, layout.key_indices),
                layout.cu_query,
                layout.cu_key,
                layout.max_query,
                layout.max_key,
                dropout_p=0.0,
                causal=False,
            )
            return (
                torch.zeros_like(queries)
                .flatten(0, 1)
                .index_copy(0, layout.query_indices, packed)
                .view_as(queries)
                .transpose(1, 2)
            )
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=layout.mask)
        return result * layout.query_valid[:, None, :, None]

    def _video(self, state, io):
        if io.attention_output is not None:  # gated layer
            return io.attention_output
        valid = state.layout.valid_mask
        if not state.payload.get("history_length", 0):
            return self._attend(io.q, io.k, io.v, valid, valid, layout=self._layouts.get("video"))
        mask = self._history_visibility
        if mask is None:
            mask = self._history_mask(state)
        out = F.scaled_dot_product_attention(io.q, io.k, io.v, attn_mask=mask[:, None])
        return out * valid[:, None, :, None]

    @staticmethod
    def _history_mask(state):
        """Video sees all video keys; only head queries also see valid history."""
        length = state.payload["history_length"]
        valid = state.layout.valid_mask
        groups = state.layout.groups
        mask = valid.new_ones((valid.shape[0], valid.shape[1], valid.shape[1]))
        mask[:, length:, :length] = groups["head"][:, length:, None]
        mask[:, :length, length:] = groups["current_head"][:, None, length:]
        return mask & valid[:, None, :]

    def _action(self, action, state, video_k, video_v, video_valid):
        key, value = action.k, action.v
        layout = self._layouts.get("action" if video_k is None else "action_video")
        valid = state.layout.valid_mask if layout is None else layout.key_valid
        if video_k is not None:
            key, value = torch.cat((video_k, key), 2), torch.cat((video_v, value), 2)
            if layout is None:
                valid = torch.cat((video_valid, valid), 1)
        return self._attend(action.q, key, value, valid, state.layout.valid_mask, layout=layout)

    def forward_with_cache(self, layer_idx, names, experts, states, ios, caches):
        if list(names) != ["action"] or len(caches) != 1 or caches[0].source_branch != "video":
            raise ValueError("HWM0 cached attention requires one action branch and one video cache")
        cache = caches[0]
        layer = cache.layers[layer_idx]
        return (
            self._action(
                ios[0],
                states[0],
                None if layer is None else (layer.cross_k if layer.cross_k is not None else layer.k),
                None if layer is None else layer.v,
                cache.valid_mask,
            ),
        )

    def __call__(self, layer_idx, names, experts, states, ios):
        by_name = dict(zip(names, range(len(names)), strict=True))
        if "video" not in by_name or set(names) - {"video", "action"}:
            raise ValueError("HWM0 layer attention requires video and optional action")
        vi = by_name["video"]
        video = self._video(states[vi], ios[vi])
        result = {"video": video}
        if "action" in by_name:
            ai = by_name["action"]
            # History is a video-head condition, never a direct action key.
            start = states[vi].payload.get("history_length", 0)
            result["action"] = self._action(
                ios[ai],
                states[ai],
                (
                    None
                    if ios[vi].k is None
                    else (ios[vi].cross_k if ios[vi].cross_k is not None else ios[vi].k)[:, :, start:]
                ),
                None if ios[vi].v is None else ios[vi].v[:, :, start:],
                states[vi].layout.valid_mask[:, start:],
            )
        return tuple(result[name] for name in names)


def _expert_config(wm):
    return dict(
        dim=wm.hidden_dim,
        ffn_dim=wm.ffn_dim,
        freq_dim=wm.freq_dim,
        text_dim=wm.text_dim,
        patch_size=tuple(wm.patch_size),
        num_heads=wm.num_heads,
        num_layers=wm.num_layers,
        layers_settings=list(wm.layers_settings),
        eps=wm.eps,
        seperated_timestep=True,
        gated_delta_chunk_size=wm.gated_delta_chunk_size,
    )


def build_video_dit(
    *,
    video_dit_config,
    device="cpu",
    torch_dtype=torch.float32,
    init_from_config_only=False,
    fast_weight_loading=False,
):
    wm = video_dit_config
    return build_model_for_loading(
        lambda: HWM0VideoDiT(
            in_dim=wm.in_dim,
            out_dim=wm.out_dim,
            enable_history_packing=bool(wm.get("history_packing", {}).get("enabled", False)),
            **_expert_config(wm),
        ),
        device=device,
        torch_dtype=torch_dtype,
        on_meta=init_from_config_only or fast_weight_loading,
    )


def build_action_dit(
    *,
    video_dit,
    action_config,
    action_dim,
    state_dim=None,
    device="cpu",
    torch_dtype=torch.float32,
    init_from_config_only=False,
):
    """Derive action attention geometry from the paired video, not a second config copy."""
    if action_config.get("init_payload") or action_config.get("require_init_payload", False):
        raise ValueError(
            "HWM0 action initialization uses trainer.pretrained_checkpoint, not Wan init_payload"
        )
    video = video_dit
    config = dict(
        dim=int(action_config["hidden_size"]),
        ffn_dim=int(action_config["ffn_size"]),
        text_dim=video.text_dim,
        freq_dim=video.freq_dim,
        eps=video.eps,
        patch_size=video.patch_size,
        num_heads=video.mot_num_heads,
        num_layers=video.mot_num_layers,
        attn_hidden_dim=video.attn_hidden_dim,
        layers_settings=["FA"] * video.mot_num_layers,
        gated_delta_chunk_size=video.gated_delta_chunk_size,
        seperated_timestep=False,
        action_dim=action_dim,
        state_dim=state_dim,
        specified_action_dim=action_config.get("specified_action_dim", 0),
        state_as_action_token=bool(action_config.get("state_as_action_token", False)),
    )
    return build_model_for_loading(
        lambda: HWM0ActionDiT(**config),
        device=device,
        torch_dtype=torch_dtype,
        on_meta=init_from_config_only,
    )
