"""Mix video and action experts through shared attention.

Provenance:
    Internal source: archived NOE extraction (F047).
    Source SHA256: 9aa84345fe8c62530348e8c05048999472bd98c9139ba0aaf770f6c76dc21351.
    Upstream: FastWAM: src/fastwam/models/wan22/mot.py
    Local changes: The internal integration adaptation adds row-block attention, compiled block helpers and checkpoint-layer controls; NOE retains the audited implementation.
    Audit record: F047 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
    Public comparison revision: FastWAM 7faa71108368fbb3b6885649f112af607427a2d4.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn

from .wan_video_dit import flash_attention, modulate, rope_apply

logger = logging.getLogger(__name__)


class MoT(nn.Module):
    """Retain the source ``MoT`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::MoT; see module provenance (F047). FastWAM lineage
        via internal integration; see the pinned comparison in the module record.
    """

    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
        require_action_expert: bool = True,
    ):
        """Retain the source ``MoT.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::MoT.__init__; see module provenance (F047). FastWAM
            lineage via internal integration; see the pinned comparison in the module record.
        """
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if require_action_expert and (
            "video" not in mixtures or "action" not in mixtures
        ):
            raise ValueError(
                "`mixtures` must include both 'video' and 'action' experts."
            )
        if not require_action_expert and set(mixtures) != {"video"}:
            raise ValueError("A shared stack must own exactly one video backbone")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        # When set, only layers below this index use activation checkpointing
        # (mixed attention and post blocks); later layers keep activations.
        # None keeps the per-expert and mixed-attention flags.
        self.checkpoint_layer_limit: Optional[int] = None
        # Set by FastWAM around a forward whose joint mask is two dense row blocks:
        # rows [0, n) attend to keys [0, n), rows [n, S) attend to all keys.
        self.attention_row_split: Optional[int] = None
        self._compiled_pre_attention = None
        self._compiled_post_block = None
        if mot_checkpoint_mixed_attn:
            logger.info(
                "Using gradient checkpointing for mixture attention. This will save memory but use more computation."
            )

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
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )

        logger.info(
            f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}"
        )
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(
                f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B"
            )

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        """Retain the source ``MoT._split_modulation`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::MoT._split_modulation; see module provenance
            (F047). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            base_mod + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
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
        attention_mask: torch.Tensor,
        checkpoint: Optional[bool] = None,
    ) -> torch.Tensor:
        """Retain the source ``MoT._mixed_attention`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::MoT._mixed_attention; see module provenance (F047).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        attn_mask = attention_mask.to(device=q_cat.device)
        # Read once: activation-checkpoint recompute runs after the caller resets it.
        row_split = self.attention_row_split

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            """Retain the source ``MoT._mixed_attention._forward`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::MoT._mixed_attention._forward; see module
                provenance (F047).
            """
            if row_split is not None:
                n = int(row_split)
                head = flash_attention(
                    q=q[:, :n], k=k[:, :n], v=v[:, :n], num_heads=self.num_heads
                )
                rest = flash_attention(q=q[:, n:], k=k, v=v, num_heads=self.num_heads)
                return torch.cat([head, rest], dim=1)
            return flash_attention(
                q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask
            )

        if checkpoint is None:
            checkpoint = self.mot_checkpoint_mixed_attn
        if checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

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
        """Retain the source ``MoT._apply_expert_post_block`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::MoT._apply_expert_post_block; see module provenance
            (F047). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    @classmethod
    def _expert_pre_attention(cls, block, x: torch.Tensor, t_mod: torch.Tensor):
        """Modulated norm and Q/K/V projections of one expert block (before RoPE).

        Provenance:
            Extracted from archived NOE source::MoT._expert_pre_attention; see module provenance
            (F047).
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            cls._split_modulation(block, t_mod)
        )
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)
        return q, k, v, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def enable_compiled_blocks(self) -> None:
        """Run each expert's pre- and post-attention math through torch.compile.

        Training only; layers with the same structure share one compiled graph.
        The mixed attention and RoPE stay eager.

        Provenance:
            Extracted from archived NOE source::MoT.enable_compiled_blocks; see module provenance
            (F047).
        """
        self._compiled_pre_attention = torch.compile(
            MoT._expert_pre_attention, dynamic=False
        )
        self._compiled_post_block = torch.compile(
            MoT._apply_expert_post_block, dynamic=False
        )

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.

        Provenance:
            Extracted from archived NOE source::MoT._build_expert_attention_io; see module
            provenance (F047). FastWAM lineage via internal integration; see the pinned comparison in the
            module record.
        """
        pre_attention = (
            self._compiled_pre_attention
            if self.training and self._compiled_pre_attention is not None
            else self._expert_pre_attention
        )
        q, k, v, gate_msa, shift_mlp, scale_mlp, gate_mlp = pre_attention(
            block, x, t_mod
        )

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(
            getattr(expert, "use_gradient_checkpointing", False)
        )
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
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
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.

        Provenance:
            Extracted from archived NOE source::MoT._apply_post_with_optional_checkpoint; see
            module provenance (F047). FastWAM lineage via internal integration; see the pinned comparison in
            the module record.
        """

        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            """Retain the source ``MoT._apply_post_with_optional_checkpoint._post_fn`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::MoT._apply_post_with_optional_checkpoint._post_fn;
                see module provenance (F047). FastWAM lineage via internal integration; see the pinned comparison
                in the module record.
            """
            post_block = (
                self._compiled_post_block
                if self.training and self._compiled_post_block is not None
                else self._apply_expert_post_block
            )
            return post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]

        Provenance:
            Extracted from archived NOE source::MoT.prefill_video_cache; see module provenance
            (F047). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            # Video prefill uses only video self-attention mask.
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            # Update video tokens for the next layer and persist current layer K/V.
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        expert_name: str = "action",
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].

        Provenance:
            Extracted from archived NOE source::MoT.forward_action_with_video_cache; see module
            provenance (F047). FastWAM lineage via internal integration; see the pinned comparison in the
            module record.
        """
        if expert_name not in self.mixtures:
            raise ValueError(
                "MoT requires `action` expert for `forward_action_with_video_cache`."
            )
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(
                f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}"
            )
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(
                f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}"
            )

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        # Use the action query rows from the joint [video+action] mask.
        action_attention_mask = attention_mask[
            video_seq_len:total_seq_len, :total_seq_len
        ]

        expert = self.mixtures[expert_name]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Action query/key/value are still step-dependent and must be recomputed each step.
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            # Mixed attention: action queries attend to cached video K/V plus current action K/V.
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
    ):
        """Retain the source ``MoT.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::MoT.forward; see module provenance (F047).
        """
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(
                f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}"
            )
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(
                f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}"
            )

        tokens_all = {k: v for k, v in embeds_all.items()}

        for layer_idx in range(self.num_layers):
            layer_checkpoint = (
                None
                if self.checkpoint_layer_limit is None
                else layer_idx < self.checkpoint_layer_limit
            )
            tokens_all = self._forward_layer(
                tokens_all,
                freqs_all,
                context_all,
                t_mod_all,
                layer_idx=layer_idx,
                attention_mask=attention_mask,
                checkpoint=layer_checkpoint,
            )
        return tokens_all

    def _forward_layer(
        self,
        tokens_all: Dict[str, torch.Tensor],
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        *,
        layer_idx: int,
        attention_mask: torch.Tensor,
        checkpoint: Optional[bool],
    ) -> Dict[str, torch.Tensor]:
        """One joint layer; keep its inputs immutable for caller recomputation.

        Provenance:
            Extracted from archived NOE source::MoT._forward_layer; see module provenance (F047).
        """
        q_chunks, k_chunks, v_chunks = [], [], []
        cached, seq_lens = {}, []
        for name in self.expert_order:
            expert = self.mixtures[name]
            block = expert.blocks[layer_idx]
            x = tokens_all[name]
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=freqs_all[name],
                t_mod=t_mod_all[name],
            )
            q_chunks.append(q)
            k_chunks.append(k)
            v_chunks.append(v)
            seq_lens.append(x.shape[1])
            cached[name] = {
                "block": block,
                "residual_x": residual_x,
                "gate_msa": gate_msa,
                "shift_mlp": shift_mlp,
                "scale_mlp": scale_mlp,
                "gate_mlp": gate_mlp,
                "use_gradient_checkpointing": (
                    use_gradient_checkpointing if checkpoint is None else checkpoint
                ),
            }

        q_cat = torch.cat(q_chunks, dim=1)
        k_cat = torch.cat(k_chunks, dim=1)
        v_cat = torch.cat(v_chunks, dim=1)
        total_seq = q_cat.shape[1]
        if attention_mask.shape[0] != total_seq:
            raise ValueError(
                "Attention mask seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
            )
        mixed = self._mixed_attention(
            q_cat=q_cat,
            k_cat=k_cat,
            v_cat=v_cat,
            attention_mask=attention_mask,
            checkpoint=checkpoint,
        )

        updated = dict(tokens_all)
        start = 0
        for name, seq_len in zip(self.expert_order, seq_lens):
            end = start + seq_len
            state = cached[name]
            updated[name] = self._apply_post_with_optional_checkpoint(
                block=state["block"],
                residual_x=state["residual_x"],
                gate_msa=state["gate_msa"],
                shift_mlp=state["shift_mlp"],
                scale_mlp=state["scale_mlp"],
                gate_mlp=state["gate_mlp"],
                use_gradient_checkpointing=state["use_gradient_checkpointing"],
                mixed_slice=mixed[:, start:end, :],
                context_payload=context_all.get(name),
            )
            start = end
        return updated
