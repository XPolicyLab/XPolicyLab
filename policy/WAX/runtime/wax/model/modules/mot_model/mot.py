# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, 1.0 (the "License");
"""Couple video and action tokens through masked attention at each layer.

Experts provide normalized queries, keys and values in [B, H, S, Dh] layout.
The attention mask selects which token groups can interact. Each expert then
processes its own slice of the attention output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint

from .dit import scaled_dot_product_attention

# ---------------------------------------------------------------------------
# Token layouts, per-request states and branch bindings
# ---------------------------------------------------------------------------


@dataclass
class MoTTokenLayout:
    """Per-branch token metadata used to compile attention masks / caches.

    Local groups must be mutually exclusive and together cover every token with
    ``valid_mask == True``.  The MoT / mask compiler only reads this; it does
    not interpret the *model* semantics of any group.

    Attributes:
        groups: local group name -> bool ``[B, S]``.  ``"video"`` for Wan,
            ``{"video", "context"}`` for a context expert, ``"action"`` for the action
            branch.
        frame_ids: int64 ``[B, S]``.  Time tokens carry ``0..T-1``; tokens
            without video-time semantics carry ``-1``.  ``None`` when the branch
            has no time semantics (e.g. plain action).
        valid_mask: bool ``[B, S]`` excluding padding tokens.
    """

    groups: dict[str, torch.Tensor]
    frame_ids: torch.Tensor | None
    valid_mask: torch.Tensor


@dataclass
class MoTExpertState:
    """Mutable per-branch state threaded through the MoT layer loop.

    ``tokens`` is the only field that may evolve layer-to-layer; ``layout`` and
    ``payload`` must be treated as read-only within a single forward so that
    gradient-checkpoint closures can safely capture them.

    Attributes:
        tokens: ``[B, S, D_model]``, the branch's full attention sequence.
        layout: :class:`MoTTokenLayout` (read-only).
        payload: opaque, expert-private conditioning (RoPE freqs, t_mod,
            cross-attention context/mask, head params, grid meta...).  Created
            and consumed only by the expert; the MoT never interprets it.
    """

    tokens: torch.Tensor
    layout: MoTTokenLayout
    payload: Any


@dataclass
class MoTBranchBinding:
    """Bind an expert and its per-request state to a named branch."""

    name: str
    expert: Any
    state: MoTExpertState


@dataclass
class MoTLayerIO:
    """Per-(layer, branch) Q/K/V + residual produced by ``mot_layer_qkv``.

    ``q``/``k``/``v`` are already head-reshaped, q/k-normed and RoPE-applied
    (all done inside the expert) and laid out as ``[B, H, S, Dh]``.  ``residual``
    is the pre-attention ``x`` for the residual path.  ``payload`` carries this
    layer's expert-private post-attention inputs (gates / shifts / scales /
    cross-attention context).
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    residual: torch.Tensor
    payload: Any
    cross_k: torch.Tensor | None = None
    cross_q: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Directed attention rules
# ---------------------------------------------------------------------------


_ALLOWED_MODES = ("full", "key_first_frame", "first_frame_causal")


@dataclass(frozen=True)
class InteractionRule:
    """A single directed allow-rule ``query <- key`` under a given ``mode``.

    Group refs are global ``"<branch>.<local_group>"`` strings, e.g.
    ``"video.video"``, ``"action.action"``.  Modes:

      * ``full``: query group reads all valid key-group tokens.
      * ``key_first_frame``: query group reads only key tokens with
        ``frame_ids == 0``.
      * ``first_frame_causal``: first-frame query tokens (``frame_ids == 0``)
        read only first-frame keys; all other query tokens read all valid keys.
    """

    query: str
    key: str
    mode: str

    def __post_init__(self):
        if self.mode not in _ALLOWED_MODES:
            raise ValueError(f"InteractionRule mode must be one of {_ALLOWED_MODES}, got {self.mode!r}")
        for ref, label in ((self.query, "query"), (self.key, "key")):
            if not isinstance(ref, str) or "." not in ref:
                raise ValueError(f"InteractionRule {label} must be a '<branch>.<group>' ref, got {ref!r}")


@dataclass
class LayerKVCache:
    """Cache keys after normalization and RoPE, along with the corresponding values."""

    k: torch.Tensor
    v: torch.Tensor
    token_indices: torch.Tensor  # int64 [B, S_cache], original positions in branch seq
    cross_k: torch.Tensor | None = None


@dataclass
class BranchKVCache:
    """A cached key-branch usable as a read-only key side in ``forward_with_cache``.

    Token group membership and per-sample validity survive export, so the same
    mask compiler handles live branches and variable-length cached conditions.
    """

    source_branch: str
    exported_groups: tuple[str, ...]
    exported_global_groups: tuple[str, ...]
    valid_mask: torch.Tensor  # bool [B, S_cache]
    frame_ids: torch.Tensor | None  # int64 [B, S_cache]
    group_masks: dict[str, torch.Tensor]  # global group -> bool [B, S_cache]
    layers: list[LayerKVCache] = field(default_factory=list)

    @property
    def num_layers(self) -> int:
        return len(self.layers)


# ---------------------------------------------------------------------------


class MoT(torch.nn.Module):
    """Shared backbone-agnostic MoT layer.

    Holds no experts and no trainable weights.  Experts are passed as runtime
    references inside :class:`MoTBranchBinding`.  Use :meth:`validate_expert` at
    framework construction time for early capability checks; per-call consistency
    (layer / head / head_dim / batch / dtype / device across bindings) is
    enforced in :meth:`forward`.
    """

    def __init__(
        self,
        *,
        gradient_checkpoint: bool = False,
        cross_rotary_pair: tuple[str, str] | None = None,
        bidirectional_cross_rotary: bool = False,
    ):
        super().__init__()
        self.gradient_checkpoint = bool(gradient_checkpoint)
        self.cross_rotary_pair = cross_rotary_pair
        self.bidirectional_cross_rotary = bidirectional_cross_rotary

    # -- construction-time capability check --------------------------------

    @staticmethod
    def validate_expert(expert: Any) -> list[str]:
        """Report missing expert capabilities at model construction."""
        problems: list[str] = []
        for prop in ("mot_num_layers", "mot_num_heads", "mot_head_dim"):
            if not hasattr(expert, prop):
                problems.append(f"missing property '{prop}'")
            else:
                try:
                    val = getattr(expert, prop)
                    int(val)
                except (TypeError, ValueError) as e:
                    problems.append(f"property '{prop}' not int-convertible: {e}")
        for meth in ("mot_layer_qkv", "mot_layer_post_attention", "mot_finalize"):
            if not callable(getattr(expert, meth, None)):
                problems.append(f"missing method '{meth}'")
        return problems

    # -- per-call consistency validation ----------------------------------

    @staticmethod
    def _validate_bindings(branches: Sequence[MoTBranchBinding]) -> tuple[int, int, int, int, torch.device, torch.dtype]:
        if len(branches) == 0:
            raise ValueError("`branches` must contain at least one MoTBranchBinding.")
        names = [b.name for b in branches]
        if len(set(names)) != len(names):
            raise ValueError(f"Branch names must be unique within a forward, got {names}")

        first = branches[0]
        num_layers = int(first.expert.mot_num_layers)
        num_heads = int(first.expert.mot_num_heads)
        head_dim = int(first.expert.mot_head_dim)
        batch = int(first.state.tokens.shape[0])
        device = first.state.tokens.device
        dtype = first.state.tokens.dtype

        for b in branches[1:]:
            if int(b.expert.mot_num_layers) != num_layers:
                raise ValueError(
                    "All branches must share num_layers; " f"got {num_layers} and {int(b.expert.mot_num_layers)}"
                )
            if int(b.expert.mot_num_heads) != num_heads:
                raise ValueError(
                    "All branches must share num_heads; " f"got {num_heads} and {int(b.expert.mot_num_heads)}"
                )
            if int(b.expert.mot_head_dim) != head_dim:
                raise ValueError("All branches must share head_dim; " f"got {head_dim} and {int(b.expert.mot_head_dim)}")
            if int(b.state.tokens.shape[0]) != batch:
                raise ValueError(
                    "All branches must share batch size; " f"got {batch} and {int(b.state.tokens.shape[0])}"
                )
            if b.state.tokens.device != device or b.state.tokens.dtype != dtype:
                raise ValueError("All branch tokens must share device and dtype.")
        return num_layers, num_heads, head_dim, batch, device, dtype

    # -- SDPA wrapper -----------------------------------------------------

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        num_heads: int,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q, k, v):
            return scaled_dot_product_attention(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=attn_mask)

        return _forward(q_cat, k_cat, v_cat)

    def _branch_attention(self, query_names, ios, key_names, keys, values, cross_keys, attention_mask, num_heads):
        """Keep native self RoPE; substitute video keys only for action queries.

        Each query branch still uses one softmax over all permitted keys.
        """
        pair = self.cross_rotary_pair
        if pair is None or pair[0] not in query_names or pair[1] not in key_names:
            return self._mixed_attention(
                torch.cat([io.q for io in ios], dim=2),
                torch.cat(keys, dim=2),
                torch.cat(values, dim=2),
                attention_mask,
                num_heads,
            )
        index = key_names.index(pair[1])
        if cross_keys[index] is None:
            raise ValueError("Temporal cross-modal attention requires alternate video keys, including in caches")
        native = torch.cat(keys, dim=2)
        alternate = torch.cat([cross_keys[i] if i == index else key for i, key in enumerate(keys)], dim=2)
        joined_values = torch.cat(values, dim=2)
        outputs, start = [], 0
        for name, io in zip(query_names, ios, strict=True):
            end = start + io.q.shape[2]
            query_mask = attention_mask[..., start:end, :]
            if self.bidirectional_cross_rotary and name == pair[1] and pair[0] in key_names:
                if io.cross_q is None:
                    raise ValueError("Bidirectional temporal attention requires alternate video queries")
                # Disjoint feature halves encode native video/video scores and
                # temporal video/action scores in ONE SDPA/softmax. Pad V too
                # so fused kernels retain equal Q/K/V head widths; slice it back.
                query = torch.cat((io.q, io.cross_q), dim=-1)
                key = torch.cat(
                    [
                        (
                            torch.cat((torch.zeros_like(k), k), dim=-1)
                            if key_name == pair[0]
                            else torch.cat((k, torch.zeros_like(k)), dim=-1)
                        )
                        for key_name, k in zip(key_names, keys, strict=True)
                    ],
                    dim=2,
                )
                output = F.scaled_dot_product_attention(
                    query,
                    key,
                    F.pad(joined_values, (0, io.q.shape[-1])),
                    attn_mask=query_mask,
                    scale=io.q.shape[-1] ** -0.5,
                )
                outputs.append(output[..., : io.q.shape[-1]])
                start = end
                continue
            keys_for_query = alternate if name == pair[0] else native
            outputs.append(self._mixed_attention(io.q, keys_for_query, joined_values, query_mask, num_heads))
            start = end
        return torch.cat(outputs, dim=2)

    # Coupled forward pass

    def forward(
        self,
        branches: Sequence[MoTBranchBinding],
        attention_mask: torch.Tensor,
    ) -> dict[str, MoTExpertState]:
        """Update branch tokens while preserving the layout and payload for each expert."""
        num_layers, num_heads, _, _, _, _ = self._validate_bindings(branches)
        _check_attention_mask(attention_mask, branches, cache_branches=())

        # Mutable per-branch state; rebind the binding's state each layer.
        states: dict[str, MoTExpertState] = {b.name: b.state for b in branches}
        seq_lens = [int(b.state.tokens.shape[1]) for b in branches]
        names = [b.name for b in branches]
        experts = [b.expert for b in branches]

        for layer_idx in range(num_layers):
            payloads_before = [id(states[n].payload) for n in names]
            layer_states = tuple(states[name] for name in names)

            def coupled_layer(
                *tokens: torch.Tensor,
                _layer_idx: int = layer_idx,
                _layer_states: tuple[MoTExpertState, ...] = layer_states,
            ) -> tuple[torch.Tensor, ...]:
                current_states = tuple(
                    MoTExpertState(tokens=token, layout=state.layout, payload=state.payload)
                    for token, state in zip(tokens, _layer_states, strict=True)
                )
                ios = tuple(
                    expert.mot_layer_qkv(_layer_idx, state)
                    for expert, state in zip(experts, current_states, strict=True)
                )
                mixed = self._branch_attention(
                    names,
                    ios,
                    names,
                    [io.k for io in ios],
                    [io.v for io in ios],
                    [io.cross_k for io in ios],
                    attention_mask,
                    num_heads,
                )

                next_tokens = []
                start = 0
                for seq_len, io, expert, state in zip(seq_lens, ios, experts, current_states, strict=True):
                    end = start + seq_len
                    next_state = expert.mot_layer_post_attention(
                        _layer_idx,
                        mixed[:, :, start:end, :],
                        io,
                        state,
                    )
                    if id(next_state.payload) != id(state.payload):
                        raise RuntimeError(
                            "Expert rebound payload within a coupled MoT layer; "
                            "payload must remain read-only for gradient checkpointing."
                        )
                    next_tokens.append(next_state.tokens)
                    start = end
                return tuple(next_tokens)

            input_tokens = tuple(state.tokens for state in layer_states)
            if self.gradient_checkpoint and torch.is_grad_enabled():
                output_tokens = torch_checkpoint.checkpoint(
                    coupled_layer,
                    *input_tokens,
                    use_reentrant=False,
                )
            else:
                output_tokens = coupled_layer(*input_tokens)
            states = {
                name: MoTExpertState(tokens=token, layout=state.layout, payload=state.payload)
                for name, token, state in zip(names, output_tokens, layer_states, strict=True)
            }

            # Preserve the payload identity across layers.
            for n, before in zip(names, payloads_before, strict=True):
                if id(states[n].payload) != before:
                    raise RuntimeError(
                        f"Branch '{n}' rebound payload during layer {layer_idx}; "
                        "payload must be read-only within a forward (gradient-"
                        "checkpoint closure invariant)."
                    )

        return states


# ---------------------------------------------------------------------------
# Mask shape validation
# ---------------------------------------------------------------------------


def _branch_seq_len(branch: MoTBranchBinding) -> int:
    return int(branch.state.tokens.shape[1])


def _cache_seq_len(cache: BranchKVCache) -> int:
    return int(cache.layers[0].k.shape[2])


def _check_attention_mask(
    attention_mask: torch.Tensor,
    branches: Sequence[MoTBranchBinding],
    *,
    cache_branches: Sequence[BranchKVCache],
) -> None:
    if attention_mask.ndim not in (2, 4):
        raise ValueError(f"`attention_mask` must be 2D [Sq, Sk] or 4D [B, 1, Sq, Sk], got {tuple(attention_mask.shape)}")
    sq = sum(_branch_seq_len(b) for b in branches)
    sk = sum(_cache_seq_len(c) for c in cache_branches) + sum(_branch_seq_len(b) for b in branches)
    actual = tuple(attention_mask.shape)
    if attention_mask.ndim == 2:
        if actual != (sq, sk):
            raise ValueError(f"`attention_mask` shape {actual} != expected [Sq, Sk] = [{sq}, {sk}]")
    else:
        if actual[1:] != (1, sq, sk):
            raise ValueError(
                f"`attention_mask` shape {actual} != expected [B, 1, Sq, Sk] = " f"[{actual[0]}, 1, {sq}, {sk}]"
            )


# ---------------------------------------------------------------------------
# Mask compiler: resolved policy + layouts -> bool attention mask
# ---------------------------------------------------------------------------


def _branch_group_masks(branch: MoTBranchBinding) -> dict[str, torch.Tensor]:
    """Global-group -> bool [B, S] masks for a live branch."""
    device = branch.state.tokens.device
    return {f"{branch.name}.{gname}": gmask.to(device) for gname, gmask in branch.state.layout.groups.items()}


def _cache_group_masks(cache: BranchKVCache) -> dict[str, torch.Tensor]:
    """Preserve each exported group's actual membership, including history padding."""
    return cache.group_masks


def _gather_global_groups(
    bindings: Sequence[Any], group_mask_getter
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate per-binding group masks / valid / frame along the sequence dim.

    Returns ``(global_masks, valid[B, S_total], frame[B, S_total], S_total)``.
    ``global_masks`` maps each global group name to a bool ``[B, S_total]``
    tensor (only True over the binding(s) that define that group).
    """
    B = int(_first_batch(bindings))
    device = _first_device(bindings)
    # First pass: total sequence length across bindings.
    sizes = []
    for b in bindings:
        gmasks = group_mask_getter(b)
        sizes.append(int(next(iter(gmasks.values())).shape[1]))
    s_total = sum(sizes)

    global_masks: dict[str, torch.Tensor] = {}
    valid_parts: list[torch.Tensor] = []
    frame_parts: list[torch.Tensor] = []
    offset = 0
    for b, s in zip(bindings, sizes, strict=True):
        gmasks = group_mask_getter(b)
        # Each group mask is [B, s]; zero-pad it into the full [B, s_total]
        # sequence so global_masks[gname] is True only over this binding.
        for gname, gmask in gmasks.items():
            if gmask.shape != (B, s):
                raise ValueError(f"Group '{gname}' mask shape {tuple(gmask.shape)} != ({B}, {s})")
            padded = torch.zeros((B, s_total), dtype=torch.bool, device=device)
            padded[:, offset : offset + s] = gmask
            if gname in global_masks:
                global_masks[gname] = global_masks[gname] | padded
            else:
                global_masks[gname] = padded
        bvalid = torch.zeros((B, s), dtype=torch.bool, device=device)
        for gmask in gmasks.values():
            bvalid = bvalid | gmask
        valid_parts.append(bvalid)
        frame_parts.append(_binding_frame(b))
        offset += s
    valid = torch.cat(valid_parts, dim=1) if valid_parts else torch.empty((B, 0), dtype=torch.bool, device=device)
    frame = torch.cat(frame_parts, dim=1) if frame_parts else torch.empty((B, 0), dtype=torch.long, device=device)
    return global_masks, valid, frame, s_total


def _first_batch(bindings: Sequence[Any]) -> int:
    b = bindings[0]
    if isinstance(b, BranchKVCache):
        return int(b.valid_mask.shape[0])
    return int(b.state.tokens.shape[0])


def _first_device(bindings: Sequence[Any]) -> torch.device:
    b = bindings[0]
    if isinstance(b, BranchKVCache):
        return b.valid_mask.device
    return b.state.tokens.device


def _binding_frame(b: Any) -> torch.Tensor:
    if isinstance(b, BranchKVCache):
        B, S = b.valid_mask.shape
        dev = b.valid_mask.device
        if b.frame_ids is not None:
            return b.frame_ids.to(dev)
        return torch.full((B, S), -1, dtype=torch.long, device=dev)
    layout = b.state.layout
    B, S = b.state.tokens.shape[0], b.state.tokens.shape[1]
    dev = b.state.tokens.device
    if layout.frame_ids is not None:
        f = layout.frame_ids.to(dev)
        if f.shape != (B, S):
            raise ValueError(f"Branch '{b.name}' frame_ids shape {tuple(f.shape)} != ({B}, {S})")
        return f
    return torch.full((B, S), -1, dtype=torch.long, device=dev)


def compile_attention_mask(
    *,
    query_bindings: Sequence[MoTBranchBinding],
    key_bindings: Sequence[Any],
    rules: Sequence[InteractionRule],
    default_deny: bool = True,
) -> torch.Tensor:
    """Build an attention mask with key columns ordered by key_bindings.

    Every valid query must see at least one valid key. A common mask has
    shape [Sq, Sk]. Per-sample masks have shape [B, 1, Sq, Sk].
    """
    q_groups, q_valid, q_frame, s_q = _gather_global_groups(query_bindings, _branch_group_masks)

    def _key_group_masks(kb):
        if isinstance(kb, BranchKVCache):
            return _cache_group_masks(kb)
        return _branch_group_masks(kb)

    k_groups, k_valid, k_frame, s_k = _gather_global_groups(key_bindings, _key_group_masks)

    B = int(q_valid.shape[0])
    device = q_valid.device
    mask = torch.zeros((B, s_q, s_k), dtype=torch.bool, device=device)
    for rule in rules:
        if rule.query not in q_groups or rule.key not in k_groups:
            # Skip optional groups absent from this token layout.
            continue
        q_sel = q_groups[rule.query] & q_valid  # [B, Sq]
        k_sel = k_groups[rule.key] & k_valid  # [B, Sk]
        if rule.mode == "full":
            allow = k_sel  # [B, Sk]
        elif rule.mode == "key_first_frame":
            allow = k_sel & (k_frame == 0)  # [B, Sk]
        elif rule.mode == "first_frame_causal":
            # First-frame query rows (frame==0) read only first-frame keys;
            # all other query rows read all valid keys of this group.
            k_ff = k_sel & (k_frame == 0)  # [B, Sk]
            q_ff = q_frame == 0  # [B, Sq]
            allow = torch.where(
                q_ff.unsqueeze(-1),
                k_ff.unsqueeze(1).expand(-1, s_q, -1),
                k_sel.unsqueeze(1).expand(-1, s_q, -1),
            )  # [B, Sq, Sk]
            mask = mask | (q_sel.unsqueeze(-1) & allow)
            continue
        else:  # pragma: no cover - guarded by InteractionRule.__post_init__
            raise ValueError(f"Unsupported mode: {rule.mode}")
        mask = mask | (q_sel.unsqueeze(-1) & allow.unsqueeze(1))

    # --- structural safety ----------------------------------------------
    visible = mask.any(dim=-1)  # [B, Sq]
    bad = q_valid & ~visible
    if bad.any():
        n = int(bad.sum().item())
        raise ValueError(
            f"Structural mask safety: {n} valid query token(s) have no visible key; "
            "every valid query group needs at least one allow-rule."
        )

    # --- collapse to 2D when batch-uniform --------------------------------
    batch_uniform = bool((mask == mask[0:1]).all().item())
    if batch_uniform:
        return mask[0].contiguous()  # [Sq, Sk]
    return mask.unsqueeze(1).contiguous()  # [B, 1, Sq, Sk]
