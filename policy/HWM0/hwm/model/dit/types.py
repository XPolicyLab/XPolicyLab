from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import torch


@dataclass
class MoTTokenLayout:
    """Per-branch token metadata used to compile attention masks / caches.

    Local groups must be mutually exclusive and together cover every token with
    ``valid_mask == True``.  The MoT / mask compiler only reads this; it does
    not interpret the *model* semantics of any group.

    Attributes:
        groups: local group name -> bool ``[B, S]``.  ``"video"`` for Wan,
            ``{"video", "context"}`` for LingBot, ``"action"`` for the action
            branch.
        frame_ids: int64 ``[B, S]``.  Time tokens carry ``0..T-1``; tokens
            without video-time semantics carry ``-1``.  ``None`` when the branch
            has no time semantics (e.g. plain action).
        valid_mask: bool ``[B, S]`` excluding padding tokens.
    """

    groups: dict[str, torch.Tensor]
    frame_ids: torch.Tensor | None
    valid_mask: torch.Tensor


@dataclass(frozen=True)
class MoTExpertConditioning:
    """Request-local fixed expert inputs, without tokens or time modulation.

    ``payload`` is expert-private and read-only. Input metadata validates reuse
    without retaining the noisy input or an initial forward state. The MoT
    executor still consumes only :class:`MoTExpertState`.
    """

    layout: MoTTokenLayout
    payload: Any
    input_shape: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype

    def validate_input(self, inputs: torch.Tensor) -> None:
        if tuple(inputs.shape) != self.input_shape:
            raise ValueError("Input shape must match the prepared conditioning layout.")
        if inputs.device != self.device or inputs.dtype != self.dtype:
            raise ValueError("Input device/dtype must match the prepared conditioning.")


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
    """A bound (branch-name, expert, state) triple passed into a MoT forward.

    The ``expert`` is a runtime reference, NOT registered as a MoT submodule
    (the framework owns it).  The same expert may bind multiple independent
    states (e.g. future IDM ``noisy_video`` / ``cond_video``).
    """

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

    q: torch.Tensor | None
    k: torch.Tensor | None
    v: torch.Tensor | None
    residual: torch.Tensor
    payload: Any
    # An expert-local attention result (e.g. recurrent attention), NOT a
    # completed layer. The owning expert still runs post-attention exactly once.
    attention_output: torch.Tensor | None = None
    cross_k: torch.Tensor | None = None  # Optional alternate rotary keys for directed cross-branch reads.

    def __post_init__(self):
        qkv = (self.q, self.k, self.v)
        if self.attention_output is None:
            if any(value is None for value in qkv):
                raise ValueError("MoTLayerIO requires all Q/K/V or an attention_output")
        elif any(value is not None for value in qkv):
            raise ValueError("Q/K/V and attention_output are mutually exclusive")
