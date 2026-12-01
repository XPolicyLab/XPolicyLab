"""Exact dense row blocks for the Open-HumanWAM visibility patterns.

Provenance:
    Internal source: archived NOE extraction (F059).
    Source SHA256: b3d78bde6631bdaed0d6b0a2aeb016d2942b0552865a9d10f2773bf84ac46c36.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F059 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention
from torch.utils.checkpoint import checkpoint as _checkpoint

from noe_wam.model.modules.wam.mot import MoT

from .artifacts import sha256_file


@dataclass(frozen=True)
class RowBlocks:
    """Each query row reads ordered, disjoint key spans in one attention call.

    Provenance:
        Extracted from archived NOE source::RowBlocks; see module provenance (F059).
    """

    shape: tuple[int, int]
    regions: tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...]
    ndim = 2

    def __post_init__(self):
        """Retain the source ``RowBlocks.__post_init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::RowBlocks.__post_init__; see module provenance
            (F059).
        """
        n, keys = self.shape
        start = 0
        for q0, q1, spans in self.regions:
            if q0 != start or not q0 < q1 <= n or not spans:
                raise ValueError("Invalid or overlapping attention rectangles")
            end = 0
            for k0, k1 in spans:
                if not end <= k0 < k1 <= keys:
                    raise ValueError("Attention key spans must be ordered and disjoint")
                end = k1
            start = q1
        if start != n or n < 1:
            raise ValueError("Every query must have exactly one nonempty key block")

    def __getitem__(self, slices):
        # The inherited MoT cache path slices joint query rows or the video square.
        """Retain the source ``RowBlocks.__getitem__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::RowBlocks.__getitem__; see module provenance
            (F059).
        """
        rows, cols = slices
        q0, q1, qs = rows.indices(self.shape[0])
        k0, k1, ks = cols.indices(self.shape[1])
        if qs != 1 or ks != 1:
            raise ValueError("Attention block slices must be contiguous")
        out = tuple(
            (
                max(a, q0) - q0,
                min(b, q1) - q0,
                tuple(
                    (max(c, k0) - k0, min(d, k1) - k0)
                    for c, d in spans
                    if max(c, k0) < min(d, k1)
                ),
            )
            for a, b, spans in self.regions
            if max(a, q0) < min(b, q1)
        )
        return RowBlocks((q1 - q0, k1 - k0), out)


@dataclass(frozen=True)
class KeyMaskedBlocks:
    """Shared row layout and per-sample camera keys, without B*S*S storage.

    Provenance:
        Extracted from archived NOE source::KeyMaskedBlocks; see module provenance (F059).
    """

    layout: RowBlocks
    valid: torch.Tensor
    ndim = 2

    def __post_init__(self):
        """Retain the source ``KeyMaskedBlocks.__post_init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::KeyMaskedBlocks.__post_init__; see module
            provenance (F059).
        """
        if (
            self.valid.ndim != 2
            or self.valid.shape[1] != self.shape[1]
            or self.valid.dtype != torch.bool
        ):
            raise ValueError("Camera key mask must be boolean [B,K]")

    @property
    def shape(self):
        """Retain the source ``KeyMaskedBlocks.shape`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::KeyMaskedBlocks.shape; see module provenance
            (F059).
        """
        return self.layout.shape

    def __getitem__(self, slices):
        """Retain the source ``KeyMaskedBlocks.__getitem__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::KeyMaskedBlocks.__getitem__; see module provenance
            (F059).
        """
        return KeyMaskedBlocks(self.layout[slices], self.valid[:, slices[1]])


def _video_regions(start, video, observation, wrists=0, *, future_end=None):
    """Canonical [head-current, head-future, wrists-current] visibility.

    Provenance:
        Extracted from archived NOE source::_video_regions; see module provenance (F059).
    """
    head_current, head_end = observation - wrists, video - wrists
    if not 0 < head_current <= head_end <= video:
        raise ValueError("Invalid head/current-wrist token layout")
    current_keys = ((start, start + head_current),)
    if wrists:
        current_keys += ((start + head_end, start + video),)
    regions = ((start, start + head_current, current_keys),)
    if head_current < head_end:
        regions += (
            (
                start + head_current,
                start + head_end,
                ((start, start + video if future_end is None else future_end),),
            ),
        )
    if wrists:
        regions += ((start + head_end, start + video, current_keys),)
    return regions


def video_blocks(video, observation, *, wrists=0):
    """Retain the source ``video_blocks`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::video_blocks; see module provenance (F059).
    """
    if not 0 < observation <= video:
        raise ValueError("Observation tokens must be a nonempty video subset")
    return RowBlocks((video, video), _video_regions(0, video, observation, wrists))


def joint_blocks(mode, video, observation, actions, *, teacher_forcing, wrists=0):
    """Retain the source ``joint_blocks`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::joint_blocks; see module provenance (F059).
    """
    if not 0 < observation <= video or actions < 1:
        raise ValueError("Invalid joint token layout")
    if mode == "mutual" and not teacher_forcing:
        total = video + actions
        regions = _video_regions(0, video, observation, wrists, future_end=total)
        action_keys = ((0, total),)
        if regions[-1][2] == action_keys:
            regions = regions[:-1] + ((regions[-1][0], total, action_keys),)
        else:
            regions += ((video, total, action_keys),)
        return RowBlocks((total, total), regions)
    if mode != "idm":
        raise ValueError("Expected Mutual or IDM; teacher forcing belongs to IDM")
    end = video * (2 if teacher_forcing else 1)
    total = end + actions
    video_regions = _video_regions(0, video, observation, wrists)
    if teacher_forcing:
        video_regions += _video_regions(video, video, observation, wrists)
    return RowBlocks(
        (total, total), video_regions + ((end, total, ((end - video, total),)),)
    )


def _sdpa(q, k, v):
    """Retain the source ``_sdpa`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_sdpa; see module provenance (F059).
    """
    return scaled_dot_product_attention(
        *(x.transpose(1, 2) for x in (q, k, v))
    ).transpose(1, 2)


def sdpa_flash(q, k, v):
    # Forced fused backend: never claim a Flash run after silently using math.
    """Retain the source ``sdpa_flash`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::sdpa_flash; see module provenance (F059).
    """
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return _sdpa(q, k, v)


def validate_backend_device(backend, capability):
    """Retain the source ``validate_backend_device`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::validate_backend_device; see module provenance
        (F059).
    """
    if backend == "fa3" and capability != (9, 0):
        raise ValueError(
            "Official FA3 requires SM90; select sdpa_flash explicitly on supported Ada GPUs"
        )
    if backend in {"sdpa_flash", "sdpa_split"} and capability < (8, 0):
        raise ValueError("The fused CUDA SDPA path requires SM80 or later")


def load_fa3(root, interface_sha, extension_sha):
    """Bind the same official Python/native pair used by the VPP2 FA3 path.

    Provenance:
        Extracted from archived NOE source::load_fa3; see module provenance (F059).
    """
    interface = importlib.import_module("flash_attn_interface")
    extension = importlib.import_module("flash_attn_3._C")
    root = Path(root).resolve(strict=True)
    paths = tuple(Path(m.__file__).resolve(strict=True) for m in (interface, extension))
    if any(not p.is_relative_to(root) for p in paths) or tuple(
        map(sha256_file, paths)
    ) != (interface_sha, extension_sha):
        raise ValueError(
            "Loaded FA3 interface or extension does not match the pinned runtime"
        )

    def call(q, k, v):
        """Retain the source ``load_fa3.call`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::load_fa3.call; see module provenance (F059).
        """
        out = interface.flash_attn_func(q, k, v, causal=False, deterministic=False)
        return out[0] if isinstance(out, tuple) else out

    return call


def execute_blocks(q, k, v, heads, visibility: RowBlocks, kernel: Callable = _sdpa):
    """Retain the source ``execute_blocks`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::execute_blocks; see module provenance (F059).
    """
    if (
        q.ndim != 3
        or k.ndim != 3
        or k.shape != v.shape
        or q.shape[0] != k.shape[0]
        or q.shape[-1] != k.shape[-1]
        or (q.shape[1], k.shape[1]) != visibility.shape
        or q.shape[-1] % heads
    ):
        raise ValueError("Q/K/V shape does not match the row-block layout")
    q, k, v = (x.unflatten(-1, (heads, x.shape[-1] // heads)) for x in (q, k, v))
    layout = (
        visibility.layout if isinstance(visibility, KeyMaskedBlocks) else visibility
    )
    parts = []
    for q0, q1, spans in layout.regions:

        def select(tensor):
            """Retain the source ``execute_blocks.select`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::execute_blocks.select; see module provenance
                (F059).
            """
            parts = [tensor[:, k0:k1] for k0, k1 in spans]
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

        qs, ks, vs = q[:, q0:q1], select(k), select(v)
        if isinstance(visibility, KeyMaskedBlocks):
            valid = select(visibility.valid)
            if kernel is _sdpa:
                out = scaled_dot_product_attention(
                    qs.transpose(1, 2),
                    ks.transpose(1, 2),
                    vs.transpose(1, 2),
                    attn_mask=valid[:, None, None, :],
                ).transpose(1, 2)
            else:
                # Fused kernels take dense K/V: compact actual cameras per
                # sample instead of silently selecting another backend.
                out = torch.cat(
                    [
                        kernel(
                            qs[b : b + 1],
                            ks[b : b + 1, valid[b]],
                            vs[b : b + 1, valid[b]],
                        )
                        for b in range(q.shape[0])
                    ]
                )
        else:
            out = kernel(qs, ks, vs)
        parts.append(out.flatten(-2))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class OpenMoT(MoT):
    """Native expert projections/compile path with an optional block kernel.

    Provenance:
        Extracted from archived NOE source::OpenMoT; see module provenance (F059).
    """

    def __init__(self, mixtures, *, backend, fa3_kernel=None, single_expert=False):
        """Retain the source ``OpenMoT.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OpenMoT.__init__; see module provenance (F059).
        """
        super().__init__(mixtures, require_action_expert=not single_expert)
        if backend not in {"sdpa", "sdpa_blocks", "sdpa_flash", "sdpa_split", "fa3"}:
            raise ValueError("Unknown Open-WAM attention backend")
        if (backend == "fa3") != (fa3_kernel is not None):
            raise ValueError(
                "FA3 requires a verified kernel; other modes do not accept it"
            )
        self.backend = backend
        self.last_split_flash = False
        self._block_kernel = (
            fa3_kernel
            if backend == "fa3"
            else (sdpa_flash if backend in {"sdpa_flash", "sdpa_split"} else _sdpa)
        )

    def _resolve_visibility(self, visibility):
        """Retain the source ``OpenMoT._resolve_visibility`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OpenMoT._resolve_visibility; see module provenance
            (F059).
        """
        if self.backend == "sdpa_split":
            if isinstance(visibility, KeyMaskedBlocks) and bool(visibility.valid.all()):
                visibility = visibility.layout
            self.last_split_flash = isinstance(visibility, RowBlocks)
        return visibility

    def forward(self, embeds_all, attention_mask, freqs_all, context_all, t_mod_all):
        """Retain the source ``OpenMoT.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OpenMoT.forward; see module provenance (F059).
        """
        return super().forward(
            embeds_all,
            self._resolve_visibility(attention_mask),
            freqs_all,
            context_all,
            t_mod_all,
        )

    def _forward_layer(
        self,
        tokens_all: dict[str, torch.Tensor],
        freqs_all: dict[str, torch.Tensor],
        context_all: dict[str, dict | None],
        t_mod_all: dict[str, torch.Tensor],
        *,
        layer_idx: int,
        attention_mask: torch.Tensor | RowBlocks | KeyMaskedBlocks,
        checkpoint: bool | None,
    ) -> dict[str, torch.Tensor]:
        """Retain the source ``OpenMoT._forward_layer`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OpenMoT._forward_layer; see module provenance
            (F059).
        """
        layer = super()._forward_layer
        if not (checkpoint and self.training and torch.is_grad_enabled()):
            return layer(
                tokens_all,
                freqs_all,
                context_all,
                t_mod_all,
                layer_idx=layer_idx,
                attention_mask=attention_mask,
                checkpoint=checkpoint,
            )

        # Bind this layer's index and visibility before backward recomputation.
        # One boundary discards Q/K/V and per-token gates together; separate
        # pre/attention/post boundaries would keep those large tensors alive.
        names = tuple(tokens_all)

        def apply(*tokens):
            """Retain the source ``OpenMoT._forward_layer.apply`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::OpenMoT._forward_layer.apply; see module provenance
                (F059).
            """
            updated = layer(
                dict(zip(names, tokens, strict=True)),
                freqs_all,
                context_all,
                t_mod_all,
                layer_idx=layer_idx,
                attention_mask=attention_mask,
                checkpoint=False,
            )
            return tuple(updated[name] for name in names)

        # Tensor arguments also expose each retained layer input to PyTorch's
        # saved-tensor hooks/offloading; opaque dictionaries would hide them.
        values = _checkpoint(apply, *tokens_all.values(), use_reentrant=False)
        return dict(zip(names, values, strict=True))

    def _mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, checkpoint=None):
        """Retain the source ``OpenMoT._mixed_attention`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OpenMoT._mixed_attention; see module provenance
            (F059).
        """
        if self.backend == "sdpa" and not isinstance(attention_mask, KeyMaskedBlocks):
            return super()._mixed_attention(
                q_cat, k_cat, v_cat, attention_mask, checkpoint
            )
        if not isinstance(attention_mask, (RowBlocks, KeyMaskedBlocks)):
            raise TypeError(
                "The selected fused backend requires exact row-block visibility"
            )

        # Capture the immutable plan in this call, including during recompute.
        def apply(q, k, v):
            """Retain the source ``OpenMoT._mixed_attention.apply`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::OpenMoT._mixed_attention.apply; see module
                provenance (F059).
            """
            kernel = (
                _sdpa
                if self.backend == "sdpa_split"
                and isinstance(attention_mask, KeyMaskedBlocks)
                else self._block_kernel
            )
            return execute_blocks(q, k, v, self.num_heads, attention_mask, kernel)

        active = self.mot_checkpoint_mixed_attn if checkpoint is None else checkpoint
        if active and self.training:
            return _checkpoint(apply, q_cat, k_cat, v_cat, use_reentrant=False)
        return apply(q_cat, k_cat, v_cat)

    def video_only(self, state, visibility):
        """Use the same expert projections and backend for IDM video denoising.

        Provenance:
            Extracted from archived NOE source::OpenMoT.video_only; see module provenance (F059).
        """
        visibility = self._resolve_visibility(visibility)
        x = state["tokens"]
        expert = self.mixtures["video"]
        for block in expert.blocks:
            q, k, v, residual, gate, shift, scale, mlp_gate, _ = (
                self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=state["freqs"],
                    t_mod=state["t_mod"],
                )
            )
            mixed = self._mixed_attention(q, k, v, visibility, checkpoint=False)
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual,
                gate_msa=gate,
                shift_mlp=shift,
                scale_mlp=scale,
                gate_mlp=mlp_gate,
                use_gradient_checkpointing=False,
                mixed_slice=mixed,
                context_payload={
                    "context": state["context"],
                    "mask": state["context_mask"],
                },
            )
        return x
