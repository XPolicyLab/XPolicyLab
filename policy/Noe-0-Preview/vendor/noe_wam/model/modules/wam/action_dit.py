"""Encode and denoise actions with the domain-aware action expert.

Provenance:
    Internal source: archived NOE extraction (F042).
    Source SHA256: 9ca9d1044962c6eac8bbcea1bc9ecb5ddbff631481097da23efeda0580371cdb.
    Upstream: FastWAM: src/fastwam/models/wan22/action_dit.py
    Local changes: The internal integration adaptation adds ordered domain projections and RoPE optimization; NOE retains the audited implementation.
    Audit record: F042 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
    Public comparison revision: FastWAM 7faa71108368fbb3b6885649f112af607427a2d4.
"""

import logging
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .domain_projection import DomainAwareLinear
from .helpers.gradient import gradient_checkpoint_forward
from .wan_video_dit import (
    DiTBlock,
    precompute_freqs_cis,
    sinusoidal_embedding_1d,
)

logger = logging.getLogger(__name__)


class ActionHead(nn.Module):
    """Retain the source ``ActionHead`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::ActionHead; see module provenance (F042). FastWAM
        lineage via internal integration; see the pinned comparison in the module record.
    """

    def __init__(self, hidden_dim: int, out_dim: int, eps: float):
        """Retain the source ``ActionHead.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionHead.__init__; see module provenance (F042).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.proj = nn.Linear(hidden_dim, out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, hidden_dim) / hidden_dim**0.5)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Retain the source ``ActionHead.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionHead.forward; see module provenance (F042).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        shift, scale = (
            self.modulation.to(dtype=t.dtype, device=t.device) + t.unsqueeze(1)
        ).chunk(2, dim=1)
        shift = shift.squeeze(1)
        scale = scale.squeeze(1)
        return self.proj(self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))


class ActionDiT(nn.Module):
    """Retain the source ``ActionDiT`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::ActionDiT; see module provenance (F042). FastWAM
        lineage via internal integration; see the pinned comparison in the module record.
    """

    ACTION_BACKBONE_SKIP_PREFIXES = ("action_encoder.", "head.")
    ACTION_BACKBONE_META_KEYS = (
        "hidden_dim",
        "ffn_dim",
        "num_layers",
        "num_heads",
        "attn_head_dim",
        "text_dim",
        "freq_dim",
        "eps",
    )

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        use_gradient_checkpointing: bool = False,
        projection_profiles: Optional[list[str]] = None,
    ):
        """Retain the source ``ActionDiT.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionDiT.__init__; see module provenance (F042).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim

        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(
                f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}"
            )

        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6)
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, action_dim)
        if projection_profiles is not None and not isinstance(
            projection_profiles, (list, tuple)
        ):
            raise ValueError("projection_profiles must be an ordered list")
        self.projection_profiles = tuple(projection_profiles or ())
        if any(
            not isinstance(x, str) or not x.strip() for x in self.projection_profiles
        ):
            raise ValueError("projection_profiles must contain nonempty strings")
        if len(set(self.projection_profiles)) != len(self.projection_profiles):
            raise ValueError("projection_profiles must be unique")
        if self.projection_profiles:
            # Modules initialize on CPU before from_pretrained moves them.
            # Keep initialization isolated from the shared backbone RNG.
            with torch.random.fork_rng(devices=[]):
                self.action_encoder = DomainAwareLinear(
                    action_dim, hidden_dim, len(self.projection_profiles)
                )
                self.head = DomainAwareLinear(
                    hidden_dim, action_dim, len(self.projection_profiles)
                )
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1024)

        self.use_gradient_checkpointing = use_gradient_checkpointing

    def resolve_projection_ids(self, profiles, batch_size, device):
        """Retain the source ``ActionDiT.resolve_projection_ids`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionDiT.resolve_projection_ids; see module
            provenance (F042).
        """
        if not self.projection_profiles:
            return None
        if isinstance(profiles, str):
            profiles = [profiles]
        if not isinstance(profiles, (list, tuple)) or len(profiles) != batch_size:
            raise ValueError("Action projection requires one profile per batch item")
        unknown = [p for p in profiles if p not in self.projection_profiles]
        if unknown:
            raise ValueError(f"Unknown action projection profiles: {unknown}")
        return torch.tensor(
            [self.projection_profiles.index(p) for p in profiles],
            dtype=torch.long,
            device=device,
        )

    def enable_optimized_rope(self) -> bool:
        """Move the RoPE cache to a GPU buffer and select real arithmetic.

        Provenance:
            Extracted from archived NOE source::ActionDiT.enable_optimized_rope; see module
            provenance (F042).
        """
        if not torch.is_complex(self.freqs):
            return False

        real_frequencies = torch.view_as_real(self.freqs).flatten(start_dim=-2).float()
        device = self.action_encoder.weight.device
        del self.freqs
        self.register_buffer(
            "freqs",
            real_frequencies.to(device=device),
            persistent=False,
        )
        return True

    @classmethod
    def backbone_key_set(cls, keys) -> set[str]:
        """Retain the source ``ActionDiT.backbone_key_set`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionDiT.backbone_key_set; see module provenance
            (F042). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        return {
            key
            for key in keys
            if not any(
                key.startswith(prefix) for prefix in cls.ACTION_BACKBONE_SKIP_PREFIXES
            )
        }

    @classmethod
    def from_pretrained(
        cls,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "ActionDiT":
        """Retain the source ``ActionDiT.from_pretrained`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionDiT.from_pretrained; see module provenance
            (F042). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        if action_dit_config is None:
            raise ValueError(
                "`action_dit_config` is required for ActionDiT.from_pretrained()."
            )
        if skip_dit_load_from_pretrain:
            logger.info(
                "Skipping ActionDiT pretrained load (`skip_dit_load_from_pretrain=True`); "
                "initializing action expert randomly and expecting checkpoint override."
            )
            return cls(**action_dit_config).to(device=device, dtype=torch_dtype)
        if not action_dit_pretrained_path:
            logger.info(
                "No `action_dit_pretrained_path` provided, initializing ActionDiT with random weights."
            )
            return cls(**action_dit_config).to(device=device, dtype=torch_dtype)
        from pathlib import Path

        p = Path(action_dit_pretrained_path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[4] / p
        action_dit_pretrained_path = str(p)
        if not os.path.isfile(action_dit_pretrained_path):
            raise FileNotFoundError(
                f"`action_dit_pretrained_path` does not exist: {action_dit_pretrained_path}"
            )

        action_cfg = dict(action_dit_config)
        action_expert = cls(**action_cfg).to(device=device, dtype=torch_dtype)
        action_state = action_expert.state_dict()
        expected_backbone_keys = cls.backbone_key_set(action_state.keys())

        # TODO(NB-12761): add weights_only=True for safety; requires verifying
        # all checkpoint payloads contain only tensors and safe primitives.
        payload = torch.load(action_dit_pretrained_path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError(
                f"Invalid action backbone payload type from {action_dit_pretrained_path}: {type(payload)}"
            )

        policy = payload.get("policy", {})
        if policy:
            logger.info(f"ActionDiT backbone payload policy: {policy}")

        meta = payload.get("meta")
        expected_meta = {
            "hidden_dim": int(action_cfg["hidden_dim"]),
            "ffn_dim": int(action_cfg["ffn_dim"]),
            "num_layers": int(action_cfg["num_layers"]),
            "num_heads": int(action_cfg["num_heads"]),
            "attn_head_dim": int(action_cfg["attn_head_dim"]),
            "text_dim": int(action_cfg["text_dim"]),
            "freq_dim": int(action_cfg["freq_dim"]),
            "eps": float(action_cfg["eps"]),
        }
        for key in cls.ACTION_BACKBONE_META_KEYS:
            if key not in meta:
                raise ValueError(
                    f"`meta.{key}` missing in {action_dit_pretrained_path}"
                )
            expected_value = expected_meta[key]
            got_value = meta[key]
            if key == "eps":
                if abs(float(got_value) - float(expected_value)) > 1e-12:
                    raise ValueError(
                        f"`meta.{key}` mismatch in {action_dit_pretrained_path}: "
                        f"expected {expected_value}, got {got_value}"
                    )
            elif int(got_value) != int(expected_value):
                raise ValueError(
                    f"`meta.{key}` mismatch in {action_dit_pretrained_path}: "
                    f"expected {expected_value}, got {got_value}"
                )

        backbone_state_dict = payload.get("backbone_state_dict")
        if not isinstance(backbone_state_dict, dict):
            raise ValueError(
                f"`backbone_state_dict` must be a dict in {action_dit_pretrained_path}, "
                f"got {type(backbone_state_dict)}"
            )

        provided_keys = set(backbone_state_dict.keys())
        missing_keys = sorted(expected_backbone_keys - provided_keys)
        unexpected_keys = sorted(provided_keys - expected_backbone_keys)
        if missing_keys or unexpected_keys:
            raise ValueError(
                "Action backbone key mismatch in preprocessed payload. "
                f"missing={missing_keys[:10]}{'...' if len(missing_keys) > 10 else ''}, "
                f"unexpected={unexpected_keys[:10]}{'...' if len(unexpected_keys) > 10 else ''}"
            )

        merged_state = dict(action_state)
        for key in expected_backbone_keys:
            value = backbone_state_dict[key]
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"`backbone_state_dict[{key}]` must be torch.Tensor in {action_dit_pretrained_path}, "
                    f"got {type(value)}"
                )
            target = merged_state[key]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"Shape mismatch for `{key}` in {action_dit_pretrained_path}: "
                    f"expected {tuple(target.shape)}, got {tuple(value.shape)}"
                )
            merged_state[key] = value.to(device=target.device, dtype=target.dtype)

        action_expert.load_state_dict(merged_state, strict=True)
        logger.info(
            "Loaded ActionDiT backbone from %s (keys=%d; random_kept_prefixes=%s).",
            action_dit_pretrained_path,
            len(expected_backbone_keys),
            list(cls.ACTION_BACKBONE_SKIP_PREFIXES),
        )
        return action_expert.to(device=device, dtype=torch_dtype)

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        projection_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Retain the source ``ActionDiT.pre_dit`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionDiT.pre_dit; see module provenance (F042).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        if action_tokens.ndim != 3:
            raise ValueError(
                f"`action_tokens` must be 3D [B, T, action_dim], got shape {tuple(action_tokens.shape)}"
            )
        if action_tokens.shape[2] != self.action_dim:
            raise ValueError(
                f"`action_tokens` last dim must be {self.action_dim}, got {action_tokens.shape[2]}"
            )
        if timestep.ndim != 1:
            raise ValueError(
                f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}"
            )
        if context.ndim != 3:
            raise ValueError(
                f"`context` must be 3D [B, L, D], got shape {tuple(context.shape)}"
            )

        batch_size = action_tokens.shape[0]
        if context.shape[0] != batch_size:
            raise ValueError(
                f"Batch mismatch between action tokens and text context: {batch_size} vs {context.shape[0]}"
            )
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError(
                    "During training, action timestep length must match batch_size."
                )
            timestep = timestep.expand(batch_size)

        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), dtype=torch.bool, device=context.device
            )
        else:
            if context_mask.ndim != 2:
                raise ValueError(
                    f"`context_mask` must be 2D [B, L], got shape {tuple(context_mask.shape)}"
                )
            if (
                context_mask.shape[0] != batch_size
                or context_mask.shape[1] != context.shape[1]
            ):
                raise ValueError(
                    f"`context_mask` shape must match `context` shape [B, L], got {tuple(context_mask.shape)} vs {tuple(context.shape)}"
                )

        seq_len = action_tokens.shape[1]
        if seq_len > self.freqs.shape[0]:
            raise ValueError(
                f"Action token length {seq_len} exceeds RoPE cache {self.freqs.shape[0]}."
            )

        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))

        if self.projection_profiles:
            if projection_ids is None:
                raise ValueError("Embodiment action projection requires profile ids")
            tokens = self.action_encoder(action_tokens, projection_ids)
        else:
            tokens = self.action_encoder(action_tokens)
        context_emb = self.text_embedding(context)
        context_attn_mask = context_mask.unsqueeze(1).expand(-1, seq_len, -1)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)

        return {
            "projection_ids": projection_ids,
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "meta": {
                "batch_size": batch_size,
                "seq_len": seq_len,
            },
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        """Retain the source ``ActionDiT.post_dit`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionDiT.post_dit; see module provenance (F042).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        if self.projection_profiles:
            return self.head(tokens, pre_state["projection_ids"])
        return self.head(tokens)

    def forward(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        projection_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Retain the source ``ActionDiT.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionDiT.forward; see module provenance (F042).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        pre_state = self.pre_dit(
            action_tokens=action_tokens,
            projection_ids=projection_ids,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        x = pre_state["tokens"]
        context = pre_state["context"]
        t_mod = pre_state["t_mod"]
        freqs = pre_state["freqs"]
        context_mask = pre_state["context_mask"]

        for block in self.blocks:
            if self.use_gradient_checkpointing:
                x = gradient_checkpoint_forward(
                    block,
                    self.use_gradient_checkpointing,
                    x,
                    context,
                    t_mod,
                    freqs,
                    context_mask=context_mask,
                )
            else:
                x = block(x, context, t_mod, freqs, context_mask=context_mask)

        return self.post_dit(x, pre_state)
