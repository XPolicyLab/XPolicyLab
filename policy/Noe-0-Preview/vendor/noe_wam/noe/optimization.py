"""HumanWAM-style equal-LR AdamW and one schedule tick per optimizer update.

Provenance:
    Internal source: archived NOE extraction (F075).
    Source SHA256: f799722d69f53a56f61720b8ec79b0fee216ef3ee56ca25ead790c967a1a6e6b.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F075 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class OptimizerRecipe:
    """Retain the source ``OptimizerRecipe`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::OptimizerRecipe; see module provenance (F075).
    """

    total_updates: int
    lr: float = 1e-4
    min_lr: float = 1e-6
    warmup_fraction: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.01
    clip_grad: float = 1.0
    schedule: str = "cosine"
    convention: str = "native"

    def __post_init__(self):
        """Retain the source ``OptimizerRecipe.__post_init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OptimizerRecipe.__post_init__; see module
            provenance (F075).
        """
        if (
            type(self.total_updates) is not int
            or self.schedule not in ("constant", "cosine")
            or self.convention not in ("native", "preupdate")
            or self.total_updates < 1
            or not all(
                math.isfinite(v)
                for v in (
                    self.lr,
                    self.min_lr,
                    self.warmup_fraction,
                    self.weight_decay,
                    self.clip_grad,
                    *self.betas,
                )
            )
            or not 0 < self.min_lr <= self.lr
            or not 0 < self.warmup_fraction < 1
            or len(self.betas) != 2
            or not all(0 <= x < 1 for x in self.betas)
            or self.weight_decay < 0
            or self.clip_grad <= 0
        ):
            raise ValueError("Invalid optimizer recipe")

    @property
    def warmup_updates(self):
        """Retain the source ``OptimizerRecipe.warmup_updates`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OptimizerRecipe.warmup_updates; see module
            provenance (F075).
        """
        return min(
            max(1, self.total_updates - 1),
            max(1, math.ceil(self.total_updates * self.warmup_fraction)),
        )

    def lr_for_update(self, update: int) -> float:
        """Retain the source ``OptimizerRecipe.lr_for_update`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OptimizerRecipe.lr_for_update; see module
            provenance (F075).
        """
        if not 1 <= update <= self.total_updates:
            raise ValueError("Optimizer update is outside the schedule")
        if self.convention == "preupdate":
            tick, warm = update - 1, self.warmup_updates
            if tick < warm:
                return self.lr * (1 / warm + (1 - 1 / warm) * tick / warm)
            if self.schedule == "constant":
                return self.lr
            progress = (tick - warm) / (self.total_updates - warm)
            return (
                self.min_lr
                + (self.lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
            )
        if update <= self.warmup_updates:
            return self.lr * update / self.warmup_updates
        if self.schedule == "constant":
            return self.lr
        progress = (update - self.warmup_updates) / (
            self.total_updates - self.warmup_updates
        )
        return (
            self.min_lr
            + (self.lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
        )

    def make_adamw(self, module, *, fused: bool = False):
        """Retain the source ``OptimizerRecipe.make_adamw`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::OptimizerRecipe.make_adamw; see module provenance
            (F075).
        """
        return torch.optim.AdamW(
            module.parameters(),
            lr=self.lr_for_update(1),
            betas=self.betas,
            weight_decay=self.weight_decay,
            fused=fused,
        )
