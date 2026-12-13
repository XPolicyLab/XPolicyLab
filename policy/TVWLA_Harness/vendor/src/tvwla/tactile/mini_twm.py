"""Mini-TWM: lightweight (~0.24M params) causal temporal tactile world model @ 50 Hz."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tvwla.config import TactileWorldModelConfig


@dataclass
class TWMOutput:
    c_mean: torch.Tensor  # (B, H, 16)
    c_log_var: torch.Tensor  # (B, H, 16)
    slip_logit: torch.Tensor  # (B, 1)
    hidden_last: torch.Tensor  # (B, 128)
    gru_state: torch.Tensor  # (2, B, 128)

    @property
    def slip_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.slip_logit)


class MiniTWM(nn.Module):
    """2-layer Causal GRU predicting future H=4 tactile descriptors (mean + logvar) & slip risk.

    Input x_t (34D):
        [rel_tcp_pose(6), grip_state(2), c_t(16), obj_compact(4), nom_action_delta(6)]
    """

    INPUT_DIM = 34
    TACTILE_DIM = 16

    def __init__(self, cfg: Optional[TactileWorldModelConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or TactileWorldModelConfig()
        h_dim = self.cfg.gru_hidden_dim
        horizon = self.cfg.predict_horizon

        self.in_proj = nn.Sequential(
            nn.Linear(self.INPUT_DIM, h_dim),
            nn.LayerNorm(h_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=h_dim,
            hidden_size=h_dim,
            num_layers=2,
            batch_first=True,
        )
        # Fixed spec dimensional bug: predicts BOTH mean and log_var -> 2 * H * 16
        self.tactile_head = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, 2 * horizon * self.TACTILE_DIM),
        )
        self.slip_head = nn.Sequential(
            nn.Linear(h_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self, x_seq: torch.Tensor, gru_state: Optional[torch.Tensor] = None
    ) -> TWMOutput:
        """Causal forward pass over (B, T, 34) sequence."""
        emb = self.in_proj(x_seq)
        out_seq, next_state = self.gru(emb, gru_state)
        h_last = out_seq[:, -1, :]

        raw_tac = self.tactile_head(h_last)
        bsz = x_seq.shape[0]
        horizon = self.cfg.predict_horizon
        raw_tac = raw_tac.view(bsz, horizon, 2, self.TACTILE_DIM)
        c_mean = raw_tac[:, :, 0, :]
        c_log_var = torch.clamp(raw_tac[:, :, 1, :], min=-5.0, max=3.0)
        slip_logit = self.slip_head(h_last)

        return TWMOutput(
            c_mean=c_mean,
            c_log_var=c_log_var,
            slip_logit=slip_logit,
            hidden_last=h_last,
            gru_state=next_state,
        )

    def compute_loss(
        self,
        x_seq: torch.Tensor,
        c_future_gt: torch.Tensor,
        slip_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Self-supervised GaussianNLL + 0.5 * BCE loss."""
        out = self.forward(x_seq)
        var = torch.exp(out.c_log_var) + 1e-4
        nll = 0.5 * (out.c_log_var + ((c_future_gt - out.c_mean) ** 2) / var).mean()
        bce = F.binary_cross_entropy_with_logits(out.slip_logit.squeeze(-1), slip_gt)
        loss = nll + 0.5 * bce
        with torch.no_grad():
            mse = F.mse_loss(out.c_mean, c_future_gt).item()
        return loss, {
            "twm_loss": float(loss.item()),
            "twm_nll": float(nll.item()),
            "twm_bce": float(bce.item()),
            "twm_mse": float(mse),
        }

    @staticmethod
    def compute_surprise(
        c_obs: np.ndarray,
        c_hat_prev: Optional[np.ndarray],
        log_var_prev: Optional[np.ndarray],
        eps: float = 1e-3,
    ) -> float:
        """Causal tactile surprise s_t comparing c_t against 1-step-ahead prediction from t-1."""
        if c_hat_prev is None or log_var_prev is None:
            return 0.0
        var = np.exp(np.clip(log_var_prev, -5.0, 3.0)) + eps
        diff_sq = (c_obs - c_hat_prev) ** 2
        return float(np.mean(diff_sq / var))

    def surprise_envelope(self, surprise: float) -> float:
        """Authorization envelope g(s_t) in [g_min, 1.0]."""
        env = self.cfg.surprise_envelope
        denom = max(env.s1 - env.s0, 1e-4)
        raw = (surprise - env.s0) / denom
        return float(np.clip(raw, env.g_min, 1.0))
