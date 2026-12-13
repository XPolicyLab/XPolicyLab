"""ORL / PPO tactile residual policy (~0.22M params) outputting 8D/hand SE(3) tangent residual."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from tvwla.config import ResidualPPOConfig, RewardWeightsConfig
from tvwla.schemas.robot import ContactMode, TactileDescriptor


def build_ppo_observation(
    h_twm: np.ndarray,
    c_obs: np.ndarray,
    c_hat_prev: Optional[np.ndarray],
    surprise: float,
    slip_prob: float,
    phase_encoding: np.ndarray,
) -> np.ndarray:
    """Assemble exact 164D PPO input: h_t(128) + c_t(16) + (c_t - c_hat)(16) + s_t(1) + p_slip(1) + phase(2)."""
    c_err = c_obs - c_hat_prev if c_hat_prev is not None else np.zeros_like(c_obs)
    return np.concatenate(
        [
            h_twm.astype(np.float32),
            c_obs.astype(np.float32),
            c_err.astype(np.float32),
            np.array([np.clip(surprise, 0.0, 20.0), np.clip(slip_prob, 0.0, 1.0)], dtype=np.float32),
            phase_encoding.astype(np.float32),
        ]
    )


def compute_tactile_reward(
    desc: TactileDescriptor,
    action: np.ndarray,
    lifted: bool,
    weights: RewardWeightsConfig,
    safe_force_n: float = 12.0,
) -> float:
    """Automatic self-supervised per-step tactile reward (normalized for 50 Hz horizon)."""
    stable_ind = 1.0 if desc.mode == ContactMode.STABLE_CONTACT else 0.0
    overforce = max(0.0, desc.normal_force_total - safe_force_n)
    action_l2 = float(np.sum(action * action))
    lift_ind = 1.0 if lifted else 0.0
    # Scaled by 0.05 (1/20s horizon normalization) so 80-step episode returns stay well-conditioned
    return float(
        0.05
        * (
            weights.stable_contact * stable_ind
            - weights.slip_penalty * desc.hf_energy_total
            - weights.overforce_penalty * overforce
            - weights.action_l2 * action_l2
            + 0.4 * weights.lift_success * lift_ind
        )
    )


class ResidualPPOPolicy(nn.Module):
    """Stochastic Gaussian Actor-Critic producing 8D SE(3) tangent residual delta_a in [-1, 1]^8.

    delta_a = [dp_x, dp_y, dp_z, domega_x, domega_y, domega_z, dgrip, dforce]
    """

    OBS_DIM = 164

    def __init__(self, cfg: Optional[ResidualPPOConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ResidualPPOConfig()
        h = self.cfg.hidden_dim
        a_dim = self.cfg.action_dim_per_hand

        self.actor_body = nn.Sequential(
            nn.Linear(self.OBS_DIM, h),
            nn.LayerNorm(h),
            nn.Tanh(),
            nn.Linear(h, h),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(h, a_dim)
        # Near-zero cold-start init (+/- 1e-3) preserves zero-training atomic skills
        nn.init.uniform_(self.actor_head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.actor_head.bias)

        # Learnable log_std enabling genuine PPO-Clip exploration & policy gradients
        self.log_std = nn.Parameter(torch.full((a_dim,), -1.6, dtype=torch.float32))

        self.critic = nn.Sequential(
            nn.Linear(self.OBS_DIM, h),
            nn.LayerNorm(h),
            nn.Tanh(),
            nn.Linear(h, h),
            nn.Tanh(),
            nn.Linear(h, 1),
        )

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor_head(self.actor_body(obs)))
        std = torch.exp(torch.clamp(self.log_std, min=-3.0, max=-0.2)).expand_as(mean)
        value = self.critic(obs).squeeze(-1)
        return mean, std, value

    @torch.no_grad()
    def act(
        self, obs_np: np.ndarray, deterministic: bool = False, mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, float, float]:
        """Sample a residual; the log-prob only covers the dims the embodiment actually executes (v6.5 mask)."""
        obs_t = torch.from_numpy(obs_np).float().unsqueeze(0)
        mean, std, value = self.forward(obs_t)
        dist = Normal(mean, std)
        raw_action = mean if deterministic else dist.sample()
        action = torch.clamp(raw_action, -1.0, 1.0)
        lp_dims = dist.log_prob(action)
        if mask is not None:
            lp_dims = lp_dims * torch.as_tensor(mask, dtype=lp_dims.dtype).unsqueeze(0)
        log_prob = lp_dims.sum(dim=-1)
        return (
            action.squeeze(0).cpu().numpy().astype(np.float32),
            float(log_prob.item()),
            float(value.item()),
        )

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor, masks: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, values = self.forward(obs)
        dist = Normal(mean, std)
        lp_dims = dist.log_prob(actions)
        ent_dims = dist.entropy()
        if masks is not None:
            lp_dims = lp_dims * masks
            ent_dims = ent_dims * masks
        log_probs = lp_dims.sum(dim=-1)
        entropy = ent_dims.sum(dim=-1)
        return log_probs, entropy, values
