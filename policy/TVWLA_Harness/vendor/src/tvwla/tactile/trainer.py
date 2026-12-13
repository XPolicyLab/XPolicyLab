"""OnlineORLTrainer: real gradient descent for Mini-TWM + PPO-Clip with atomic hot-reload."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from tvwla.config import ResidualPPOConfig, TactileWorldModelConfig
from tvwla.tactile.episode_buffer import EpisodeTrace
from tvwla.tactile.mini_twm import MiniTWM
from tvwla.tactile.residual_ppo import ResidualPPOPolicy


@dataclass
class ORLUpdateMetrics:
    update_step: int
    episodes_used: int
    twm_loss: float
    twm_nll: float
    twm_mse: float
    twm_bce: float
    policy_loss: float
    value_loss: float
    entropy: float
    mean_episode_reward: float
    checkpoint_path: str

    def to_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d.pop("checkpoint_path", None)
        return {k: float(v) for k, v in d.items()}


class OnlineORLTrainer:
    """Executes genuine PyTorch backpropagation for both Mini-TWM and ORL/PPO residual policy."""

    def __init__(
        self,
        twm: MiniTWM,
        ppo: ResidualPPOPolicy,
        twm_cfg: TactileWorldModelConfig,
        ppo_cfg: ResidualPPOConfig,
        checkpoint_dir: str | Path = "checkpoints",
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        self.twm = twm
        self.ppo = ppo
        self.twm_cfg = twm_cfg
        self.ppo_cfg = ppo_cfg
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.twm_opt = torch.optim.Adam(self.twm.parameters(), lr=1.5e-3)
        # P1-11: Separate Actor and Critic optimizers so Adam momentum NEVER updates Actor weights
        # when a minibatch has zero executed residual actions!
        self._actor_params = list(self.ppo.actor_body.parameters()) + list(self.ppo.actor_head.parameters()) + [self.ppo.log_std]
        self._critic_params = list(self.ppo.critic.parameters())
        self.actor_opt = torch.optim.Adam(self._actor_params, lr=ppo_cfg.lr)
        self.critic_opt = torch.optim.Adam(self._critic_params, lr=max(ppo_cfg.lr * 3.0, 1e-3))
        self.ppo_opt = self.actor_opt  # alias for callers adjusting LR
        self.update_step = 0
        self.history: List[ORLUpdateMetrics] = []
        self.last_policy_steps_used = 0

    def update(
        self, traces: List[EpisodeTrace], twm_traces: Optional[List[EpisodeTrace]] = None
    ) -> ORLUpdateMetrics:
        if not traces:
            raise ValueError("Cannot run ORL update with empty trajectory list.")

        twm_stats = self._train_twm(twm_traces if twm_traces else traces)
        ppo_stats = self._train_ppo(traces)

        self.update_step += 1
        ckpt_path = self.save_checkpoint_atomic(self.checkpoint_dir / "tvwla_fast_kernel.pt")
        metrics = ORLUpdateMetrics(
            update_step=self.update_step,
            episodes_used=len(traces),
            twm_loss=twm_stats["twm_loss"],
            twm_nll=twm_stats["twm_nll"],
            twm_mse=twm_stats["twm_mse"],
            twm_bce=twm_stats["twm_bce"],
            policy_loss=ppo_stats["policy_loss"],
            value_loss=ppo_stats["value_loss"],
            entropy=ppo_stats["entropy"],
            mean_episode_reward=float(np.mean([tr.total_reward for tr in traces])),
            checkpoint_path=str(ckpt_path),
        )
        self.history.append(metrics)
        return metrics

    def _build_twm_dataset(
        self, traces: List[EpisodeTrace]
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        K = self.twm_cfg.history_steps
        H = self.twm_cfg.predict_horizon
        xs, cs, slips = [], [], []
        for tr in traces:
            if tr.length < K + H:
                continue
            for t in range(K, tr.length - H + 1):
                xs.append(tr.x_twm[t - K : t])
                cs.append(tr.c_obs[t : t + H])
                slips.append(float(np.max(tr.slip_labels[t : t + H])))
        if not xs:
            return None
        return (
            torch.from_numpy(np.asarray(xs, dtype=np.float32)),
            torch.from_numpy(np.asarray(cs, dtype=np.float32)),
            torch.from_numpy(np.asarray(slips, dtype=np.float32)),
        )

    def _train_twm(self, traces: List[EpisodeTrace]) -> Dict[str, float]:
        dataset = self._build_twm_dataset(traces)
        if dataset is None:
            return {"twm_loss": 0.0, "twm_nll": 0.0, "twm_bce": 0.0, "twm_mse": 0.0}

        x_all, c_all, s_all = dataset
        n_samples = x_all.shape[0]
        batch_size = min(64, n_samples)
        last_stats = {"twm_loss": 0.0, "twm_nll": 0.0, "twm_bce": 0.0, "twm_mse": 0.0}

        self.twm.train()
        epoch_stats: Dict[str, List[float]] = {"twm_loss": [], "twm_nll": [], "twm_bce": [], "twm_mse": []}
        for _ in range(self.ppo_cfg.update_epochs * 2):
            perm = torch.randperm(n_samples)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                self.twm_opt.zero_grad()
                loss, stats = self.twm.compute_loss(x_all[idx], c_all[idx], s_all[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.twm.parameters(), 1.0)
                self.twm_opt.step()
                for k in epoch_stats:
                    epoch_stats[k].append(float(stats[k]))
        self.twm.eval()
        return {k: float(np.mean(v)) if v else 0.0 for k, v in epoch_stats.items()}

    def _compute_gae(
        self, rewards: np.ndarray, values: np.ndarray, dones: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_val = 0.0 if t == T - 1 else float(values[t + 1])
            non_term = 1.0 - float(dones[t])
            delta = float(rewards[t]) + self.gamma * next_val * non_term - float(values[t])
            last_gae = delta + self.gamma * self.gae_lambda * non_term * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        return advantages, returns

    def _train_ppo(self, traces: List[EpisodeTrace]) -> Dict[str, float]:
        obs_list, act_list, lp_list, val_list, adv_list, ret_list = [], [], [], [], [], []
        mask_list, step_list = [], []
        for tr in traces:
            if tr.length == 0:
                continue
            adv, ret = self._compute_gae(tr.rewards, tr.values, tr.dones)
            obs_list.append(tr.obs_ppo)
            act_list.append(tr.actions)
            lp_list.append(tr.log_probs)
            val_list.append(tr.values)
            adv_list.append(adv)
            ret_list.append(ret)
            mask_list.append(tr.action_masks)
            step_list.append(tr.policy_step_mask)

        if not obs_list:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        obs_t = torch.from_numpy(np.concatenate(obs_list, axis=0))
        act_t = torch.from_numpy(np.concatenate(act_list, axis=0))
        old_lp_t = torch.from_numpy(np.concatenate(lp_list, axis=0))
        old_val_t = torch.from_numpy(np.concatenate(val_list, axis=0))
        adv_np = np.concatenate(adv_list, axis=0)
        mask_t = torch.from_numpy(np.concatenate(mask_list, axis=0).astype(np.float32))
        step_np = np.concatenate(step_list, axis=0).astype(np.float32)
        # Normalise advantages over executed steps only (non-executed steps carry no policy credit)
        sel = step_np > 0.5
        ref = adv_np[sel] if sel.any() else adv_np
        adv_np = (adv_np - ref.mean()) / (ref.std() + 1e-6)
        adv_t = torch.from_numpy(adv_np.astype(np.float32))
        step_t = torch.from_numpy(step_np)
        ret_t = torch.from_numpy(np.concatenate(ret_list, axis=0))
        self.last_policy_steps_used = int(sel.sum())

        n = obs_t.shape[0]
        batch_size = min(64, n)
        clip_eps = self.ppo_cfg.clip_eps

        p_losses, v_losses, entropies = [], [], []
        self.ppo.train()
        for _ in range(self.ppo_cfg.update_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                new_lp, ent, vals = self.ppo.evaluate_actions(obs_t[idx], act_t[idx], mask_t[idx])
                w = step_t[idx]
                active_steps = float(w.sum().item())
                active_mask_dims = (mask_t[idx] * w.unsqueeze(-1)).sum(dim=0)
                has_actor_signal = active_steps > 0.0 and float(active_mask_dims.sum().item()) > 0.0

                # 1. Critic update (every step teaches value function)
                v_pred_clipped = old_val_t[idx] + torch.clamp(vals - old_val_t[idx], -clip_eps, clip_eps)
                v_loss_unclipped = (vals - ret_t[idx]) ** 2
                v_loss_clipped = (v_pred_clipped - ret_t[idx]) ** 2
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                self.critic_opt.zero_grad()
                value_loss.backward(retain_graph=has_actor_signal)
                nn.utils.clip_grad_norm_(self._critic_params, 0.5)
                self.critic_opt.step()

                # 2. Actor update ONLY when executed steps & active dims exist (prevents Adam momentum drift!)
                if has_actor_signal:
                    ratio = torch.exp(torch.clamp(new_lp - old_lp_t[idx], -10.0, 10.0))
                    surr1 = ratio * adv_t[idx]
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
                    denom = torch.clamp(w.sum(), min=1.0)
                    policy_loss = -(torch.min(surr1, surr2) * w).sum() / denom
                    entropy_mean = (ent * w).sum() / denom
                    actor_loss = policy_loss - 0.01 * entropy_mean

                    # Snapshot unexecuted action dims so warm Adam momentum from earlier batches cannot drift them
                    inactive_dims = (active_mask_dims <= 0.0)
                    if inactive_dims.any():
                        w_snap = self.ppo.actor_head.weight.detach().clone()
                        b_snap = self.ppo.actor_head.bias.detach().clone()
                        ls_snap = self.ppo.log_std.detach().clone()

                    self.actor_opt.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(self._actor_params, 0.5)
                    self.actor_opt.step()

                    if inactive_dims.any():
                        with torch.no_grad():
                            self.ppo.actor_head.weight[inactive_dims] = w_snap[inactive_dims]
                            self.ppo.actor_head.bias[inactive_dims] = b_snap[inactive_dims]
                            self.ppo.log_std[inactive_dims] = ls_snap[inactive_dims]

                    p_losses.append(float(policy_loss.item()))
                    entropies.append(float(entropy_mean.item()))
                else:
                    p_losses.append(0.0)
                    entropies.append(0.0)
                v_losses.append(float(value_loss.item()))
        self.ppo.eval()
        return {
            "policy_loss": float(np.mean(p_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
        }

    def save_checkpoint_atomic(self, target_path: Path) -> Path:
        """Atomically persist weights so the fast loop never reads half-written files."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "update_step": self.update_step,
                "twm_state_dict": self.twm.state_dict(),
                "ppo_state_dict": self.ppo.state_dict(),
            },
            tmp_path,
        )
        os.replace(tmp_path, target_path)
        return target_path

    @staticmethod
    def load_checkpoint(path: str | Path, twm: MiniTWM, ppo: ResidualPPOPolicy) -> int:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        twm.load_state_dict(payload["twm_state_dict"])
        ppo.load_state_dict(payload["ppo_state_dict"])
        twm.eval()
        ppo.eval()
        return int(payload.get("update_step", 0))
