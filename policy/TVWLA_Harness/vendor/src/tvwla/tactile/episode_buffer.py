"""Episode trajectory trace persistence and cross-task ORL replay buffer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np


@dataclass
class EpisodeTrace:
    """50 Hz fast-loop rollout trace consumed by Mini-TWM and PPO online updates."""

    episode_id: str
    skill_name: str
    success: bool
    x_twm: np.ndarray  # (T, 34) float32
    c_obs: np.ndarray  # (T, 16) float32
    slip_labels: np.ndarray  # (T,) float32 in {0, 1}
    obs_ppo: np.ndarray  # (T, 164) float32
    actions: np.ndarray  # (T, 8) float32
    log_probs: np.ndarray  # (T,) float32
    values: np.ndarray  # (T,) float32
    rewards: np.ndarray  # (T,) float32
    dones: np.ndarray  # (T,) float32
    # v6.5 credit assignment: which residual dims were executed, what was actually applied, and the gate
    action_masks: Optional[np.ndarray] = None  # (T, 8) float32 in {0, 1}; None -> all ones (legacy traces)
    applied_actions: Optional[np.ndarray] = None  # (T, 8) float32, gated + clipped residual actually executed
    gate_scales: Optional[np.ndarray] = None  # (T,) float32
    outcome: str = ""  # SUCCESS / SOFT_FAIL / HARD_STOP / verified outcome

    def __post_init__(self) -> None:
        T = int(self.x_twm.shape[0])
        a_dim = int(self.actions.shape[1]) if self.actions.ndim == 2 else 8
        if self.action_masks is None:
            self.action_masks = np.ones((T, a_dim), dtype=np.float32)
        if self.applied_actions is None:
            self.applied_actions = np.asarray(self.actions, dtype=np.float32).copy()
        if self.gate_scales is None:
            self.gate_scales = np.ones(T, dtype=np.float32)

    @property
    def policy_step_mask(self) -> np.ndarray:
        """Steps whose residual was actually executed (any masked dim with non-zero gate)."""
        return ((self.action_masks.sum(axis=1) > 0) & (self.gate_scales > 1e-6)).astype(np.float32)

    @property
    def length(self) -> int:
        return int(self.x_twm.shape[0])

    @property
    def total_reward(self) -> float:
        return float(np.sum(self.rewards))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            episode_id=np.array(self.episode_id),
            skill_name=np.array(self.skill_name),
            success=np.array(self.success),
            x_twm=self.x_twm,
            c_obs=self.c_obs,
            slip_labels=self.slip_labels,
            obs_ppo=self.obs_ppo,
            actions=self.actions,
            log_probs=self.log_probs,
            values=self.values,
            rewards=self.rewards,
            dones=self.dones,
            action_masks=self.action_masks,
            applied_actions=self.applied_actions,
            gate_scales=self.gate_scales,
            outcome=np.array(self.outcome),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "EpisodeTrace":
        data = np.load(Path(path), allow_pickle=False)
        return cls(
            episode_id=str(data["episode_id"].item()),
            skill_name=str(data["skill_name"].item()),
            success=bool(data["success"].item()),
            x_twm=data["x_twm"].astype(np.float32),
            c_obs=data["c_obs"].astype(np.float32),
            slip_labels=data["slip_labels"].astype(np.float32),
            obs_ppo=data["obs_ppo"].astype(np.float32),
            actions=data["actions"].astype(np.float32),
            log_probs=data["log_probs"].astype(np.float32),
            values=data["values"].astype(np.float32),
            rewards=data["rewards"].astype(np.float32),
            dones=data["dones"].astype(np.float32),
            action_masks=data["action_masks"].astype(np.float32) if "action_masks" in data.files else None,
            applied_actions=data["applied_actions"].astype(np.float32) if "applied_actions" in data.files else None,
            gate_scales=data["gate_scales"].astype(np.float32) if "gate_scales" in data.files else None,
            outcome=str(data["outcome"].item()) if "outcome" in data.files else "",
        )


class EpisodeBuffer:
    """Persistent cross-task episode pool tracking unconsumed trajectories for TriggerORL."""

    def __init__(self, trace_dir: str | Path, max_capacity: int = 64) -> None:
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.max_capacity = max_capacity
        self._traces: List[EpisodeTrace] = []
        self._ppo_cursor: int = 0

    @property
    def total_count(self) -> int:
        return len(self._traces)

    @property
    def pending_count(self) -> int:
        return max(0, len(self._traces) - self._ppo_cursor)

    def add(self, trace: EpisodeTrace, persist: bool = True) -> Optional[Path]:
        if trace.length == 0:
            return None
        saved_path: Optional[Path] = None
        if persist:
            saved_path = trace.save(self.trace_dir / f"{trace.episode_id}.npz")
        self._traces.append(trace)
        if len(self._traces) > self.max_capacity:
            dropped = len(self._traces) - self.max_capacity
            self._traces = self._traces[-self.max_capacity :]
            self._ppo_cursor = max(0, self._ppo_cursor - dropped)
        return saved_path

    def consume_for_update(self, max_recent: int = 24, fresh_only: bool = True) -> List[EpisodeTrace]:
        """Return ONLY fresh unconsumed trajectories for on-policy PPO and advance cursor (P2-07).

        Pass `fresh_only=False` or call `sample_replay()` when supervised Mini-TWM needs older replay.
        """
        if fresh_only:
            fresh = list(self._traces[self._ppo_cursor :])
            self._ppo_cursor = len(self._traces)
            return fresh[-max_recent:]
        self._ppo_cursor = len(self._traces)
        return list(self._traces[-max_recent:])

    def sample_replay(self, max_recent: int = 64) -> List[EpisodeTrace]:
        """Read-only replay pool for supervised Mini-TWM dynamics learning (does not move PPO cursor)."""
        return list(self._traces[-max_recent:])
