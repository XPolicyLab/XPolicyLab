"""OnlineORLTool: triggers Mini-TWM + PPO-Clip online gradient descent and weight hot-reload."""

from __future__ import annotations

from typing import Dict

from tvwla.fast_loop.runtime import FastLoopRuntime
from tvwla.tactile.episode_buffer import EpisodeBuffer
from tvwla.tactile.trainer import OnlineORLTrainer


class OnlineORLTool:
    """Strictly typed slow-loop interface to background Mini-TWM + PPO gradient updates."""

    def __init__(
        self,
        episode_buffer: EpisodeBuffer,
        trainer: OnlineORLTrainer,
        fast_loop: FastLoopRuntime,
    ) -> None:
        self.episode_buffer = episode_buffer
        self.trainer = trainer
        self.fast_loop = fast_loop

    def trigger_ppo_update(self, min_episodes: int = 5) -> Dict[str, float]:
        """Run Mini-TWM + PPO-Clip update when buffer meets threshold and hot-reload fast loop."""
        if not self.fast_loop.cfg.online_learning_allowed:
            return {"skipped": 1.0, "competition_frozen": 1.0}
        if self.episode_buffer.pending_count < min_episodes:
            return {"skipped": 1.0, "buffered": float(self.episode_buffer.pending_count)}

        ppo_traces = self.episode_buffer.consume_for_update(fresh_only=True)
        twm_traces = self.episode_buffer.sample_replay(max_recent=64)
        if not ppo_traces:
            return {"skipped": 1.0, "buffered": 0.0}
        metrics = self.trainer.update(ppo_traces, twm_traces=twm_traces)
        self.fast_loop.hot_reload_weights(metrics.checkpoint_path)
        return metrics.to_dict()
