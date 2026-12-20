"""Official RoboDojo deployment entrypoint for FlashRUA (pure-RGB Programmable Action-Queue)."""

from __future__ import annotations

from typing import Any

from .hybrid_queue.runner import eval_one_episode_hybrid


def eval_one_episode(TASK_ENV: Any, model_client: Any = None) -> None:
    """Run one official RoboDojo episode (pure RGB + proprioception, zero privileged state)."""
    eval_one_episode_hybrid(TASK_ENV, model_client)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any = None) -> None:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise RuntimeError(f"FlashRUA requires eval_batch=false (got num_envs={num_envs})")
    eval_one_episode(TASK_ENV, model_client)
