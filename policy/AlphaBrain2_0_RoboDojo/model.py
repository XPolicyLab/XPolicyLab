"""XPolicyLab policy adapter for AlphaBrain 2.0 on RoboDojo (ARX-X5 joint control)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_action_dim, get_batch_size, get_robot_action_dim_info

from .src.runtime import AlphaBrain2Runner, resolve_checkpoint_directory

TAG = "[AlphaBrain 2.0]"
POLICY_DIR = Path(__file__).resolve().parent


class Model(ModelTemplate):
    """AlphaBrain 2.0 policy server adapter supporting both single-env and batched RoboDojo evaluation."""

    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.model_cfg = dict(model_cfg)
        self.action_type = str(model_cfg.get("action_type") or "joint")
        self.env_cfg_type = str(model_cfg.get("env_cfg_type") or "arx_x5")

        if self.env_cfg_type != "arx_x5":
            raise ValueError(
                f"AlphaBrain 2.0 currently supports env_cfg_type='arx_x5' only, got {self.env_cfg_type!r}"
            )
        if self.action_type != "joint":
            raise ValueError(f"AlphaBrain 2.0 currently supports action_type='joint' only, got {self.action_type!r}")

        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.action_dim = get_action_dim(self.env_cfg_type, self.action_type)
        self.batch_size = get_batch_size(self.env_cfg_type)

        checkpoint_dir = resolve_checkpoint_directory(self.model_cfg, POLICY_DIR)
        self.runner = AlphaBrain2Runner(
            checkpoint_dir=checkpoint_dir,
            model_cfg=self.model_cfg,
            robot_action_dim_info=self.robot_action_dim_info,
        )
        if self.action_dim != self.runner.cfg.native_action_dim:
            raise ValueError(
                f"AlphaBrain 2.0 checkpoint native_action_dim={self.runner.cfg.native_action_dim} "
                f"does not match XPolicyLab action_dim={self.action_dim}"
            )
        self._last_env_indices: list[int] = []
        self._known_batch_width: int | None = None
        print(
            f"{TAG} ready: checkpoint={checkpoint_dir}, device={self.runner.device}, "
            f"attn={self.runner.network.qwen_vl_interface.attn_implementation}, "
            f"execution_horizon={self.runner.execution_horizon}, "
            f"denoising_steps={self.runner.num_inference_steps}, "
            f"history_frames={self.runner.cfg.observation.history_frames}, "
            f"loaded_keys={self.runner.load_info['loaded_keys']}",
            flush=True,
        )

    def reset(self) -> None:
        self.runner.reset()
        self._last_env_indices = []
        self._known_batch_width = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        env_idx = int(obs.get("env_idx", 0))
        self.runner.update_obs(obs, default_env_idx=env_idx)
        self._last_env_indices = [env_idx]

    def update_obs_batch(self, obs_list: list[dict[str, Any]] | dict[str, Any]) -> None:
        rows = [obs_list] if isinstance(obs_list, dict) else list(obs_list)
        if not rows:
            return
        has_explicit = ["env_idx" in obs and obs["env_idx"] is not None for obs in rows]
        if not all(has_explicit):
            if any(has_explicit):
                raise ValueError("Mixed explicit and missing 'env_idx' entries in update_obs_batch")
            if self._known_batch_width is not None and len(rows) != self._known_batch_width:
                raise ValueError(
                    "Partial active-environment batch passed to update_obs_batch without explicit 'env_idx'"
                )
        if self._known_batch_width is None:
            self._known_batch_width = len(rows)

        indices: list[int] = []
        for fallback_idx, obs in enumerate(rows):
            env_idx = int(obs["env_idx"]) if "env_idx" in obs and obs["env_idx"] is not None else fallback_idx
            self.runner.update_obs(obs, default_env_idx=env_idx)
            indices.append(env_idx)
        self._last_env_indices = indices

    def get_action(self) -> list[dict[str, Any]]:
        env_idx = self._last_env_indices[0] if self._last_env_indices else 0
        return self.runner.predict_batch([env_idx])[0]

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, Any]]]:
        if env_idx_list is None:
            indices = list(self._last_env_indices) if self._last_env_indices else list(range(self.batch_size))
        else:
            indices = [int(i) for i in env_idx_list]
        return self.runner.predict_batch(indices)
