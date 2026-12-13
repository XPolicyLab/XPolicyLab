"""XPolicyLab Model adapter for TVWLA-Harness v7.0 (runs inside the policy server).

Strict XPolicyLab & RoboDojo compliance:
  - Receives already-decoded RGB arrays from PolicyServer; performs zero image decoding or channel swaps.
  - Uses XPolicyLab.utils.process_data for robot action dimensions and schema validation.
  - Strictly ignores task_name for routing (single frozen prompt, harness, skills, and checkpoint across all tasks).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
_XPL_PARENT = _HERE.parents[2]
if str(_XPL_PARENT) not in sys.path:
    sys.path.insert(0, str(_XPL_PARENT))

from XPolicyLab.model_template import ModelTemplate  # noqa: E402
from XPolicyLab.utils.process_data import (  # noqa: E402
    get_action_dim,
    get_batch_size,
    get_robot_action_dim_info,
    get_robot_state_schema,
)


def _resolve_tvwla_root(model_cfg: Dict[str, Any]) -> Path:
    explicit = model_cfg.get("tvwla_root") or os.environ.get("TVWLA_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()
    for cand in (*_HERE.parents, Path.cwd()):
        if (cand / "src" / "tvwla").is_dir():
            return cand
    if (_HERE / "vendor" / "src" / "tvwla").is_dir():
        return (_HERE / "vendor").resolve()
    return _HERE


class Model(ModelTemplate):
    """Official XPolicyLab adapter wrapping TVWLAHarnessV7Agent."""

    def __init__(self, model_cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.model_cfg = dict(model_cfg)
        self.action_type = str(model_cfg.get("action_type") or "joint")
        self.env_cfg_type = str(model_cfg.get("env_cfg_type") or "arx_x5")
        if self.action_type != "joint":
            raise ValueError(f"TVWLA_Harness supports action_type='joint' only, got {self.action_type!r}")

        self.action_dim = get_action_dim(self.env_cfg_type, self.action_type)
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.batch_size = get_batch_size(self.env_cfg_type)
        self.action_schema = get_robot_state_schema(self.action_type, self.robot_action_dim_info)

        tvwla_root = _resolve_tvwla_root(self.model_cfg)
        src_dir = tvwla_root / "src"
        if src_dir.is_dir() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))

        from tvwla.robodojo.harness_v7 import TVWLAHarnessV7Agent  # noqa: E402

        cfg_path = self.model_cfg.get("config_path") or (tvwla_root / "configs" / "robodojo_arx_x5.yaml")
        prompt_path = self.model_cfg.get("system_prompt_path") or (_HERE / "prompts" / "system_prompt.md")

        # Resolve frozen checkpoint (explicit path, policy/TVWLA_Harness/checkpoints/, or RoboDojo/checkpoints/)
        ckpt_path_cfg = self.model_cfg.get("checkpoint_path") or os.environ.get("TVWLA_CHECKPOINT_PATH")
        ckpt_name = str(self.model_cfg.get("ckpt_name") or "").strip()
        resolved_ckpt: Optional[Path] = None
        if ckpt_path_cfg:
            resolved_ckpt = Path(str(ckpt_path_cfg)).expanduser().resolve()
        elif ckpt_name and ckpt_name.lower() not in ("none", "debug", "default"):
            candidates = [
                Path(ckpt_name),
                _HERE / "checkpoints" / ckpt_name / f"{ckpt_name}.pt",
                _HERE / "checkpoints" / f"{ckpt_name}.pt",
                tvwla_root / "RoboDojo" / "checkpoints" / f"{ckpt_name}.pt",
                _HERE / "checkpoints" / "tvwla_arx_x5a_v7_frozen" / "tvwla_arx_x5a_v7_frozen.pt",
                tvwla_root / "RoboDojo" / "checkpoints" / "tvwla_arx_x5a_v7_frozen.pt",
            ]
            for cand in candidates:
                if cand.is_file():
                    resolved_ckpt = cand.resolve()
                    break
            if resolved_ckpt is None:
                raise FileNotFoundError(
                    f"Requested checkpoint '{ckpt_name}' not found under {_HERE / 'checkpoints'} or {tvwla_root / 'RoboDojo' / 'checkpoints'}"
                )
        else:
            for cand in (
                _HERE / "checkpoints" / "tvwla_arx_x5a_v7_frozen" / "tvwla_arx_x5a_v7_frozen.pt",
                tvwla_root / "RoboDojo" / "checkpoints" / "tvwla_arx_x5a_v7_frozen.pt",
            ):
                if cand.is_file():
                    resolved_ckpt = cand.resolve()
                    break

        # In XPolicyLab debug smoke runs (`EVAL_ENV_TYPE=debug` or `TVWLA_USE_VLM=0`), run offline deterministic hold
        env_use_vlm = os.environ.get("TVWLA_USE_VLM")
        if env_use_vlm is not None:
            use_vlm = env_use_vlm.strip().lower() not in ("0", "false", "no")
        elif os.environ.get("EVAL_ENV_TYPE", "").strip().lower() == "debug" or ckpt_name.lower() == "debug":
            use_vlm = False
        else:
            use_vlm = bool(self.model_cfg.get("use_vlm", True))

        non_blocking = bool(self.model_cfg.get("non_blocking_wait", True))
        if not use_vlm:
            non_blocking = False

        self.agent = TVWLAHarnessV7Agent(
            config_path=cfg_path,
            checkpoint_path=resolved_ckpt,
            system_prompt_path=prompt_path,
            use_vlm=use_vlm,
            non_blocking_wait=non_blocking,
            micro_chunk_steps=int(self.model_cfg.get("micro_chunk_steps", 2)),
            max_vlm_turns=int(self.model_cfg.get("max_vlm_turns", 32)),
            enable_ppo_residual=bool(self.model_cfg.get("enable_ppo_residual", True)),
            residual_pos_scale_m=float(self.model_cfg.get("residual_pos_scale_m", 0.005)),
            save_debug_dir=self.model_cfg.get("save_debug_dir") or os.environ.get("TVWLA_DEBUG_DIR"),
        )
        print(
            f"[TVWLA_Harness] Initialized (env_cfg={self.env_cfg_type}, action_type={self.action_type}, "
            f"use_vlm={use_vlm}, params={self.agent.trainable_param_count:,}, "
            f"ckpt={self.agent.checkpoint_path}, prompt_sha256={self.agent.system_prompt_sha256[:12]})",
            flush=True,
        )

    def reset(self) -> None:
        self.agent.reset()

    def update_obs(self, obs: Dict[str, Any]) -> None:
        self.agent.update_obs(obs)

    def update_obs_batch(self, obs_list: Sequence[Dict[str, Any]]) -> None:
        self.agent.update_obs_batch(obs_list)

    def get_action(self) -> List[Dict[str, Any]]:
        actions = self.agent.get_action()
        if actions and isinstance(actions[0], dict):
            if actions[0].get("tvwla_wait") or actions[0].get("tvwla_finish"):
                return actions
        # Ensure output keys strictly match XPolicyLab robot schema
        validated: List[Dict[str, np.ndarray]] = []
        for step in actions:
            validated.append(
                {k: np.asarray(step[k], dtype=np.float32).reshape(dim) for k, dim in self.action_schema.items()}
            )
        return validated

    def get_action_batch(self, env_idx_list: Optional[Sequence[int]] = None) -> List[List[Dict[str, Any]]]:
        n = 1 if env_idx_list is None else len(env_idx_list)
        if n != 1:
            raise NotImplementedError("TVWLA_Harness runs with eval_batch=false (1 environment per server).")
        return [self.get_action()]

    def on_trial_end(self, result: Optional[Dict[str, Any]] = None) -> None:
        self.agent.on_trial_end(result)
