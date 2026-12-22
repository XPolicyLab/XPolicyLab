"""XPolicyLab WebSocket Model adapter for TwinRUA (RoboDojo Agent Track).

Follows CONTRIBUTING.md strictly:
- Never decodes camera images or swaps RGB/BGR channels (handled by PolicyServer).
- Reads action dimensions via XPolicyLab.utils.process_data.
- Resolves optional local checkpoints via XPolicyLab.utils.checkpoint_resolver.
- Zero simulator handles; episode-local workspace isolated per reset()/on_trial_end().
"""

from __future__ import annotations

import os
import uuid
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_action_dim, get_batch_size, get_robot_action_dim_info

_POLICY_DIR = Path(__file__).resolve().parent
_XPL_ROOT = _POLICY_DIR.parent.parent
_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_API_LABELS = {"", "none", "null", "api", "eval", "default", "twinrua"}


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        self.model_cfg = dict(model_cfg)
        self.env_cfg_type = str(self.model_cfg.get("env_cfg_type") or "arx_x5")
        self.action_type = str(self.model_cfg.get("action_type") or "joint")
        if self.env_cfg_type != "arx_x5" or self.action_type != "joint":
            raise ValueError(
                f"TwinRUA supports env_cfg_type='arx_x5' and action_type='joint' "
                f"(got {self.env_cfg_type!r} / {self.action_type!r})"
            )
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.action_dim = get_action_dim(self.env_cfg_type, self.action_type)
        self.batch_size = get_batch_size(self.env_cfg_type)
        if len(self.robot_action_dim_info["arm_dim"]) != 2 or self.robot_action_dim_info["ee_dim"] != [1, 1]:
            raise ValueError("TwinRUA requires dual 6-DoF X5 arms with scalar gripper commands")

        self.debug_mode = (
            os.environ.get("EVAL_ENV_TYPE") == "debug"
            or bool(self.model_cfg.get("debug_mode", False))
        )
        # PolicyServer constructs the model on the main thread and dispatches get_action to a worker.
        if not self.debug_mode and find_spec("twin_rua") is not None:
            from .ws_backend import install_session_shutdown_hook

            install_session_shutdown_hook()
        self.poll_timeout_s = float(self.model_cfg.get("poll_timeout_s") or 20.0)
        self.checkpoint_root = self._resolve_optional_checkpoint()

        raw_out = str(self.model_cfg.get("output_root") or "runs/TwinRUA")
        out_path = Path(raw_out).expanduser()
        if not out_path.is_absolute():
            out_path = _XPL_ROOT / out_path
        self.run_root = out_path / uuid.uuid4().hex

        self._session = None
        self._debug_obs: dict[str, np.ndarray] | None = None
        self._pending_initial_obs: dict[str, Any] | None = None
        self._fresh_obs = False
        self._debug_step_count = 0

    def _resolve_optional_checkpoint(self) -> Path | None:
        ckpt_raw = str(self.model_cfg.get("ckpt_name") or "").strip()
        has_explicit = any(
            str(self.model_cfg.get(k) or "").strip()
            for k in ("model_path", "checkpoint_path", "ckpt_path", "model_dir", "pretrained_path")
        )
        if not has_explicit and ckpt_raw.casefold() in _API_LABELS:
            return None
        candidate = resolve_checkpoint_root(
            self.model_cfg,
            _POLICY_DIR / "checkpoints",
            policy_dir=_POLICY_DIR,
            must_exist=False,
        )
        return candidate if candidate.exists() else None

    def reset(self) -> None:
        """Idempotent episode reset (handles TestEnv + deploy.py double-reset cleanly)."""
        if self._session is not None:
            self._session.close()
            self._session = None
        self._debug_obs = None
        self._pending_initial_obs = None
        self._fresh_obs = False
        self._debug_step_count = 0

    def on_trial_end(self, result: dict[str, Any] | None = None) -> None:
        # Never inspect or retain evaluator outcome/score payloads across episodes.
        del result
        session = self._session
        self._session = None
        if session is not None and hasattr(session, "finish_from_env"):
            session.finish_from_env()
        elif session is not None:
            session.close()
        self.reset()

    def _validate_and_extract_state(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        vision = obs.get("vision")
        if not isinstance(vision, dict) or not vision:
            raise ValueError("Observation missing 'vision' dictionary")
        for cam_name, cam_data in vision.items():
            image = np.asarray(cam_data["color"])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Expected pre-decoded uint8 RGB array for {cam_name!r}, got {image.shape} {image.dtype}")

        state = obs.get("state")
        if not isinstance(state, dict):
            raise ValueError("Observation missing 'state' dictionary")
        extracted: dict[str, np.ndarray] = {}
        for idx, arm in enumerate(("left", "right")):
            for part, dim in (
                ("arm", self.robot_action_dim_info["arm_dim"][idx]),
                ("ee", self.robot_action_dim_info["ee_dim"][idx]),
            ):
                key = f"{arm}_{part}_joint_state"
                val = np.asarray(state[key], dtype=np.float32).reshape(-1)
                if val.size != dim or not np.isfinite(val).all():
                    raise ValueError(f"Invalid {key}: shape={val.shape}, expected=({dim},)")
                if part == "ee":
                    val = np.clip(val, 0.0, 1.0)
                extracted[key] = val.copy()
        return extracted

    def update_obs(self, obs: dict[str, Any]) -> None:
        extracted_state = self._validate_and_extract_state(obs)
        if self.debug_mode:
            self._debug_obs = extracted_state
            self._fresh_obs = True
            return

        # Copy decoded arrays so read-only MsgPack buffers cannot alias across turns.
        clean_vision = {
            cam: {
                "color": np.asarray(cam_dict["color"], dtype=np.uint8).copy(),
                "intrinsic_matrix": cam_dict.get("intrinsic_matrix"),
                **{
                    key: np.asarray(cam_dict[key]).copy()
                    for key in ("extrinsics_matrix", "extrinsic_matrix")
                    if cam_dict.get(key) is not None
                },
            }
            for cam, cam_dict in obs["vision"].items()
            if isinstance(cam_dict, dict) and "color" in cam_dict
        }
        # Strict allowlist: copy only consumed robot state arrays and official detailed_instruction.
        _ALLOWED_STATE_KEYS = (
            "left_arm_joint_state",
            "right_arm_joint_state",
            "left_ee_joint_state",
            "right_ee_joint_state",
            "left_ee_pose",
            "right_ee_pose",
        )
        clean_state = {
            k: np.asarray(obs["state"][k]).copy()
            for k in _ALLOWED_STATE_KEYS
            if k in obs["state"] and isinstance(obs["state"][k], (list, tuple, np.ndarray))
        }
        raw_extra = obs.get("extra_info")
        clean_extra: dict[str, Any] = {}
        if isinstance(raw_extra, dict) and raw_extra.get("detailed_instruction") is not None:
            clean_extra["detailed_instruction"] = str(raw_extra["detailed_instruction"])
        clean_obs: dict[str, Any] = {
            "instruction": str(obs.get("instruction") or ""),
            "extra_info": clean_extra,
            "vision": clean_vision,
            "state": {
                **clean_state,
                **{k: v for k, v in extracted_state.items() if k in _ALLOWED_STATE_KEYS},
            },
        }
        if self._session is None:
            self._pending_initial_obs = clean_obs
        else:
            self._session.push_obs(clean_obs)
        self._fresh_obs = True

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if self.debug_mode:
            if not self._fresh_obs or self._debug_obs is None:
                raise RuntimeError("update_obs() must be called before get_action()")
            self._fresh_obs = False
            self._debug_step_count += 1
            return [{k: v.copy() for k, v in self._debug_obs.items()}]

        if self._session is None:
            if self._pending_initial_obs is None:
                raise RuntimeError("update_obs() must be called before get_action()")
            from .ws_backend import WsEpisodeSession

            ep_dir = self.run_root / "episodes" / uuid.uuid4().hex
            self._session = WsEpisodeSession(
                self._pending_initial_obs,
                self.model_cfg,
                _WORKSPACE_ROOT,
                ep_dir,
            )
            self._pending_initial_obs = None
        return self._session.poll_action(self.poll_timeout_s)

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise ValueError("TwinRUA uses eval_batch=false (one environment per policy server)")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise ValueError("TwinRUA supports single-environment execution per server")
        return [self.get_action()]
