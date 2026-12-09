from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)

POLICY_DIR = Path(__file__).resolve().parent
if str(POLICY_DIR) not in sys.path:
    sys.path.insert(0, str(POLICY_DIR))

from noe_robotwin.config import load_config, require_contract, validate_runtime_paths
from noe_robotwin.inference import NativePolicy


CHECKPOINTS_DIR = POLICY_DIR / "checkpoints"
CAMERA_KEYS = {
    "head_camera": "cam_head",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}


def _none_like(value: Any) -> bool:
    return value is None or str(value).strip().lower() in {"", "none", "null"}


def _instruction(obs: dict, fallback: str) -> str:
    value = obs.get("task_instruction", obs.get("instruction", obs.get("instructions")))
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, np.ndarray):
        value = (
            value.item()
            if value.shape == ()
            else (value.reshape(-1)[0] if value.size else None)
        )
    if isinstance(value, (bytes, np.bytes_)):
        value = bytes(value).decode("utf-8")
    text = "" if value is None else str(value).strip()
    return text or fallback


def _decoded_rgb(value: Any, name: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
        raise ValueError(f"{name} must be a decoded HWC RGB array, got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _resolve_checkpoint(model_cfg: dict) -> Path:
    root = resolve_checkpoint_root(
        model_cfg,
        CHECKPOINTS_DIR,
        policy_dir=POLICY_DIR,
        explicit_keys=("checkpoint_path", "ckpt_path", "model_dir"),
        must_exist=True,
    )
    if root.is_file():
        if root.name != "mp_rank_00_model_states.pt" or root.parent.name != "native":
            raise ValueError(f"Expected native model weights: {root}")
        return root
    if (root / "READY").is_file() or (
        root / "native/mp_rank_00_model_states.pt"
    ).is_file():
        return root
    candidates = (
        sorted((root / "checkpoints").glob("step_*"))
        if (root / "checkpoints").is_dir()
        else []
    )
    candidates = [
        path
        for path in candidates
        if (path / "READY").is_file()
        or (path / "native/mp_rank_00_model_states.pt").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"No native NOE WAM model weights under {root}")
    return candidates[-1]


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        if self.model_cfg.get("action_type") != "ee":
            raise ValueError("Noe-0-Preview requires action_type=ee")
        env_cfg_type = self.model_cfg.get("env_cfg_type")
        if not env_cfg_type:
            raise ValueError("env_cfg_type is required")
        self.robot_action_dim_info = get_robot_action_dim_info(env_cfg_type)
        if (
            len(self.robot_action_dim_info["arm_dim"]) != 2
            or sum(self.robot_action_dim_info["ee_dim"]) != 2
        ):
            raise ValueError(
                "Noe-0-Preview requires a dual-arm RoboTwin EEF16 environment"
            )
        config_path = Path(
            str(self.model_cfg.get("config_path") or "configs/spaceaug_global.yaml")
        )
        config_path = (
            config_path if config_path.is_absolute() else POLICY_DIR / config_path
        )
        config = load_config(config_path)
        require_contract(config)
        if not _none_like(self.model_cfg.get("checkpoint_path")) or not _none_like(
            self.model_cfg.get("ckpt_name")
        ):
            config["runtime"]["checkpoint"] = str(_resolve_checkpoint(self.model_cfg))
        validate_runtime_paths(config, checkpoint=config["runtime"]["checkpoint"])
        self.replan_steps = int(
            self.model_cfg.get("replan_steps") or config["model"]["replan_steps"]
        )
        self.action_horizon = int(config["model"]["action_horizon"])
        if not 1 <= self.replan_steps <= self.action_horizon:
            raise ValueError("replan_steps must be in [1, action_horizon]")
        self.policy = NativePolicy(config, POLICY_DIR)
        self.default_instruction = str(
            self.model_cfg.get("default_instruction") or "follow the instruction"
        )
        self.default_seed = int(
            config["model"]["seed"]
            if self.model_cfg.get("seed") is None
            else self.model_cfg["seed"]
        )
        self._obs = None
        self._batch = {}

    def _prepare(self, obs: dict):
        vision = obs["vision"]
        missing = [source for source in CAMERA_KEYS.values() if source not in vision]
        if missing:
            raise ValueError(f"Missing XPolicyLab RGB cameras: {missing}")
        images = {
            target: _decoded_rgb(vision[source]["color"], source)
            for target, source in CAMERA_KEYS.items()
        }
        xpl_state = pack_robot_state(
            obs, "ee", self.robot_action_dim_info, source_type="obs", state_type="state"
        ).astype(np.float32)
        return (
            images,
            xpl_state,
            _instruction(obs, self.default_instruction),
            int(obs.get("seed", self.default_seed)),
        )

    def _infer(self, obs: dict):
        images, state, prompt, seed = self._prepare(obs)
        prediction = np.asarray(self.policy.infer(images, state, prompt, seed))
        if (
            prediction.shape != (self.action_horizon, 16)
            or not np.issubdtype(prediction.dtype, np.number)
            or not np.isfinite(prediction).all()
        ):
            raise ValueError("Policy must return a finite EEF16 action chunk")
        model_action = prediction[: self.replan_steps].copy()
        for action in model_action:
            for offset in (3, 11):
                quaternion = action[offset : offset + 4]
                norm = float(np.linalg.norm(quaternion))
                if not np.isfinite(norm) or norm < 1e-8:
                    raise ValueError(
                        "Predicted zero or non-finite quaternion cannot control RoboTwin"
                    )
        return unpack_robot_state(
            model_action, "ee", self.robot_action_dim_info, source_type="obs"
        )

    def update_obs(self, obs):
        self._obs = obs

    def update_obs_batch(self, obs_list):
        self._batch = {int(obs["env_idx"]): obs for obs in obs_list}

    def get_action(self):
        if self._obs is None:
            raise RuntimeError("update_obs must be called before get_action")
        return self._infer(self._obs)

    def get_action_batch(self, env_idx_list=None):
        indices = (
            list(self._batch)
            if env_idx_list is None
            else [int(index) for index in env_idx_list]
        )
        return [self._infer(self._batch[index]) for index in indices]

    def reset(self):
        self._obs = None
        self._batch = {}
