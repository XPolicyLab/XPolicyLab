"""XPolicyLab model adapter for AlphaBrain2_0."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_action_dim, get_robot_action_dim_info, get_robot_state_schema

from .src.geometry import active_action_dim_mask, decode_joints, encode_state, load_norm_stats
from .src.modeling import AlphaBrain2Model
from .src.vision import history_indices, prepare_views

POLICY_DIR = Path(__file__).resolve().parent
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def _require_vector(state: dict[str, Any], key: str, width: int) -> np.ndarray:
    raw = state.get(key)
    if raw is None:
        raise ValueError(f"Observation missing required state field '{key}'")
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.shape != (width,):
        raise ValueError(f"Expected '{key}' to have length {width}, got shape {np.asarray(raw).shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in observation state field '{key}'")
    return arr.copy()


class _EpisodeHistory:
    """Per-episode sparse causal observation buffer (F0 + rolling 24-step window)."""

    def __init__(self) -> None:
        self.first: tuple[list[np.ndarray], np.ndarray, np.ndarray] | None = None
        self.recent: dict[int, tuple[list[np.ndarray], np.ndarray, np.ndarray]] = {}
        self.step: int = -1
        self.instruction: str = ""

    def add(self, obs: dict[str, Any]) -> None:
        instruction = obs.get("instruction") or ""
        if isinstance(instruction, list):
            instruction = instruction[0] if instruction else ""

        vision = obs.get("vision")
        if not isinstance(vision, dict):
            raise ValueError("Observation missing required 'vision' dictionary")
        frames: list[np.ndarray] = []
        for cam in CAMERAS:
            cam_dict = vision.get(cam)
            if not isinstance(cam_dict, dict) or cam_dict.get("color") is None:
                raise ValueError(f"Observation missing required RGB frame for '{cam}'")
            arr = np.asarray(cam_dict["color"], dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[-1] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError(f"Expected non-empty HWC RGB frame for '{cam}', got shape {arr.shape}")
            frames.append(arr.copy())

        state = obs.get("state")
        if not isinstance(state, dict):
            raise ValueError("Observation missing required 'state' dictionary")
        left_arm = _require_vector(state, "left_arm_joint_state", 6)
        left_grip = _require_vector(state, "left_ee_joint_state", 1)
        right_arm = _require_vector(state, "right_arm_joint_state", 6)
        right_grip = _require_vector(state, "right_ee_joint_state", 1)
        joint14 = np.concatenate([left_arm, left_grip, right_arm, right_grip], axis=0)
        joint14[[6, 13]] = np.clip(joint14[[6, 13]], 0.0, 1.0)

        left_ee = _require_vector(state, "left_ee_pose", 7)
        right_ee = _require_vector(state, "right_ee_pose", 7)
        for pose in (left_ee, right_ee):
            qnorm = float(np.linalg.norm(pose[3:7]))
            if qnorm < 1e-6 or not np.isfinite(qnorm):
                raise ValueError("Invalid EEF quaternion in observation")
            pose[3:7] = pose[3:7] / qnorm

        self.step += 1
        if str(instruction).strip():
            self.instruction = str(instruction).strip()

        world_ee16 = np.concatenate([left_ee, left_grip, right_ee, right_grip], axis=0)
        record = (frames, joint14, world_ee16)
        if self.step == 0:
            self.first = record
        self.recent[self.step] = record
        cutoff = self.step - 24
        self.recent = {k: v for k, v in self.recent.items() if k >= cutoff}

    def build_model_inputs(self, stats: dict[str, Any], fps: float = 30.0) -> dict[str, Any]:
        if self.step < 0 or self.first is None:
            raise RuntimeError("update_obs() must be called before get_action()")
        if not self.instruction:
            raise ValueError("Missing task instruction for this episode")
        indices = list(history_indices(self.step))
        records = [self.first if t == 0 else self.recent[t] for t in indices]

        # Camera-major order: 8 head, 8 left_wrist, 8 right_wrist.
        views_camera_major = [rec[0][cam_idx] for cam_idx in range(3) for rec in records]
        images = prepare_views(views_camera_major, step=self.step)
        joints = np.stack([rec[1] for rec in records], axis=0)
        world_ee = np.stack([rec[2] for rec in records], axis=0)
        norm_state, state_mask = encode_state(joints, world_ee, stats)
        rel_time = ((np.asarray(indices, dtype=np.float32) - float(self.step)) / float(fps)).astype(np.float32)

        return {
            "images": images,
            "instruction": self.instruction,
            "state": norm_state,
            "state_relative_time": rel_time,
            "state_valid": state_mask.any(axis=-1),
        }


class Model(ModelTemplate):
    """XPolicyLab adapter for AlphaBrain2_0."""

    def __init__(self, model_cfg: dict[str, Any]) -> None:
        self.model_cfg = model_cfg
        self.action_type = str(model_cfg["action_type"])
        self.env_cfg_type = str(model_cfg["env_cfg_type"])
        self.action_dim = get_action_dim(self.env_cfg_type, self.action_type)
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        if self.action_type != "joint":
            raise ValueError(f"AlphaBrain2_0 outputs absolute joint commands (action_type='joint'), got {self.action_type!r}")
        arm_dims = [int(x) for x in self.robot_action_dim_info.get("arm_dim", ())]
        ee_dims = [int(x) for x in self.robot_action_dim_info.get("ee_dim", ())]
        if arm_dims != [6, 6] or ee_dims != [1, 1]:
            raise ValueError(
                f"AlphaBrain2_0 requires bimanual 6+1 joint layout (arm_dim=[6, 6], ee_dim=[1, 1]), "
                f"got arm_dim={arm_dims}, ee_dim={ee_dims}"
            )

        self.seed = int(model_cfg.get("seed", 0) or 0)
        self.case_seed = self.seed
        self.execution_horizon = int(model_cfg.get("execution_horizon", 16))
        self.denoising_steps = int(model_cfg.get("denoising_steps", 20))
        if self.execution_horizon <= 0:
            raise ValueError(f"execution_horizon must be positive, got {self.execution_horizon}")
        if self.denoising_steps <= 0:
            raise ValueError(f"denoising_steps must be positive, got {self.denoising_steps}")
        self.device = torch.device("cuda")

        ckpt_dir = resolve_checkpoint_root(model_cfg, POLICY_DIR / "checkpoints", policy_dir=POLICY_DIR)
        if not (ckpt_dir / "model.safetensors").is_file() and (ckpt_dir / "latest" / "model.safetensors").is_file():
            ckpt_dir = ckpt_dir / "latest"
        self.norm_stats = load_norm_stats(ckpt_dir / "normalization.json")
        self.model = AlphaBrain2Model.from_pretrained(
            ckpt_dir,
            device=self.device,
            attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
            num_inference_timesteps=self.denoising_steps,
        )
        self.model.eval()
        self.action_dim_mask = active_action_dim_mask()
        self.histories: dict[int, _EpisodeHistory] = {}
        self.generators: dict[int, torch.Generator] = {}
        self._last_env_idx: int | None = None
        self._last_batch_env_indices: list[int] | None = None
        print(
            f"[AlphaBrain2_0] Loaded {ckpt_dir} on {self.device} "
            f"(execution_horizon={self.execution_horizon}, denoising_steps={self.denoising_steps})",
            flush=True,
        )

    def prepare_case(self, case_meta: dict[str, Any] | None = None) -> None:
        self.case_seed = int((case_meta or {}).get("seed", self.seed))

    def _history(self, env_idx: int) -> _EpisodeHistory:
        if env_idx not in self.histories:
            self.histories[env_idx] = _EpisodeHistory()
            self.generators[env_idx] = torch.Generator(device=self.device).manual_seed(self.case_seed + env_idx)
        return self.histories[env_idx]

    def update_obs(self, obs: dict[str, Any]) -> None:
        env_idx = int(obs.get("env_idx", 0))
        self._history(env_idx).add(obs)
        self._last_env_idx = env_idx
        self._last_batch_env_indices = [env_idx]

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        batch_indices: list[int] = []
        seen: set[int] = set()
        for i, obs in enumerate(obs_list):
            env_idx = int(obs.get("env_idx", i))
            if env_idx in seen:
                raise ValueError(f"Duplicate env_idx {env_idx} in update_obs_batch()")
            seen.add(env_idx)
            self._history(env_idx).add(obs)
            batch_indices.append(env_idx)
        if batch_indices:
            self._last_env_idx = batch_indices[-1]
            self._last_batch_env_indices = batch_indices

    def _pack_action_dict(self, joint14: np.ndarray) -> dict[str, np.ndarray]:
        schema = get_robot_state_schema(self.action_type, self.robot_action_dim_info)
        raw_map = {
            "left_arm_joint_state": joint14[0:6],
            "left_ee_joint_state": joint14[6:7],
            "right_arm_joint_state": joint14[7:13],
            "right_ee_joint_state": joint14[13:14],
        }
        result: dict[str, np.ndarray] = {}
        for key, width in schema.items():
            if key not in raw_map or raw_map[key].shape[0] != width:
                raise ValueError(f"Unsupported action schema entry {key!r} with width {width}")
            result[key] = raw_map[key].astype(np.float32, copy=True)
        return result

    def _predict_for_envs(self, env_indices: list[int]) -> list[list[dict[str, np.ndarray]]]:
        if not env_indices:
            return []
        if len(set(env_indices)) != len(env_indices):
            raise ValueError(f"Duplicate env_idx in action request: {env_indices}")
        missing = [idx for idx in env_indices if idx not in self.histories]
        if missing:
            raise RuntimeError(f"update_obs() must be called before get_action() for env_idx={missing}")
        rows = [self.histories[idx].build_model_inputs(self.norm_stats) for idx in env_indices]
        batch_mask = np.broadcast_to(self.action_dim_mask, (len(rows), 80)).copy()
        horizon_len = self.model.action_horizon
        action_dim = self.model.action_model.action_dim
        noise = torch.stack(
            [
                torch.randn(
                    (horizon_len, action_dim),
                    generator=self.generators[idx],
                    device=self.device,
                    dtype=torch.float32,
                )
                for idx in env_indices
            ],
            dim=0,
        )
        packed = self.model.predict_action(
            images=[r["images"] for r in rows],
            instructions=[r["instruction"] for r in rows],
            state=np.stack([r["state"] for r in rows], axis=0),
            state_relative_time=np.stack([r["state_relative_time"] for r in rows], axis=0),
            state_valid=np.stack([r["state_valid"] for r in rows], axis=0),
            action_dim_mask=batch_mask,
            noise=noise,
            num_steps=self.denoising_steps,
        )
        joints = decode_joints(packed, self.norm_stats)  # [B, 50, 14]
        horizon = min(self.execution_horizon, joints.shape[1])
        return [[self._pack_action_dict(joints[b, t]) for t in range(horizon)] for b in range(len(rows))]

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if self._last_env_idx is None:
            raise RuntimeError("update_obs() must be called before get_action()")
        return self._predict_for_envs([self._last_env_idx])[0]

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        if env_idx_list is None:
            if not self._last_batch_env_indices:
                raise RuntimeError("update_obs() or update_obs_batch() must be called before get_action_batch()")
            indices = list(self._last_batch_env_indices)
        else:
            indices = [int(i) for i in env_idx_list]
        return self._predict_for_envs(indices)

    def reset(self) -> None:
        self.histories.clear()
        self.generators.clear()
        self._last_env_idx = None
        self._last_batch_env_indices = None
