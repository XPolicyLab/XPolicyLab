"""Checkpoint resolution and batched inference runner for AlphaBrain 2.0."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root

from .config import AlphaBrain2Config
from .network import AlphaBrain2Network
from .preprocessing import (
    ARXX5SlotNormalizer,
    RawHistoryBuffer,
    build_observation_turn_items,
    extract_camera_frames,
    resize_frames_to_pil,
    unpack_arx_x5_action_chunk,
    validate_robot_joint_schema,
)


def resolve_checkpoint_directory(model_cfg: dict[str, Any], policy_dir: Path) -> Path:
    """Resolve the checkpoint folder strictly through XPolicyLab.utils.checkpoint_resolver."""
    return Path(resolve_checkpoint_root(model_cfg, policy_dir / "checkpoints", policy_dir=policy_dir)).resolve()


class AlphaBrain2Runner:
    """Stateful per-environment dual-scale history manager and batched inference engine."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        model_cfg: dict[str, Any],
        robot_action_dim_info: Mapping[str, Any],
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        config_path = self.checkpoint_dir / "model_config.json"
        weights_path = self.checkpoint_dir / "model.safetensors"
        stats_path = self.checkpoint_dir / "norm_stats.json"
        for required in (config_path, weights_path, stats_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing required checkpoint file: {required}")

        self.cfg = AlphaBrain2Config.from_file(config_path)
        self.action_type = str(model_cfg.get("action_type") or self.cfg.action_type)
        if self.action_type != self.cfg.action_type:
            raise ValueError(
                f"Requested action_type={self.action_type!r} does not match checkpoint action_type={self.cfg.action_type!r}"
            )
        self.robot_action_dim_info = dict(robot_action_dim_info)
        validate_robot_joint_schema(
            self.robot_action_dim_info,
            action_type=self.action_type,
            expected_dim=self.cfg.native_action_dim,
        )

        vlm_config_dir = self.checkpoint_dir / self.cfg.vlm.config_dir
        if not vlm_config_dir.is_dir():
            raise FileNotFoundError(f"Missing VLM config directory: {vlm_config_dir}")

        raw_device = str(model_cfg.get("device") or "auto").strip()
        if raw_device in ("", "auto"):
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            requested_device = raw_device
        self.device = torch.device(requested_device)
        if self.device.type == "cuda" and self.device.index is None and torch.cuda.is_available():
            self.device = torch.device(f"cuda:{torch.cuda.current_device()}")

        raw_exec_horizon = model_cfg.get("execution_horizon")
        raw_infer_steps = model_cfg.get("num_inference_steps")
        self.execution_horizon = int(self.cfg.execution_horizon if raw_exec_horizon is None else raw_exec_horizon)
        self.num_inference_steps = int(self.cfg.num_inference_steps if raw_infer_steps is None else raw_infer_steps)
        if not (1 <= self.execution_horizon <= self.cfg.action_horizon):
            raise ValueError(
                f"execution_horizon={self.execution_horizon} must lie within [1, {self.cfg.action_horizon}]"
            )
        if self.num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {self.num_inference_steps}")

        attn_impl = model_cfg.get("attn_implementation") or self.cfg.vlm.attn_implementation
        self.normalizer = ARXX5SlotNormalizer(
            stats_path=stats_path,
            action_dim=self.cfg.action_dim,
            clip=self.cfg.clip_normalized,
            robot_action_dim_info=self.robot_action_dim_info,
            action_type=self.action_type,
        )
        self.network = AlphaBrain2Network(self.cfg, vlm_config_dir=vlm_config_dir, attn_implementation=attn_impl)
        self.load_info = self.network.load_safetensors(weights_path)
        self.network.eval().requires_grad_(False).to(self.device)

        obs_cfg = self.cfg.observation
        self.history = RawHistoryBuffer(
            cameras=obs_cfg.cameras,
            num_frames=obs_cfg.history_frames,
            interval_steps=obs_cfg.history_interval_steps,
            include_first_frame=obs_cfg.include_first_frame,
            first_frame_camera=obs_cfg.first_frame_camera,
            first_frame_max_pixels=obs_cfg.effective_first_frame_max_pixels,
            sparse_camera=obs_cfg.sparse_camera,
            sparse_num_frames=obs_cfg.sparse_num_frames,
            sparse_interval_steps=obs_cfg.sparse_interval_steps,
            sparse_max_image_pixels=obs_cfg.sparse_max_image_pixels,
        )
        self._latest_obs: dict[int, dict[str, Any]] = {}
        self._generators: dict[int, torch.Generator] = {}
        raw_seed = model_cfg.get("seed")
        self._seed_base = "0" if raw_seed is None or str(raw_seed).strip() == "" else str(raw_seed).strip()
        self._episode_generation = 0

    def reset(self) -> None:
        """Reset all per-environment history buffers and deterministic noise generators."""
        if self._latest_obs:
            self._episode_generation += 1
        self.history.reset()
        self._latest_obs.clear()
        self._generators.clear()

    def _generator_for(self, env_idx: int) -> torch.Generator:
        gen = self._generators.get(env_idx)
        if gen is None:
            key = f"{self._seed_base}:{self._episode_generation}:{env_idx}"
            seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") % (2**63)
            gen = torch.Generator(device=self.device)
            gen.manual_seed(seed)
            self._generators[env_idx] = gen
        return gen

    def update_obs(self, obs: dict[str, Any], default_env_idx: int = 0) -> None:
        env_idx = int(obs.get("env_idx", default_env_idx))
        frames_by_cam = extract_camera_frames(obs["vision"], self.cfg.observation.cameras)
        self.history.push(env_idx, frames_by_cam)
        self._latest_obs[env_idx] = obs

    def _extract_instruction(self, obs: dict[str, Any]) -> str:
        text = obs.get("instruction")
        if text is None and obs.get("instructions"):
            text = obs["instructions"][0]
        text = "" if text is None else str(text).strip()
        if not text:
            text = "complete the task"
        return self.cfg.prompt_template.replace("{instruction}", text)

    def predict_batch(
        self,
        env_idx_list: list[int],
        *,
        explicit_noise: torch.Tensor | None = None,
    ) -> list[list[dict[str, np.ndarray]]]:
        """Predict an `execution_horizon`-step ARX-X5 joint action chunk for each requested env_idx."""
        if not env_idx_list:
            raise ValueError("env_idx_list must be non-empty")

        obs_cfg = self.cfg.observation
        cameras = obs_cfg.cameras
        max_pixels = obs_cfg.max_image_pixels
        video_fps = obs_cfg.video_fps

        contents: list[list[dict[str, Any]]] = []
        states_np: list[np.ndarray] = []
        valids: list[bool] = []

        for env_idx in env_idx_list:
            if env_idx not in self._latest_obs:
                raise RuntimeError(f"No observation found for env_idx={env_idx}")
            obs = self._latest_obs[env_idx]
            _, first_pil, sparse_pils, clips = self.history.get_observation_bundle(env_idx)
            video_clips_pil = {cam: resize_frames_to_pil(clips[cam], max_pixels) for cam in cameras}
            turn_items = build_observation_turn_items(
                cameras=cameras,
                video_clips_pil=video_clips_pil,
                video_fps=video_fps,
                prompt=self._extract_instruction(obs),
                include_first_frame=obs_cfg.include_first_frame,
                first_frame_pil=first_pil,
                has_sparse=obs_cfg.has_sparse,
                sparse_frames_pil=sparse_pils,
            )
            contents.append(turn_items)

            norm_state, is_valid = self.normalizer.lift_and_normalize_state(obs.get("state"))
            states_np.append(norm_state)
            valids.append(is_valid)

        state_tensor = torch.as_tensor(np.stack(states_np, axis=0), dtype=torch.float32, device=self.device)
        valid_tensor = torch.as_tensor(valids, dtype=torch.bool, device=self.device)
        dim_mask = torch.as_tensor(self.normalizer.action_dim_mask, dtype=torch.bool, device=self.device)
        dim_mask_batch = dim_mask.unsqueeze(0).expand(len(env_idx_list), -1)

        if explicit_noise is None:
            noise_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            shape = (self.cfg.action_horizon, self.cfg.action_dim)
            noise = torch.stack(
                [
                    torch.randn(shape, generator=self._generator_for(env_idx), device=self.device, dtype=noise_dtype)
                    for env_idx in env_idx_list
                ],
                dim=0,
            )
        else:
            noise = explicit_noise

        normalized_chunks = self.network.predict_normalized_actions(
            contents=contents,
            state_80=state_tensor,
            state_valid=valid_tensor,
            action_dim_mask=dim_mask_batch,
            noise=noise,
            num_steps=self.num_inference_steps,
        )
        chunks_np = normalized_chunks.float().cpu().numpy()
        native_chunks = self.normalizer.denormalize_and_lower_actions(chunks_np)

        return [
            unpack_arx_x5_action_chunk(
                native_chunks[batch_i, : self.execution_horizon],
                self.robot_action_dim_info,
                action_type=self.action_type,
            )
            for batch_i in range(len(env_idx_list))
        ]
