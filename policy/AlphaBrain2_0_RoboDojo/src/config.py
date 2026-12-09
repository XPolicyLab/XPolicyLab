"""Configuration schema for AlphaBrain 2.0 inference and RoboDojo training."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _filter_dataclass_kwargs(dc_type: type, raw: dict[str, Any]) -> dict[str, Any]:
    allowed = {f.name for f in dataclasses.fields(dc_type)}
    return {k: v for k, v in raw.items() if k in allowed}


@dataclass(frozen=True)
class VLMConfig:
    family: str = "qwen3_vl"
    config_dir: str = "vlm_config"
    attn_implementation: str = "auto"
    use_fast_image_processor: bool = True
    vocab_size: int = 153717


@dataclass(frozen=True)
class ProjectorConfig:
    dit_hidden_dim: int = 1024
    layer_map: tuple[int, ...] = (36, 36, 36, 36, 36, 36, 36, 36)
    mask_padding: bool = True


@dataclass(frozen=True)
class ActionExpertConfig:
    num_layers: int = 16
    attention_head_dim: int = 64
    interleave_self_attention: bool = True
    num_target_vision_tokens: int = 32
    add_pos_embed: bool = True
    max_seq_len: int = 1024
    norm_type: str = "ada_norm"
    positional_embeddings: str | None = None
    dropout: float = 0.2
    final_dropout: bool = True
    attention_bias: bool = True
    activation_fn: str = "gelu-approximate"
    norm_elementwise_affine: bool = False
    norm_eps: float = 1e-5
    state_hidden_dim: int = 1024
    decoder_hidden_dim: int = 1024
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    noise_tau: str = "gr00t"


@dataclass(frozen=True)
class ObservationConfig:
    cameras: tuple[str, ...] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    max_image_pixels: int = 65537
    history_frames: int = 4
    history_interval_steps: int = 2
    control_hz: float = 25.0
    include_first_frame: bool = True
    first_frame_camera: str = "cam_high"
    first_frame_max_pixels: int | None = None
    sparse_camera: str | None = "cam_high"
    sparse_num_frames: int = 16
    sparse_interval_steps: int = 25
    sparse_max_image_pixels: int = 16385

    @property
    def video_fps(self) -> float:
        return float(self.control_hz) / float(self.history_interval_steps)

    @property
    def effective_first_frame_max_pixels(self) -> int:
        return int(self.first_frame_max_pixels if self.first_frame_max_pixels is not None else self.max_image_pixels)

    @property
    def has_sparse(self) -> bool:
        return int(self.sparse_num_frames) > 0 and self.sparse_camera is not None


@dataclass(frozen=True)
class AlphaBrain2Config:
    model_name: str = "AlphaBrain 2.0"
    embodiment: str = "arx_x5"
    action_type: str = "joint"
    action_dim: int = 80
    native_action_dim: int = 14
    state_dim: int = 80
    action_horizon: int = 50
    execution_horizon: int = 16
    num_inference_steps: int = 10
    num_timestep_buckets: int = 1000
    strict_dim_mask: bool = True
    clip_normalized: bool = False
    prompt_template: str = "{instruction}"
    vlm: VLMConfig = field(default_factory=VLMConfig)
    projector: ProjectorConfig = field(default_factory=ProjectorConfig)
    action_expert: ActionExpertConfig = field(default_factory=ActionExpertConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AlphaBrain2Config":
        vlm_raw = _filter_dataclass_kwargs(VLMConfig, dict(raw.get("vlm") or {}))
        proj_raw = _filter_dataclass_kwargs(ProjectorConfig, dict(raw.get("projector") or {}))
        if "layer_map" in proj_raw:
            proj_raw["layer_map"] = tuple(int(x) for x in proj_raw["layer_map"])
        expert_raw = _filter_dataclass_kwargs(ActionExpertConfig, dict(raw.get("action_expert") or {}))
        obs_raw = _filter_dataclass_kwargs(ObservationConfig, dict(raw.get("observation") or {}))
        if "cameras" in obs_raw:
            obs_raw["cameras"] = tuple(str(c).removeprefix("observation.images.") for c in obs_raw["cameras"])
        if "first_frame_camera" in obs_raw and obs_raw["first_frame_camera"] is not None:
            obs_raw["first_frame_camera"] = str(obs_raw["first_frame_camera"]).removeprefix("observation.images.")
        if "sparse_camera" in obs_raw and obs_raw["sparse_camera"] is not None:
            obs_raw["sparse_camera"] = str(obs_raw["sparse_camera"]).removeprefix("observation.images.")

        return cls(
            model_name=str(raw.get("model_name", "AlphaBrain 2.0")),
            embodiment=str(raw.get("embodiment", "arx_x5")),
            action_type=str(raw.get("action_type", "joint")),
            action_dim=int(raw.get("action_dim", 80)),
            native_action_dim=int(raw.get("native_action_dim", 14)),
            state_dim=int(raw.get("state_dim", 80)),
            action_horizon=int(raw.get("action_horizon", 50)),
            execution_horizon=int(raw.get("execution_horizon", 16)),
            num_inference_steps=int(raw.get("num_inference_steps", 10)),
            num_timestep_buckets=int(raw.get("num_timestep_buckets", 1000)),
            strict_dim_mask=bool(raw.get("strict_dim_mask", True)),
            clip_normalized=bool(raw.get("clip_normalized", False)),
            prompt_template=str(raw.get("prompt_template", "{instruction}")),
            vlm=VLMConfig(**vlm_raw),
            projector=ProjectorConfig(**proj_raw),
            action_expert=ActionExpertConfig(**expert_raw),
            observation=ObservationConfig(**obs_raw),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "AlphaBrain2Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def to_inference_dict(self) -> dict[str, Any]:
        """Serialize configuration in the self-contained model_config.json schema."""
        return {
            "model_name": self.model_name,
            "embodiment": self.embodiment,
            "action_type": self.action_type,
            "action_dim": self.action_dim,
            "native_action_dim": self.native_action_dim,
            "state_dim": self.state_dim,
            "action_horizon": self.action_horizon,
            "execution_horizon": self.execution_horizon,
            "num_inference_steps": self.num_inference_steps,
            "num_timestep_buckets": self.num_timestep_buckets,
            "strict_dim_mask": self.strict_dim_mask,
            "clip_normalized": self.clip_normalized,
            "prompt_template": self.prompt_template,
            "vlm": {
                "family": self.vlm.family,
                "config_dir": self.vlm.config_dir,
                "attn_implementation": self.vlm.attn_implementation,
                "use_fast_image_processor": self.vlm.use_fast_image_processor,
                "vocab_size": self.vlm.vocab_size,
            },
            "projector": {
                "dit_hidden_dim": self.projector.dit_hidden_dim,
                "layer_map": list(self.projector.layer_map),
                "mask_padding": self.projector.mask_padding,
            },
            "action_expert": {
                "num_layers": self.action_expert.num_layers,
                "attention_head_dim": self.action_expert.attention_head_dim,
                "interleave_self_attention": self.action_expert.interleave_self_attention,
                "num_target_vision_tokens": self.action_expert.num_target_vision_tokens,
                "add_pos_embed": self.action_expert.add_pos_embed,
                "max_seq_len": self.action_expert.max_seq_len,
                "norm_type": self.action_expert.norm_type,
                "positional_embeddings": self.action_expert.positional_embeddings,
                "dropout": self.action_expert.dropout,
                "final_dropout": self.action_expert.final_dropout,
                "attention_bias": self.action_expert.attention_bias,
                "activation_fn": self.action_expert.activation_fn,
                "norm_elementwise_affine": self.action_expert.norm_elementwise_affine,
                "norm_eps": self.action_expert.norm_eps,
                "state_hidden_dim": self.action_expert.state_hidden_dim,
                "decoder_hidden_dim": self.action_expert.decoder_hidden_dim,
            },
            "observation": {
                "cameras": list(self.observation.cameras),
                "max_image_pixels": self.observation.max_image_pixels,
                "history_frames": self.observation.history_frames,
                "history_interval_steps": self.observation.history_interval_steps,
                "control_hz": self.observation.control_hz,
                "include_first_frame": self.observation.include_first_frame,
                "first_frame_camera": self.observation.first_frame_camera,
                "first_frame_max_pixels": self.observation.first_frame_max_pixels,
                "sparse_camera": self.observation.sparse_camera,
                "sparse_num_frames": self.observation.sparse_num_frames,
                "sparse_interval_steps": self.observation.sparse_interval_steps,
                "sparse_max_image_pixels": self.observation.sparse_max_image_pixels,
            },
        }
