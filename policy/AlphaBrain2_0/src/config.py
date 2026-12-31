"""Configuration helpers for AlphaBrain2_0."""
from __future__ import annotations

from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "prompt_template": "{instruction}",
    "vlm": {
        "vocab_size": 153717,
        "attn_implementation": "sdpa",
        "use_fast_image_processor": True,
    },
    "context": {
        "dit_hidden_dim": 1024,
        "layer_map": [36, 36, 36, 36, 36, 36, 36, 36],
        "mask_padding": True,
    },
    "action_model": {
        "action_dim": 80,
        "action_horizon": 50,
        "execution_horizon": 16,
        "repeated_diffusion_steps": 4,
        "num_inference_timesteps": 20,
        "add_pos_embed": True,
        "num_future_tokens": 32,
        "noise_beta_alpha": 1.5,
        "noise_beta_beta": 1.0,
        "noise_s": 0.999,
        "strict_dim_mask": True,
        "num_timestep_buckets": 1000,
        "gripper_slots": [16, 45],
        "gripper_weight": 2.0,
        "frame_flag": {
            "enabled": True,
        },
        "diffusion_model_cfg": {
            "num_layers": 16,
            "attention_head_dim": 64,
            "interleave_self_attention": True,
            "dropout": 0.2,
            "final_dropout": True,
            "norm_type": "ada_norm",
            "positional_embeddings": None,
        },
    },
    "state": {
        "state_dim": 80,
        "state_dropout": 0.15,
    },
}
