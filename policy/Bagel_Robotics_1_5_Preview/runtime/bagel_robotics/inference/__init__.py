"""Production inference, CUDA-graphed `fast_exact` engine, and RoboDojo / XPolicyLab server adapter."""
from __future__ import annotations

from bagel_robotics.inference.download import download_and_verify_assets
from bagel_robotics.inference.server import (
    FIXED_SETTINGS,
    MANIFEST,
    Model,
    configure_backend,
    eval_one_episode,
    file_digest,
    load_manifest,
    prepare_model_config,
    validate_settings,
    verify_bundle,
    verify_wan,
)
from bagel_robotics.inference.temporal_ensemble import TemporalEnsemble

try:
    from bagel_robotics.inference.fast_exact import (
        FastExactGraphEngine,
        PromptLRUCache,
        compose_tshape_batch_cpu,
        cpu_bf16_normalized_to_uint8,
        cpu_bf16_normalized_to_uint8_batch,
        encode_vae_9frames_cached,
        fast_exact_enabled,
        fast_inference_context,
        is_history_step_reachable,
    )
    from bagel_robotics.inference.policy import (
        DEFAULT_PROMPT,
        RoboDojoPolicy,
        compose_camera_condition,
        get_model,
    )
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] not in {"torch", "torchvision", "einops", "omegaconf", "hydra"}:
        raise

__all__ = [
    "DEFAULT_PROMPT",
    "FIXED_SETTINGS",
    "FastExactGraphEngine",
    "MANIFEST",
    "Model",
    "PromptLRUCache",
    "RoboDojoPolicy",
    "TemporalEnsemble",
    "compose_camera_condition",
    "compose_tshape_batch_cpu",
    "configure_backend",
    "cpu_bf16_normalized_to_uint8",
    "cpu_bf16_normalized_to_uint8_batch",
    "download_and_verify_assets",
    "encode_vae_9frames_cached",
    "eval_one_episode",
    "fast_exact_enabled",
    "fast_inference_context",
    "file_digest",
    "get_model",
    "is_history_step_reachable",
    "load_manifest",
    "prepare_model_config",
    "validate_settings",
    "verify_bundle",
    "verify_wan",
]
