"""Read exported Video/Action parameters for fresh joint fine-tuning."""
import hashlib
from pathlib import Path

import torch

from .checkpoint_compat import action_config, GROUNDING_FORMAT, JOINT_FORMAT, require_format


def read_release_checkpoint(path, *, payload=None, action_grounding_checkpoint_override=None):
    """Return both mmap payloads; never restore the release's training step."""
    path = Path(path).resolve()
    if payload is None:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict):
        raise ValueError("Expected an exported action checkpoint dictionary")
    action_config(payload)  # Validate the exported format, requiring the canonical schema.
    step = payload.get("step")
    if type(step) is not int or step < 0:
        raise ValueError("Exported checkpoint requires a nonnegative integer step")
    for key in ("action_expert", "proprio_encoder"):
        if not isinstance(payload.get(key), dict) or not payload[key]:
            raise ValueError(f"Exported checkpoint is missing {key}")
    reference = payload.get("action_grounding_checkpoint", {}).get("path")
    if not action_grounding_checkpoint_override and (not isinstance(reference, str) or not reference):
        raise ValueError("Exported action checkpoint requires action_grounding_checkpoint.path")
    video_path = Path(action_grounding_checkpoint_override or reference)
    if not video_path.is_absolute():
        video_path = path.parent / video_path
    video_path = video_path.resolve()
    video = torch.load(video_path, map_location="cpu", weights_only=True, mmap=True)
    if (not isinstance(video, dict) or video.get("format") != GROUNDING_FORMAT
            or type(video.get("step")) is not int or video["step"] != step
            or not isinstance(video.get("action_grounding"), dict) or not video["action_grounding"]):
        raise ValueError("Video/Action checkpoint step or format mismatch")
    return payload, video, video_path


def validate_module_state(module, state, name):
    """Check every key/shape before copying any of the released parameters."""
    expected = module.state_dict()
    missing, unexpected = set(expected) - set(state), set(state) - set(expected)
    if missing or unexpected:
        raise ValueError(f"{name} checkpoint keys mismatch: missing={sorted(missing)[:8]}, "
                         f"unexpected={sorted(unexpected)[:8]}")
    for key, target in expected.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape:
            raise ValueError(f"{name} checkpoint shape mismatch: {key}, expected {tuple(target.shape)}")


def validate_parameter_initialization(cfg):
    """Check release artifacts/architecture on CPU before model initialization."""
    checkpoint = cfg.get("resume_ckpt")
    if cfg.get("resume") and checkpoint:
        raise ValueError("resume and resume_ckpt are mutually exclusive; clear resume_ckpt for full-state recovery")
    if cfg.model.get("skip_expert_load_from_pretrain", False) and not (checkpoint or cfg.get("resume")):
        raise ValueError("Skipping pretrained weights requires resume_ckpt or a full-state resume")
    if not checkpoint:
        return None
    path = Path(checkpoint).resolve()
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(payload, dict) and "mot" in payload:
        require_format(payload, JOINT_FORMAT)
        return dict(format="full_training_checkpoint", checkpoint=str(path), source_step=payload.get("step"),
                    initial_global_step=0, optimizer_state="fresh")
    if not cfg.get("resume_ckpt_load_grounding", True):
        raise ValueError("Joint release initialization must load both Video and Action parameters")
    action, video, video_path = read_release_checkpoint(path, payload=payload)
    from .robodojo import validate_bundle
    from .models.wan21_14b.action_dit import ActionDiT
    from .models.wan21_14b.wan_video_dit import WanVideoDiT
    from omegaconf import OmegaConf

    manifest = validate_bundle(path.parent, action["step"])
    # The existing initializer paths describe the same pair for launch/preflight logs.
    if (Path(cfg.model.action_grounding_checkpoint_path).resolve() != video_path
            or Path(cfg.model.action_expert_pretrained_path).resolve() != path):
        raise ValueError("Published resume_ckpt must match paths.action_grounding_init and paths.action_expert_init")
    if not cfg.model.get("skip_expert_load_from_pretrain", False):
        raise ValueError("Published resume_ckpt requires model.skip_expert_load_from_pretrain=true")
    stats = path.parent / "dataset_stats.json"
    current_stats = Path(cfg.data.train.pretrained_norm_stats)
    if hashlib.sha256(stats.read_bytes()).digest() != hashlib.sha256(current_stats.read_bytes()).digest():
        raise ValueError("Release normalization differs from the configured training statistics")
    # Meta modules check all tensors without allocating the full 18B-parameter model.
    with torch.device("meta"):
        video_model = WanVideoDiT(**OmegaConf.to_container(cfg.model.action_grounding_dit_config, resolve=True))
        action_model = ActionDiT(**OmegaConf.to_container(cfg.model.action_expert_dit_config, resolve=True))
        proprio = torch.nn.Linear(int(cfg.model.proprio_dim), int(cfg.model.action_grounding_dit_config.text_dim))
    groups = ((video_model, video["action_grounding"], "action_grounding"),
              (action_model, action["action_expert"], "action_expert"),
              (proprio, action["proprio_encoder"], "proprio_encoder"))
    for module, state, name in groups:
        validate_module_state(module, state, name)
    return dict(format=manifest["format"], checkpoint=str(path), action_grounding_checkpoint=str(video_path),
                source_step=action["step"], initial_global_step=0, optimizer_state="fresh",
                normalization_matches=True,
                tensor_counts={name: len(state) for _, state, name in groups})
