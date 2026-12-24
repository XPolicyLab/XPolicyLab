"""Checkpoint metadata translation for GigaBrain-0.8-WAM."""

import json
from pathlib import Path
import re

import yaml


def deployment_dataloader(data, dataset=None):
    """Select an explicit embodiment from a mixture checkpoint's metadata."""
    if dataset is None:
        if data.get("type") == "mixture":
            raise ValueError("Mixture checkpoints require an explicit checkpoint_dataset, e.g. 'sim'")
        return data
    selected = data.get("datasets", {}).get(dataset)
    if not isinstance(selected, dict):
        raise ValueError(f"Checkpoint has no dataset branch {dataset!r}")
    root_stats = data.get("normalization_stats_path")
    selected_stats = selected.get("normalization_stats_path", root_stats)
    if root_stats and selected_stats != root_stats:
        raise ValueError("Selected dataset uses different statistics from the checkpoint's exported normalization contract")
    result = {**data, **selected}
    result.pop("datasets", None)
    result.pop("weight_strategy", None)
    return result


def feature_config(model, data):
    """Model options for multi-view layout/packing, grouped action tokens and history readers.

    Returns no keys for checkpoints that use none of them, so their model config is unchanged.
    """
    from .gwp_views import CANVAS, LSHAPE, PER_VIEW, SEQUENCES, STITCHED, num_views, view_slots
    result = {}
    action = model["action_backbone"]
    if action.get("ffn_moe") or action.get("ffn_scale"):
        raise ValueError("Action FFN mixture-of-experts checkpoints are not supported")
    layout = data.get("view_layout") or LSHAPE
    encode = data.get("view_encode") or STITCHED
    packing = data.get("view_packing") or CANVAS
    if (layout, encode, packing) != (LSHAPE, STITCHED, CANVAS):
        if not data.get("multiview", False):
            raise ValueError("view_layout/view_encode/view_packing require a multi-view checkpoint")
        view_slots(int(data["height"]), int(data["width"]), layout)  # Validates the canvas size.
        if packing == SEQUENCES and encode != PER_VIEW:
            raise ValueError("view_packing=sequences requires view_encode=per_view")
        result.update(view_layout=layout, view_encode=encode, view_packing=packing,
                      num_views=num_views(layout, int(data["height"]), int(data["width"]))
                      if packing == SEQUENCES else 0)
    tokenization = action.get("tokenization")
    if tokenization and tokenization.get("mode", "single") != "single":
        result["action_tokenization"] = {"mode": tokenization["mode"],
                                         "groups": {k: list(v) for k, v in tokenization.get("groups", {}).items()}}
    history = model["architecture"].get("dynamic_history")
    if history and history.get("enabled", False):
        result["dynamic_history"] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in history.items()}
    return result


def read_checkpoint(directory, checkpoint_name=None, *, dataset=None):
    directory = Path(directory).expanduser().resolve()
    with (directory / "config.yaml").open() as stream:
        saved = yaml.safe_load(stream)
    model = saved["model"]
    arch = model["architecture"]
    backbone = model["video_backbone"]
    if (arch.get("framework"), arch.get("variant"), backbone.get("name")) != (
        "dual_system", "joint_self_attn", "wan22_ti2v_5b",
    ):
        raise ValueError("GigaBrain-0.8-WAM requires a Wan2.2 joint-self-attention checkpoint")
    if arch.get("action_dim") != 80 or arch.get("state_dim") != 80 or not arch.get("use_proprioception"):
        raise ValueError("The model requires 80-slot actions and proprioception")
    if arch.get("video_attention_mask_mode", "first_frame_causal") != "first_frame_causal":
        raise ValueError("The checkpoint must use a causal clean video prefix")
    if arch.get("bridge_layers") is not None or arch.get("bridge_interval", 1) != 1:
        raise ValueError("The model couples both streams at every layer")

    # Consume numerical metadata; serialized Python class paths are never imported.
    specs = {entry["attr"]: entry.get("extra_kwargs", {}) for entry in backbone["components"]}
    if not {"dit", "vae", "text_encoder"} <= specs.keys():
        raise ValueError("Checkpoint must include DiT, VAE and text encoder components")
    video = specs["dit"]
    if video.get("has_image_input", False) or not video.get("seperated_timestep", False):
        raise ValueError("Unsupported video conditioning layout")
    defaults = Path(__file__).resolve().parents[3] / "configs/model_defaults.json"
    config = json.loads(defaults.read_text())
    config.update(
        patch_size=video["patch_size"], num_layers=video["num_layers"],
        num_attention_heads=video["num_heads"], attention_head_dim=video["dim"] // video["num_heads"],
        in_channels=video["in_dim"], out_channels=video["out_dim"], ffn_dim=video["ffn_dim"],
        text_dim=video["text_dim"], freq_dim=video["freq_dim"], eps=video["eps"],
        action_expert_dim=model["action_backbone"]["dim"],
        action_ffn_dim=model["action_backbone"]["ffn_dim"],
        attention_mask_mode=arch["attention_mask_mode"],
    )
    if config["attention_mask_mode"] not in ("mutual", "action_sees_video", "video_sees_action", "isolated"):
        raise ValueError("Unsupported cross-modal attention mode")
    if (config["in_channels"], config["out_channels"], config["patch_size"]) != (48, 48, [1, 2, 2]):
        raise ValueError("The existing Wan2.2 VAE requires 48 channels and [1,2,2] patches")

    data = deployment_dataloader(saved.get("dataloader", {}), dataset)
    saved["dataloader"] = data
    if "num_frames" not in data:
        raise ValueError("A task checkpoint with an explicit robot observation/action contract is required")
    config.update(feature_config(model, data))
    if checkpoint_name is None:
        weights = None
        for name in ("diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors"):
            if (directory / name).is_file():
                weights = directory / name
                break
        if weights is None:
            candidates = []
            for path in directory.glob("checkpoint_step_*.safetensors"):
                match = re.fullmatch(r"checkpoint_step_(\d+)\.safetensors", path.name)
                if match and path.is_file():
                    candidates.append((int(match[1]), path))
            if not candidates:
                raise FileNotFoundError(f"No diffusion_pytorch_model weights in {directory}")
            weights = max(candidates)[1]
    else:
        weights = directory / checkpoint_name
        if not weights.is_file():
            raise FileNotFoundError(weights)
    tokenizer = directory / backbone["tokenizer"]["subdir"]
    if not tokenizer.is_dir():
        raise FileNotFoundError(tokenizer)
    return directory, weights, tokenizer, config, saved
