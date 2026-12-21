"""Build and load portable WAX inference artifacts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

from wax.eval.inference_artifact_manifest import (
    load_artifact_manifest,
    resolve_artifact_asset_dir,
)
from wax.model.framework.base_framework import build_framework
from wax.model.modules.mot_model.wax_memory_policy import validate_wax_memory_mode

def _resolve_wax_devices(device: str) -> tuple[torch.device, torch.device]:
    device_names = [name.strip() for name in device.split(",")]
    if not all(device_names) or len(device_names) > 2:
        raise ValueError("WAX device must be one device or a comma-separated pair")
    if device_names == ["cuda"] and torch.cuda.device_count() >= 2:
        device_names = ["cuda:0", "cuda:1"]

    devices = tuple(torch.device(name) for name in device_names)
    if len(devices) == 1:
        return devices[0], devices[0]
    if any(item.type != "cuda" or item.index is None for item in devices):
        raise ValueError("Multi-device WAX inference requires two explicit CUDA devices")
    if devices[0] == devices[1]:
        raise ValueError("Multi-device WAX inference requires two distinct CUDA devices")
    return devices


def _validate_cuda_devices(
    devices: tuple[torch.device, torch.device],
    manifest: dict[str, Any],
) -> None:
    cuda_devices = {device for device in devices if device.type == "cuda"}
    if not cuda_devices:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("WAX CUDA inference requested, but CUDA is unavailable")
    device_count = torch.cuda.device_count()
    for device in cuda_devices:
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= device_count:
            raise ValueError(f"CUDA device index {index} is unavailable; visible device count is {device_count}")

    if devices[0] != devices[1]:
        return
    total_numel = int(manifest["model"]["state_dict"]["total_numel"])
    weight_bytes = total_numel * torch.tensor([], dtype=torch.bfloat16).element_size()
    index = torch.cuda.current_device() if devices[0].index is None else devices[0].index
    total_memory = torch.cuda.get_device_properties(index).total_memory
    if weight_bytes >= total_memory:
        required_gib = weight_bytes / 2**30
        available_gib = total_memory / 2**30
        raise RuntimeError(
            "WAX weights cannot fit on the selected CUDA device "
            f"({required_gib:.1f} GiB weights, {available_gib:.1f} GiB total); "
            "expose two GPUs and use device='cuda' or 'cuda:0,cuda:1'"
        )


def _materialize_runtime_tensors(model: Any) -> None:
    backbone = getattr(model, "backbone", None)
    video_dit = getattr(backbone, "video_dit", None)
    action_model = getattr(model, "action_model", None)
    if video_dit is None or action_model is None:
        return

    from wax.model.modules.mot_model.dit import (
        precompute_freqs_cis,
        precompute_freqs_cis_3d,
    )

    if any(value.is_meta for value in video_dit.freqs):
        video_dit.freqs = precompute_freqs_cis_3d(video_dit.attn_head_dim)
    if action_model.freqs.is_meta:
        action_model.freqs = precompute_freqs_cis(
            action_model.attn_head_dim,
            end=1024,
        )


def _preserve_causal_vae_cache(vae: torch.nn.Module) -> None:
    """Keep Wan's mutable temporal-cache lists intact on its fixed device.

    Accelerate's recursive input hooks copy list arguments, including feat_idx
    and feat_cache. Wan updates these in place across encoder/decoder chunks;
    copying them corrupts multi-frame encoding. The VAE is already placed on
    the main device, and its adapter moves RGB/latent inputs there explicitly.
    """
    from accelerate.hooks import remove_hook_from_module

    remove_hook_from_module(vae, recurse=True)


def load_wax_inference_model(
    artifact_dir: Path,
    device: str,
    *,
    expected_model_setting: str = "WAX",
) -> tuple[Any, dict[str, Any], dict[str, Path]]:
    """Validate an artifact, strictly restore WAX, and enter eval mode."""

    manifest, files = load_artifact_manifest(artifact_dir)
    if manifest["model_setting"].get("name") != expected_model_setting:
        raise ValueError(f"This loader requires a {expected_model_setting} model setting artifact.")
    if manifest["model"].get("framework") != "WAX":
        raise ValueError("Expected a WAX checkpoint")
    devices = _resolve_wax_devices(device)
    _validate_cuda_devices(devices, manifest)

    config = OmegaConf.load(files["resolved_config"])
    if str(config.framework.name) != "WAX":
        raise ValueError("Expected framework.name=WAX")
    validate_wax_memory_mode(str(config.framework.variant), config.framework.get("mot", {}).get("interaction"))
    if manifest["model"].get("variant") != str(config.framework.variant):
        raise ValueError("WAX manifest/config mode mismatch")
    assets = str(resolve_artifact_asset_dir(manifest, artifact_dir))
    config.framework.world_model.pretrained_path = assets
    config.framework.world_model.diffusers_pretrained_path = assets
    logging.info("Constructing WAX architecture from artifact configuration")
    model = build_framework(config)
    logging.info("Restoring WAX parameters from safetensors")
    state_dict = load_file(str(files["model_weights"]), device="cpu")
    # The exporter stores one physical copy for Wan's tied text-encoder
    # weights because safetensors rejects duplicate storage.  Restore the
    # missing alias before strict loading when reading such an artifact.
    tied_aliases = {
        "backbone.text_encoder._encoder.shared.weight": "backbone.text_encoder._encoder.encoder.embed_tokens.weight",
    }
    for alias, source_name in tied_aliases.items():
        if alias not in state_dict and source_name in state_dict:
            state_dict[alias] = state_dict[source_name]
    model.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict
    _materialize_runtime_tensors(model)
    remaining_meta = [name for name, value in (*model.named_parameters(), *model.named_buffers()) if value.is_meta]
    if remaining_meta:
        raise RuntimeError(f"Inference restore left meta tensors unmaterialized: {remaining_meta[:8]}.")

    main_device, auxiliary_device = devices
    logging.info("Assigning WAX inference modules to %s and %s", main_device, auxiliary_device)
    target_dtype = torch.bfloat16 if main_device.type == "cuda" else torch.float32
    if main_device == auxiliary_device:
        model.to(device=main_device, dtype=target_dtype)
    else:
        from accelerate import dispatch_model

        model.to(dtype=target_dtype)
        device_map = {
            "backbone.vae": main_device,
            "backbone.video_dit": main_device,
            "backbone.text_encoder": auxiliary_device,
            "action_model": main_device,
            "proprio_encoder": main_device,
        }
        dispatch_model(
            model,
            device_map=device_map,
            main_device=main_device,
        )
        _preserve_causal_vae_cache(model.backbone.vae)
    model.eval()
    return model, manifest, files
