"""Compact 12.47B Wan2.1 + ActionDiT checkpoint loader and Hydra target compatibility."""
from __future__ import annotations

from dataclasses import dataclass
import glob
import inspect
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from omegaconf import DictConfig, OmegaConf
from safetensors import safe_open
import torch
from torch import nn

from bagel_robotics.model.clip import WanImageEncoderCLIP
from bagel_robotics.model.text_encoder import HuggingfaceTokenizer, WanTextEncoder
from bagel_robotics.model.vae import WanVideoVAE
from bagel_robotics.model.video_dit import (
    I2VCrossAttention,
    WanVideoDiT,
    precompute_freqs_cis_3d,
)

logger = logging.getLogger(__name__)
SKIPPED_PRETRAIN_SENTINEL = "SKIPPED_PRETRAIN"

ACTION_FORMAT = "vpp2_wan21_action_v1"
ACCEPTED_ACTION_FORMATS = {ACTION_FORMAT, "fastwam_wan21_action_v1"}
NAMESPACE_ALIASES = ("fastwam.", "robodojo_joint2b.", "bagel_cp1000.")
TARGET_PARTS = {
    "fastwam": "vpp2",
    "FastWAM": "VPP2",
    "fastwam_processor": "vpp2_processor",
    "FastWAMProcessor": "VPP2Processor",
    "create_fastwam_wan21_14b": "create_vpp2_wan21_14b",
}

# Older checkpoints may contain either the original paths or previously remapped paths.
HYDRA_TARGET_REWRITES = {
    "vpp2.runtime.create_vpp2_wan21_14b": "bagel_robotics.model.loader.create_world_action_model",
    "bagel_robotics.models.runtime.create_vpp2_wan21_14b": "bagel_robotics.model.loader.create_world_action_model",
    "bagel_robotics.inference.runtime.create_vpp2_wan21_14b": "bagel_robotics.model.loader.create_world_action_model",
    "bagel_robotics.model.create_vpp2_wan21_14b": "bagel_robotics.model.loader.create_world_action_model",
    "bagel_robotics.model.loader.create_vpp2_wan21_14b": "bagel_robotics.model.loader.create_world_action_model",
    "bagel_robotics.model.VPP2": "bagel_robotics.model.world_action_model.WorldActionModel",
    "bagel_robotics.model.world_action_model.VPP2": "bagel_robotics.model.world_action_model.WorldActionModel",
    "vpp2.datasets.lerobot.processors.vpp2_processor.VPP2Processor": "bagel_robotics.data.normalizer.BagelProcessor",
    "bagel_robotics.inference.datasets.lerobot.processors.vpp2_processor.VPP2Processor": "bagel_robotics.data.normalizer.BagelProcessor",
    "bagel_robotics.data.normalizer.VPP2Processor": "bagel_robotics.data.normalizer.BagelProcessor",
    "vpp2.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign": "bagel_robotics.data.normalizer.ConcatLeftAlign",
    "bagel_robotics.inference.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign": "bagel_robotics.data.normalizer.ConcatLeftAlign",
    "vpp2.datasets.lerobot.transforms.image.ToTensor": "bagel_robotics.data.normalizer.ToTensor",
    "bagel_robotics.inference.datasets.lerobot.transforms.image.ToTensor": "bagel_robotics.data.normalizer.ToTensor",
}


def canonicalize_config(value: Any) -> Any:
    """Normalize serialized Hydra `_target_` strings into `bagel_robotics.{model,data}`."""
    if isinstance(value, list):
        return [canonicalize_config(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: canonicalize_config(item) for key, item in value.items()}
    target = result.get("_target_")
    if isinstance(target, str):
        for prefix in NAMESPACE_ALIASES:
            if target.startswith(prefix):
                target = "vpp2." + target[len(prefix) :]
                break
        if target.startswith("vpp2."):
            target = ".".join(TARGET_PARTS.get(part, part) for part in target.split("."))
        result["_target_"] = HYDRA_TARGET_REWRITES.get(target, target)
    return result


def action_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract and canonicalize `resolved_config` from an exported `action.pt` payload."""
    if payload.get("format") not in ACCEPTED_ACTION_FORMATS:
        raise ValueError(f"Unsupported action checkpoint format: {payload.get('format')!r}")
    return canonicalize_config(payload["resolved_config"])


def _loader_env(name: str, default: str) -> str:
    """Prefer Bagel overrides while honoring existing deployment settings."""
    return os.environ.get(f"BAGEL_{name}", os.environ.get(f"VPP2_{name}", default))


def load_state_dict(file_path: str | list[str], torch_dtype: torch.dtype | None = None, device: str = "cpu") -> dict[str, torch.Tensor]:
    if isinstance(file_path, list):
        merged: dict[str, torch.Tensor] = {}
        for fp in file_path:
            merged.update(load_state_dict(fp, torch_dtype=torch_dtype, device=device))
        return merged
    if str(file_path).endswith(".safetensors"):
        sd: dict[str, torch.Tensor] = {}
        with safe_open(file_path, framework="pt", device=str(device)) as f:
            for key in f.keys():
                val = f.get_tensor(key)
                if torch_dtype is not None:
                    val = val.to(torch_dtype)
                sd[key] = val
        return sd

    mmap_env = _loader_env("TORCH_LOAD_MMAP", "").strip().lower()
    mmap = mmap_env in {"1", "true", "yes", "on"}
    try:
        state_dict = torch.load(file_path, map_location=device, weights_only=True, mmap=mmap)
    except RuntimeError:
        if mmap_env:
            raise
        state_dict = torch.load(file_path, map_location=device, weights_only=True)
    if isinstance(state_dict, dict) and len(state_dict) == 1:
        for wrapper_key in ("state_dict", "module", "model_state"):
            if wrapper_key in state_dict and isinstance(state_dict[wrapper_key], dict):
                state_dict = state_dict[wrapper_key]
                break
    if torch_dtype is not None:
        for key in state_dict:
            if isinstance(state_dict[key], torch.Tensor):
                state_dict[key] = state_dict[key].to(torch_dtype)
    return state_dict


def build_compact_video(spec: dict[str, Any], device: str = "cpu") -> WanVideoDiT:
    """Construct the heterogeneous 12.47B compact WanVideoDiT architecture from `compact_architecture.json`."""
    if spec.get("schema") != "vpp2-compact-channels-v1":
        raise ValueError(f"Unknown compact channel architecture schema: {spec.get('schema')!r}")
    g = spec["geometry"]
    selection = spec["selection"]
    h = len(selection["hidden_indices"])

    def _valid(ids: list[int], maximum: int) -> bool:
        return (
            ids == sorted(set(ids))
            and len(ids) > 0
            and all(type(i) is int and 0 <= i < maximum for i in ids)
        )

    if not _valid(selection["hidden_indices"], g["hidden"]):
        raise ValueError("Invalid hidden coordinate identities in compact_architecture.json")
    for key, total in (("ffn_indices", g["ffn"]), ("cross_head_indices", g["heads"])):
        if len(selection[key]) != g["layers"] or any(not _valid(x, total) for x in selection[key]):
            raise ValueError(f"Invalid per-layer {key} in compact_architecture.json")
        if selection[key][-1] != list(range(total)):
            raise ValueError("Terminal layer internals must remain complete")

    kwargs = dict(spec["model_kwargs"])
    kwargs.update(
        dim=h,
        hidden_dim=h,
        ffn_dim=g["ffn"],
        num_layers=g["layers"],
        num_heads=g["heads"],
        attn_head_dim=g["head_dim"],
    )
    with torch.device(device):
        model = WanVideoDiT(**kwargs)
        for i, block in enumerate(model.blocks):
            f_dim = len(selection["ffn_indices"][i])
            heads = len(selection["cross_head_indices"][i])
            block.ffn[0] = nn.Linear(h, f_dim)
            block.ffn[2] = nn.Linear(f_dim, h)
            block.ffn_dim = f_dim
            block.cross_attn = I2VCrossAttention(h, g["head_dim"], heads, block.cross_attn.norm_q.eps, True)
    model.freqs = precompute_freqs_cis_3d(g["head_dim"])
    actual_params = sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters())
    if actual_params != int(spec["parameters"]):
        raise ValueError(f"Compact video parameter count mismatch: {actual_params} != {spec['parameters']}")
    return model


@dataclass
class LoadedWanComponents:
    dit: WanVideoDiT
    vae: WanVideoVAE
    text_encoder: WanTextEncoder | None
    tokenizer: HuggingfaceTokenizer | None
    clip_encoder: WanImageEncoderCLIP | None
    dit_path: str
    vae_path: str
    text_encoder_path: str | None
    tokenizer_path: str | None
    clip_encoder_path: str | None


def convert_vae_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if "model_state" in state_dict:
        state_dict = state_dict["model_state"]
    if any(k.startswith("model.") for k in state_dict):
        return state_dict
    return {f"model.{k}": v for k, v in state_dict.items()}


def load_state_dict_assign(
    model: torch.nn.Module, state_dict: dict[str, torch.Tensor], strict: bool = True
):
    use_assign = _loader_env("LOAD_ASSIGN", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    # Copying into meta tensors leaves them without storage. They require assignment.
    has_meta = any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers())
    if has_meta or (use_assign and "assign" in inspect.signature(model.load_state_dict).parameters):
        return model.load_state_dict(state_dict, strict=strict, assign=True)
    return model.load_state_dict(state_dict, strict=strict)


def _load_state_into_model(
    model: torch.nn.Module, path: str | list[str], torch_dtype: torch.dtype, strict: bool = True
):
    state_dict = load_state_dict(path, torch_dtype=torch_dtype, device="cpu")
    if isinstance(state_dict, dict):
        for key in ("dit", "state_dict", "module", "model_state"):
            nested = state_dict.get(key)
            if isinstance(nested, dict):
                state_dict = nested
                break
    missing, unexpected = load_state_dict_assign(model, state_dict, strict=strict)
    if missing or unexpected:
        logger.warning("Loaded %s with missing=%d unexpected=%d", path, len(missing), len(unexpected))
    return model


def load_wan21_i2v_14b_components(
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
    model_id: str = "weights/Wan2.1-I2V-14B-480P",
    dit_checkpoint_path: str | os.PathLike[str] | None = None,
    tokenizer_model_id: str | None = None,
    tokenizer_max_len: int = 512,
    dit_config: dict[str, Any] | None = None,
    skip_dit_load_from_pretrain: bool = False,
    load_text_encoder: bool = True,
    load_clip_encoder: bool = True,
) -> LoadedWanComponents:
    start = time.time()
    model_dir = Path(model_id)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Wan2.1-I2V-14B model directory does not exist: {model_dir}")

    cfg_path = model_dir / "config.json"
    config = (
        {k: v for k, v in json.loads(cfg_path.read_text(encoding="utf-8")).items() if not k.startswith("_")}
        if cfg_path.is_file()
        else {}
    )
    if dit_config is not None:
        config.update(dict(dit_config))
    allowed = {k for k in inspect.signature(WanVideoDiT.__init__).parameters if k != "self"}
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in `dit_config`: {unknown}")

    if dit_checkpoint_path:
        dit_ckpt = Path(dit_checkpoint_path)
        if not dit_ckpt.is_absolute():
            dit_ckpt = model_dir / dit_ckpt
        if not dit_ckpt.is_file() and not skip_dit_load_from_pretrain:
            raise FileNotFoundError(f"DiT checkpoint does not exist: {dit_ckpt}")
        dit_paths = [str(dit_ckpt)]
    else:
        dit_paths = sorted(glob.glob(str(model_dir / "diffusion_pytorch_model-*.safetensors")))
        if not dit_paths and (model_dir / "diffusion_pytorch_model.safetensors").is_file():
            dit_paths = [str(model_dir / "diffusion_pytorch_model.safetensors")]
        if not dit_paths and not skip_dit_load_from_pretrain:
            raise FileNotFoundError(f"No DiT checkpoint found under {model_dir}")

    vae_path = model_dir / "Wan2.1_VAE.pth"
    text_path = model_dir / "models_t5_umt5-xxl-enc-bf16.pth"
    clip_path = model_dir / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
    tokenizer_path = Path(tokenizer_model_id) if tokenizer_model_id else model_dir / "google" / "umt5-xxl"

    if skip_dit_load_from_pretrain:
        dit = WanVideoDiT(**config).to(device=device, dtype=torch_dtype)
        dit_path_out = SKIPPED_PRETRAIN_SENTINEL
    else:
        compact_manifest = Path(dit_paths[0]).parent / "compact_architecture.json" if len(dit_paths) == 1 else None
        if compact_manifest is not None and compact_manifest.is_file():
            spec = json.loads(compact_manifest.read_text(encoding="utf-8"))
            dit = build_compact_video(spec, device="meta")
        elif _loader_env("LOAD_META", "0") == "1":
            with torch.device("meta"):
                dit = WanVideoDiT(**config)
            dit.freqs = precompute_freqs_cis_3d(dit.attn_head_dim)
        else:
            dit = WanVideoDiT(**config)
        _load_state_into_model(dit, dit_paths, torch_dtype=torch_dtype, strict=True)
        dit = dit.to(device=device, dtype=torch_dtype)
        dit_path_out = ",".join(dit_paths)

    vae = WanVideoVAE(z_dim=16)
    vae_state = load_state_dict(str(vae_path), torch_dtype=torch.float32, device="cpu")
    load_state_dict_assign(vae, convert_vae_state_dict(vae_state), strict=True)
    vae = vae.eval().requires_grad_(False).to(device=device, dtype=torch.float32)

    text_encoder = None
    tokenizer = None
    text_encoder_path = None
    tokenizer_path_out = None
    if load_text_encoder:
        text_encoder = WanTextEncoder()
        _load_state_into_model(text_encoder, str(text_path), torch_dtype=torch_dtype, strict=True)
        text_encoder = text_encoder.to(device=device, dtype=torch_dtype)
        tokenizer = HuggingfaceTokenizer(
            name=str(tokenizer_path), seq_len=int(tokenizer_max_len), clean="whitespace"
        )
        text_encoder_path = str(text_path)
        tokenizer_path_out = str(tokenizer_path)

    clip_encoder = None
    clip_encoder_path = None
    if load_clip_encoder:
        clip_encoder = WanImageEncoderCLIP()
        clip_state = {
            k: v
            for k, v in load_state_dict(str(clip_path), torch_dtype=torch.float16, device="cpu").items()
            if k.startswith("visual.") or k == "log_scale"
        }
        missing, unexpected = load_state_dict_assign(clip_encoder, clip_state, strict=True)
        if missing or unexpected:
            raise ValueError(f"CLIP visual state mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        clip_encoder = clip_encoder.eval().requires_grad_(False).to(device=device, dtype=torch.float16)
        clip_encoder_path = str(clip_path)

    logger.info("Loaded Wan2.1-I2V-14B components in %.2fs", time.time() - start)
    return LoadedWanComponents(
        dit=dit,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        clip_encoder=clip_encoder,
        dit_path=dit_path_out,
        vae_path=str(vae_path),
        text_encoder_path=text_encoder_path,
        tokenizer_path=tokenizer_path_out,
        clip_encoder_path=clip_encoder_path,
    )


def create_world_action_model(
    model_id: str = "weights/Wan2.1-I2V-14B-480P",
    dit_checkpoint_path: str | None = None,
    tokenizer_model_id: str | None = None,
    video_dit_config: Any = None,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    load_clip_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config: Any = None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler: Any = None,
    action_scheduler: Any = None,
    action_chunk_size: int = 1,
    action_visible_video_frames: int = 5,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    **_ignored_legacy_kwargs: Any,
):
    """Construct the Bagel world-action model from the compact checkpoint configuration."""
    from bagel_robotics.model.world_action_model import WorldActionModel

    def _to_dict(obj: Any, default: dict[str, Any] | None = None) -> dict[str, Any]:
        if isinstance(obj, DictConfig):
            return dict(OmegaConf.to_container(obj, resolve=True))
        if obj is None:
            return {} if default is None else dict(default)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected dict-like config, got {type(obj)}")
        return dict(obj)

    v_cfg = _to_dict(video_dit_config)
    a_cfg = _to_dict(action_dit_config)
    v_sched = _to_dict(video_scheduler)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required to construct WorldActionModel.")
    a_sched = _to_dict(action_scheduler)

    if int(action_chunk_size) != 1:
        raise ValueError(f"Only action_chunk_size=1 is supported, got {action_chunk_size}")
    if dit_checkpoint_path is not None and Path(dit_checkpoint_path).is_file():
        dit_checkpoint_path = str(Path(dit_checkpoint_path).resolve())

    return WorldActionModel.from_wan21_14b_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        dit_checkpoint_path=dit_checkpoint_path,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        load_clip_encoder=bool(load_clip_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        video_dit_config=v_cfg,
        action_dit_config=a_cfg,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        action_visible_video_frames=int(action_visible_video_frames),
        video_infer_shift=float(v_sched.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(v_sched.get("num_train_timesteps", 1000)),
        action_infer_shift=float(a_sched["infer_shift"]),
        action_num_train_timesteps=int(a_sched["num_train_timesteps"]),
    )
