"""Qwen3-VL vision-language backbone with dual-scale sparse image + multi-camera video history packing."""

from __future__ import annotations

import importlib.util
import inspect
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import AutoProcessor, BatchFeature, Qwen3VLConfig, Qwen3VLForConditionalGeneration

try:
    from accelerate import init_empty_weights as _init_empty_weights
except ImportError:
    _init_empty_weights = None

VIDEO_FPS_KEY = "video_fps"
OWN_SIZE_KEY = "own_size"
OWN_SIZE_MIN_PIXELS = 4096


def resolve_attention_backend(requested: str) -> str:
    """Resolve 'auto' or 'flash_attention_2' cleanly depending on installed kernels."""
    if requested in ("auto", "flash_attention_2"):
        if importlib.util.find_spec("flash_attn") is not None:
            return "flash_attention_2"
        return "sdpa"
    return requested


def _processor_bounds(image_processor: Any) -> tuple[int, int, int]:
    size = getattr(image_processor, "size", None)
    get = (lambda k: size.get(k)) if isinstance(size, dict) else (lambda k: getattr(size, k, None))
    low, high = get("shortest_edge"), get("longest_edge")
    patch = getattr(image_processor, "patch_size", None)
    merge = getattr(image_processor, "merge_size", None)
    if any(type(v) is not int or v < 1 for v in (low, high, patch, merge)):
        raise ValueError(f"Unexpected Qwen image processor bounds: {(low, high, patch, merge)}")
    return low, high, patch * merge


def _qwen_smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    return smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)


def _is_torchvision_backend(image_processor: Any) -> bool:
    for module, name in (
        ("transformers.image_processing_backends", "TorchvisionBackend"),
        ("transformers.image_processing_utils_fast", "BaseImageProcessorFast"),
    ):
        try:
            cls = getattr(__import__(module, fromlist=[name]), name)
        except (ImportError, AttributeError):
            continue
        if isinstance(image_processor, cls):
            return True
    return False


def _resize_like_processor(image: Image.Image, image_processor: Any) -> Image.Image:
    """Pre-resize a non-own_size PIL image to the exact target size Qwen's processor assigns under default bounds."""
    if not isinstance(image, Image.Image):
        raise ValueError(f"Expected PIL.Image in VLM prompt, got {type(image).__name__}")
    low, high, factor = _processor_bounds(image_processor)
    target_h, target_w = _qwen_smart_resize(image.height, image.width, factor=factor, min_pixels=low, max_pixels=high)
    if image.size == (target_w, target_h):
        return image
    resample = getattr(image_processor, "resample", None)
    resample = Image.Resampling.BICUBIC if resample is None else resample
    if not _is_torchvision_backend(image_processor):
        return image.convert("RGB").resize((target_w, target_h), resample=Image.Resampling(int(resample)))

    from torchvision.transforms.v2 import functional as tvF
    from transformers.image_utils import pil_torch_interpolation_mapping

    interpolation = (
        resample if isinstance(resample, tvF.InterpolationMode) else pil_torch_interpolation_mapping[resample]
    )
    pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).contiguous()
    resized = tvF.resize(pixels, [target_h, target_w], interpolation=interpolation, antialias=True)
    return Image.fromarray(resized.permute(1, 2, 0).cpu().numpy())


def _prepare_own_size_contents(
    image_processor: Any,
    contents: list[list[dict[str, Any]]],
) -> tuple[list[list[dict[str, Any]]], dict[str, int] | None]:
    """Keep own_size=True sparse frames at their compact grid size while pre-resizing standard images."""
    if not any(item.get(OWN_SIZE_KEY) for content in contents for item in content):
        return contents, None
    low, high, _ = _processor_bounds(image_processor)
    rewritten: list[list[dict[str, Any]]] = []
    for content in contents:
        items: list[dict[str, Any]] = []
        for item in content:
            if item.get(OWN_SIZE_KEY):
                items.append({k: v for k, v in item.items() if k != OWN_SIZE_KEY})
            elif item.get("type") == "image":
                items.append({**item, "image": _resize_like_processor(item["image"], image_processor)})
            else:
                items.append(item)
        rewritten.append(items)
    return rewritten, {"shortest_edge": min(OWN_SIZE_MIN_PIXELS, low), "longest_edge": high}


def _video_metadata(num_frames: int, fps: float) -> Any:
    fields = {"total_num_frames": num_frames, "fps": float(fps), "frames_indices": list(range(num_frames))}
    try:
        from transformers.video_utils import VideoMetadata

        return VideoMetadata(**fields)
    except ImportError:
        return fields


def _prepare_video_contents(
    processor: Any,
    contents: list[list[dict[str, Any]]],
) -> tuple[list[list[dict[str, Any]]], dict[str, Any] | None]:
    """Build Qwen3-VL video processor kwargs matching single-image smart_resize spatial bounds."""
    if not any(item.get("type") == "video" for content in contents for item in content):
        return contents, None

    low, high, _ = _processor_bounds(processor.image_processor)
    video_processor = processor.video_processor
    temporal = int(getattr(video_processor, "temporal_patch_size", 2))

    rewritten: list[list[dict[str, Any]]] = []
    metadata: list[Any] = []
    frame_count: int | None = None

    for content in contents:
        items: list[dict[str, Any]] = []
        for item in content:
            if item.get("type") != "video":
                items.append(item)
                continue
            frames = item.get("video")
            if not isinstance(frames, (list, tuple)) or not frames:
                raise ValueError("Video item must contain a nonempty list of PIL images")
            if any(not isinstance(f, Image.Image) for f in frames):
                raise ValueError("Video clip frames must be PIL.Image instances")
            first_size = frames[0].size
            if any(f.size != first_size for f in frames[1:]):
                raise ValueError(f"Video clip frames must share one size, got {[f.size for f in frames]}")
            count = len(frames)
            if count % temporal != 0:
                raise ValueError(f"Video clip length {count} must be divisible by temporal_patch_size={temporal}")
            if frame_count is None:
                frame_count = count
            elif count != frame_count:
                raise ValueError(f"All video clips in a batch must share frame count {frame_count}, got {count}")
            fps = item.get(VIDEO_FPS_KEY)
            if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not (math.isfinite(fps) and fps > 0):
                raise ValueError(f"Video item requires positive finite {VIDEO_FPS_KEY}, got {fps!r}")
            metadata.append(_video_metadata(count, float(fps)))
            items.append({k: v for k, v in item.items() if k != VIDEO_FPS_KEY})
        rewritten.append(items)

    assert frame_count is not None
    videos_kwargs: dict[str, Any] = {
        "do_sample_frames": False,
        "size": {"shortest_edge": frame_count * low, "longest_edge": frame_count * high},
        "video_metadata": metadata,
    }
    valid = getattr(getattr(video_processor, "valid_kwargs", None), "__annotations__", ())
    if "cap_pixels_per_frame" in valid:
        videos_kwargs["cap_pixels_per_frame"] = False
    return rewritten, videos_kwargs


class QwenVLBackbone(nn.Module):
    """Qwen3-VL backbone supporting both empty-weight checkpoint loading and pretrained hub initialization."""

    def __init__(
        self,
        vlm_config_dir: str | Path,
        vocab_size: int = 153717,
        attn_implementation: str = "auto",
        use_fast_image_processor: bool = True,
        pretrained_model_name_or_path: str | Path | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.attn_implementation = resolve_attention_backend(attn_implementation)

        if pretrained_model_name_or_path is not None:
            source = str(pretrained_model_name_or_path)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                source,
                attn_implementation=self.attn_implementation,
                dtype=torch.bfloat16,
            )
            if int(self.model.config.text_config.vocab_size) != int(vocab_size):
                self.model.resize_token_embeddings(int(vocab_size))
            proc_kwargs: dict[str, Any] = {}
            if use_fast_image_processor:
                proc_kwargs["use_fast"] = True
            proc_source = str(vlm_config_dir) if Path(vlm_config_dir).is_dir() else source
            self.processor = AutoProcessor.from_pretrained(proc_source, **proc_kwargs)
        else:
            config_path = Path(vlm_config_dir)
            if not config_path.is_dir():
                raise FileNotFoundError(f"VLM config directory not found: {config_path}")
            hf_config = Qwen3VLConfig.from_pretrained(str(config_path), local_files_only=True)
            hf_config.text_config.vocab_size = int(vocab_size)
            hf_config._attn_implementation = self.attn_implementation
            if hasattr(hf_config.text_config, "_attn_implementation"):
                hf_config.text_config._attn_implementation = self.attn_implementation
            if hasattr(hf_config.vision_config, "_attn_implementation"):
                hf_config.vision_config._attn_implementation = self.attn_implementation

            empty_ctx = _init_empty_weights(include_buffers=False) if _init_empty_weights is not None else nullcontext()
            with empty_ctx:
                self.model = Qwen3VLForConditionalGeneration._from_config(
                    hf_config,
                    attn_implementation=self.attn_implementation,
                    dtype=torch.bfloat16,
                )

            proc_kwargs = {"local_files_only": True}
            if use_fast_image_processor:
                proc_kwargs["use_fast"] = True
            self.processor = AutoProcessor.from_pretrained(str(config_path), **proc_kwargs)

        self.processor.tokenizer.padding_side = "left"
        if gradient_checkpointing:
            self.enable_gradient_checkpointing()

    def enable_gradient_checkpointing(self) -> None:
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def save_config_and_processor(self, output_dir: str | Path) -> None:
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.model.config.save_pretrained(str(target))
        self.processor.save_pretrained(str(target))

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    def build_inputs(self, contents: list[list[dict[str, Any]]], device: torch.device) -> BatchFeature:
        processor_kwargs: dict[str, Any] = {"padding": True}
        rewritten, own_size_override = _prepare_own_size_contents(self.processor.image_processor, contents)
        if own_size_override is not None:
            processor_kwargs["size"] = own_size_override
        rewritten, videos_kwargs = _prepare_video_contents(self.processor, rewritten)
        if videos_kwargs is not None:
            if "size" in processor_kwargs:
                processor_kwargs["images_kwargs"] = {"size": processor_kwargs.pop("size")}
            processor_kwargs["videos_kwargs"] = videos_kwargs
        messages = [[{"role": "user", "content": content}] for content in rewritten]
        if "processor_kwargs" in inspect.signature(self.processor.apply_chat_template).parameters:
            keywords: dict[str, Any] = {"processor_kwargs": processor_kwargs}
        else:
            keywords = processor_kwargs
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **keywords,
        )
        return inputs.to(device)

    def forward(self, inputs: BatchFeature) -> tuple[torch.Tensor, ...]:
        device_type = inputs["input_ids"].device.type
        if device_type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = self.model(**inputs, output_hidden_states=True, return_dict=True, logits_to_keep=1)
        else:
            outputs = self.model(**inputs, output_hidden_states=True, return_dict=True, logits_to_keep=1)
        return outputs.hidden_states
