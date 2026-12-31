"""Qwen3-VL backbone interface with mixed image + history-video prompt construction."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoProcessor, BatchFeature, Qwen3VLForConditionalGeneration

from ..vision import COLLAGE_WH, CURRENT_WH


def build_vlm_inputs(processor: Any, contents: list[list[dict[str, Any]]]) -> dict[str, torch.Tensor]:
    """Format 10 views (F0 image, 6-frame history video, 3 current images) + instruction text."""
    messages, images, videos, metadata = [], [], [], []
    for row in contents:
        if (
            len(row) < 11
            or any(item["type"] != "image" for item in row[:10])
            or any(item["type"] != "text" for item in row[10:])
        ):
            raise ValueError("Expected F0, six history frames, three current images, then task text")
        frames = [item["image"] for item in row[:10]]
        first, history, current = frames[0], frames[1:7], frames[7:]
        if (
            first.size not in (CURRENT_WH, COLLAGE_WH)
            or any(frame.size != first.size for frame in history)
            or any(frame.size != CURRENT_WH for frame in current)
        ):
            raise ValueError("Unexpected RGB dimensions for F0, history, or current views")
        images.extend((first, *current))
        videos.append(np.stack([np.asarray(frame) for frame in history]))
        steps = [int(frame.info["control_step"]) for frame in history]
        metadata.append({"fps": 30.0, "total_num_frames": steps[-1] + 1, "frames_indices": steps})
        items = [{"type": "image"}, {"type": "video"}, *({"type": "image"} for _ in current), *row[10:]]
        messages.append([{"role": "user", "content": items}])

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    options: dict[str, Any] = {"do_resize": False}
    batch = processor(
        text=text,
        images=images,
        videos=videos,
        padding=True,
        return_tensors="pt",
        images_kwargs=dict(options),
        videos_kwargs={**options, "do_sample_frames": False, "video_metadata": metadata},
    )
    return dict(batch)


class QwenVLInterface(nn.Module):
    def __init__(
        self,
        vlm_cfg: dict[str, Any],
        *,
        processor_dir: str | Path,
    ) -> None:
        super().__init__()
        proc_path = Path(processor_dir)
        if not proc_path.is_dir():
            raise FileNotFoundError(f"Missing local processor directory: {proc_path}")
        source = str(proc_path)
        attn_impl = str(vlm_cfg.get("attn_implementation", "sdpa"))
        config = AutoConfig.from_pretrained(source, local_files_only=True)
        config._attn_implementation = attn_impl
        config.text_config._attn_implementation = attn_impl
        config.vision_config._attn_implementation = attn_impl
        config.text_config.vocab_size = vlm_cfg["vocab_size"]
        self.model = Qwen3VLForConditionalGeneration(config)
        # Cast only parameters to bf16 so non-persistent FP32 RoPE inv_freq buffers stay exact FP32.
        for param in self.model.parameters():
            param.data = param.data.to(dtype=torch.bfloat16)

        use_fast = bool(vlm_cfg.get("use_fast_image_processor", True))
        self.processor = AutoProcessor.from_pretrained(source, use_fast=use_fast, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    @property
    def num_layers(self) -> int:
        return int(self.model.config.text_config.num_hidden_layers)

    def build_inputs(self, contents: list[list[dict[str, Any]]], to_device: bool = True) -> dict[str, torch.Tensor]:
        inputs = build_vlm_inputs(self.processor, contents)
        if not to_device:
            return inputs
        device = next(self.model.parameters()).device
        return {k: v.to(device, non_blocking=True) for k, v in inputs.items()}

    def forward(self, inputs: dict[str, torch.Tensor] | BatchFeature) -> tuple[torch.Tensor, ...]:
        device_type = next(self.model.parameters()).device.type
        if device_type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = self.model.model(**inputs, output_hidden_states=True, return_dict=True)
        else:
            outputs = self.model.model(**inputs, output_hidden_states=True, return_dict=True)
        return outputs.hidden_states
