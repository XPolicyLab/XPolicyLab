# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License; see LICENSE.
"""Three-view visual context with video and action RoPE on a common time axis."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from wax.observation.mosaic import compose_video
from wax.model.framework.share_tools import merge_framework_config
from wax.model.framework.core.WAXBase import WAXBaseDefaultConfig, WAXBaseFramework
from wax.model.modules.mot_model.wax_memory_policy import (
    WAX_BASE_MODES,
    WAX_JOINT_MODES,
    wax_memory_rules,
)
from wax.model.modules.mot_model.temporal_rope import latent_endpoint_positions
from wax.model.modules.world_model.history_packing import HistoryLatents, HistoryPacking
from wax.model.modules.world_model.WanMemoryDiT import WanMemoryVideoDiT
from wax.model.modules.world_model.WanMoT import load_wan22_components
from wax.utils.video_memory import VideoMemoryConfig, select_history_frames, validate_memory


@dataclass
class WAXMemoryDefaultConfig(WAXBaseDefaultConfig):
    name: str = "WAX"
    mot: dict = field(default_factory=lambda: {"gradient_checkpointing": False})
    memory: dict = field(default_factory=lambda: {"num_history_frames": 12, "stride": 30, "source_fps": 30})


class WAXMemoryFramework(WAXBaseFramework):
    """Same action/state contract as WAXBase plus explicit per-example RGB history.

    Samples carry memory_images (0..20 for RoboDojo, preprocessed uint8 [3,256,320,3]
    views in left-wrist, right-wrist, head order) and aligned memory_frame_offsets.
    No episode state or history is retained on the model between requests.
    """

    default_config_class = WAXMemoryDefaultConfig

    def __init__(self, config=None, **kwargs) -> None:
        config = merge_framework_config(self.default_config_class, config)
        if str(config.framework.get("encoder_type", "vae")) != "vae":
            raise ValueError("WAXMemory requires the Wan VAE encoder")
        if config.framework.video.camera_layout != "piper_mosaic":
            raise ValueError("WAXMemory requires the 384x320 piper_mosaic head/wrist layout")
        super().__init__(config, **kwargs)
        self.memory_config = VideoMemoryConfig.from_mapping(self.config.framework.memory)
        data_memory = self.config.get("datasets", {}).get("vla_data", {}).get("video_memory")
        if data_memory is not None and VideoMemoryConfig.from_mapping(data_memory) != self.memory_config:
            raise ValueError("Dataset and framework video memory configurations must match")

    def _interaction_rules(self, interaction):
        return wax_memory_rules(self.variant, interaction)

    def _uses_base_inference(self):
        return self.variant in WAX_BASE_MODES

    def _cross_rotary_pair(self):
        return ("action", "video")

    def _bidirectional_cross_rotary(self):
        return self.variant in WAX_JOINT_MODES


    def _load_wan_components(self, **kwargs):
        backbone = self._load_pretrained_wan_components(video_dit_class=WanMemoryVideoDiT, **kwargs)
        video = backbone.video_dit
        # Attach the context projections before restoring the complete checkpoint.
        with torch.device(video.patch_embedding.weight.device):
            video.history_packing = HistoryPacking(
                video.in_dim,
                video.hidden_dim,
                video.attn_head_dim,
                latent_shape=(384 // backbone.vae_scale_factor_spatial, 320 // backbone.vae_scale_factor_spatial),
            )
        video.history_packing.to(dtype=video.patch_embedding.weight.dtype)
        if not video.patch_embedding.weight.is_meta:
            video.history_packing.initialize_from_weights(video.patch_embedding.weight, video.patch_embedding.bias)
        stride = int(self.config.framework.video.stride)
        count = int(self.config.framework.video.num_frames)
        factor = int(backbone.vae_scale_factor_temporal)
        if factor != 4:
            raise ValueError("WAX memory packing requires a VAE temporal factor of 4")
        video.cross_temporal_positions = latent_endpoint_positions([stride * i for i in range(1, count)], factor)
        video.cross_temporal_history_scale = stride * factor
        video.bidirectional_cross_rotary = self._bidirectional_cross_rotary()
        return backbone

    def _load_pretrained_wan_components(self, **kwargs):
        return load_wan22_components(**kwargs)

    def _prepare_video_state(self, *args, history_context=None, **kwargs):
        return self.backbone.video_dit.prepare(*args, history_context=history_context, **kwargs)

    @torch.no_grad()
    def _encode_history_context(self, examples, device, dtype) -> HistoryLatents:
        groups = {}
        latents, times = [None] * len(examples), [None] * len(examples)
        denominator = self.video_stride * self.temporal_downsample_factor
        for index, example in enumerate(examples):
            images, offsets = validate_memory(example, self.memory_config)
            if not images:
                continue
            current = np.stack([np.asarray(view) for view in example["image"]])
            if current.shape != (3, 256, 320, 3) or current.dtype != np.uint8:
                raise ValueError("WAXMemory current views must be uint8 [3,256,320,3] in left/right/head order")
            selected, positions = select_history_frames(images, offsets, current)
            # Use the exact current/future composition and normalization path;
            # keep downsampled wrists in float32 rather than round-trip uint8.
            video, _ = compose_video(
                selected[-1],
                self.camera_layout,
                history_imgs=np.stack(selected[:-1], axis=1) if len(selected) > 1 else None,
                num_video_frames=len(selected),
                camera_type="wo_virtual_camera",
            )
            groups.setdefault(len(selected), []).append((index, video, positions))
        for entries in groups.values():
            for start in range(0, len(entries), 8):
                chunk = entries[start : start + 8]
                rgb = torch.from_numpy(np.stack([entry[1] for entry in chunk])).to(device=device, dtype=dtype)
                encoded = self.backbone.encode_video_latents(rgb, device=device)
                for row, (index, _, positions) in enumerate(chunk):
                    endpoints = [positions[0], *positions[4::4]]
                    spatial_shape = self.backbone.video_dit.history_packing.latent_shape
                    if encoded[row].shape != (self.backbone.video_dit.in_dim, len(endpoints), *spatial_shape):
                        raise ValueError("Historical VAE output must match the current/future mosaic layout")
                    latents[index] = encoded[row]
                    times[index] = torch.tensor(endpoints, device=device, dtype=torch.float32) / denominator
        return HistoryLatents(latents, times)

    def _prepare_current_video(self, example, device, dtype):
        if "video_tensor" in example:
            return super()._prepare_current_video(example, device, dtype)
        video, _ = compose_video(example["image"], self.camera_layout, camera_type="wo_virtual_camera")
        return torch.from_numpy(video).to(device=device, dtype=dtype).unsqueeze(0)
