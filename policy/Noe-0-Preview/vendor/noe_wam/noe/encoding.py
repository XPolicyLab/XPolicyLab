"""Frozen Wan VAE, UMT5 and CLIP shared by training and inference.

Provenance:
    Internal source: archived NOE extraction (F067).
    Source SHA256: 882b1b83dc9a5e5ca620cb3d344b349afd55ffef9ba9b296f332fd21f1322a76.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F067 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image

from noe_wam.dataloader.wam_datasets.text_cache import T5TextEmbeddingCache

from .configuration import read_pinned_json
from .joint import EncodedObservation
from .objective import EncodedBatch
from .prompts import format_prompt, validate_prompt_format
from .view_fusion import build_view_fusion, validate_wrists


def _load_frozen(cls, directory, *, device, dtype):
    """Retain the source ``_load_frozen`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_load_frozen; see module provenance (F067).
    """
    model, info = cls.from_pretrained(
        str(directory),
        torch_dtype=dtype,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Encoder weights do not match {directory}: {info}")
    return model.to(device).requires_grad_(False).eval()


@torch.no_grad()
def encode_text(text, tokenizer, prompts, *, length, optimized=False):
    """Keep fixed output/mask shape while deduplicating right-padded T5 work.

    Provenance:
        Extracted from archived NOE source::encode_text; see module provenance (F067).
    """
    prompts = list(prompts)
    if not prompts or length < 1:
        raise ValueError("Text encoding requires prompts and positive length")
    unique = list(dict.fromkeys(prompts)) if optimized else prompts
    tokens = tokenizer(
        unique,
        padding="max_length",
        truncation=True,
        max_length=length,
        return_tensors="pt",
    )
    mask = tokens.attention_mask
    keep = length
    if optimized:
        # Trim only trailing padding, not interior/left padding or real tokens.
        positions = torch.arange(mask.shape[1]) + 1
        used = int((mask.bool() * positions).max())
        keep = min(length, max(64, ((used + 63) // 64) * 64))
    device = next(text.parameters()).device
    active_mask = mask[:, :keep].to(device)
    hidden = text(
        tokens.input_ids[:, :keep].to(device), attention_mask=active_mask
    ).last_hidden_state
    hidden = hidden.masked_fill(~active_mask.bool().unsqueeze(-1), 0)
    hidden = torch.nn.functional.pad(hidden, (0, 0, 0, length - keep))
    mask = mask.to(device)
    if optimized:
        lookup = {prompt: i for i, prompt in enumerate(unique)}
        inverse = torch.tensor([lookup[p] for p in prompts], device=device)
        hidden, mask = hidden.index_select(0, inverse), mask.index_select(0, inverse)
    return hidden, mask


class FrozenEncoders:
    """Encode uint8 RGB [B,3,T,H,W] and raw prompt strings.

    Encoders intentionally do not belong to the denoiser/optimizer.
    All state/action input is already canonicalized and normalized.

    Provenance:
        Extracted from archived NOE source::FrozenEncoders; see module provenance (F067).
    """

    def __init__(
        self,
        *,
        vae,
        tokenizer,
        text,
        clip,
        image_processor,
        device,
        dtype=torch.bfloat16,
        vae_microbatch=1,
        text_length=512,
        view_fusion="token",
        prediction_views="head",
        prompt_format="raw",
        text_batch_optimized=False,
        reuse_head_latent=False,
        text_embedding_cache_dir=None,
        text_embedding_cache_manifest=None,
        text_embedding_cache_manifest_sha256=None,
    ):
        """Retain the source ``FrozenEncoders.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FrozenEncoders.__init__; see module provenance
            (F067).
        """
        if vae_microbatch < 1 or text_length < 1:
            raise ValueError("Encoder batch size and text length must be positive")
        self.vae, self.tokenizer, self.text = vae, tokenizer, text
        self.prompt_format = validate_prompt_format(prompt_format)
        self.text_cache = (
            None
            if not text_embedding_cache_dir
            else T5TextEmbeddingCache(text_embedding_cache_dir, text_length)
        )
        if self.text_cache is not None:
            if (
                text_embedding_cache_manifest is None
                or text_embedding_cache_manifest_sha256 is None
            ):
                raise ValueError("Offline text cache requires a pinned manifest")
            manifest = read_pinned_json(
                text_embedding_cache_manifest, text_embedding_cache_manifest_sha256
            )
            if manifest.get("format") != "t5_embedding_cache_v1":
                raise ValueError("Unsupported text embedding cache manifest")
            if (
                manifest.get("context_len") != text_length
                or manifest.get("hidden_size") != 4096
            ):
                raise ValueError(
                    "Text embedding cache shape differs from the model contract"
                )
            if manifest.get("prompt_format", "raw") != self.prompt_format:
                raise ValueError(
                    "Text embedding cache prompt format differs from launch recipe"
                )
        if (self.text_cache is None) != (self.text is not None):
            raise ValueError(
                "Choose exactly one online text encoder or offline text cache"
            )
        self.clip, self.image_processor = clip, image_processor
        self.device, self.dtype = torch.device(device), dtype
        self.vae_microbatch, self.text_length = vae_microbatch, text_length
        self.view_fusion = build_view_fusion(view_fusion)
        if prediction_views not in ("head", "all"):
            raise ValueError("prediction_views must be head or all")
        self.prediction_views = prediction_views
        self.text_batch_optimized = text_batch_optimized
        self.reuse_head_latent = reuse_head_latent
        config = vae.config
        self.latent_channels = config.z_dim
        self.spatial_stride = config.scale_factor_spatial
        if (config.z_dim, config.scale_factor_spatial) not in {
            (16, 8),
            (48, 16),
        } or config.scale_factor_temporal != 4:
            raise ValueError(
                "Expected Wan2.1 VAE (16 channels, spatial 8) or Wan2.2 VAE (48 channels, spatial 16), both temporal 4"
            )
        self.mean = torch.tensor(
            config.latents_mean, device=self.device, dtype=torch.float32
        ).view(1, self.latent_channels, 1, 1, 1)
        self.std = torch.tensor(
            config.latents_std, device=self.device, dtype=torch.float32
        ).view_as(self.mean)
        if (
            not torch.isfinite(self.mean).all()
            or not (torch.isfinite(self.std) & (self.std > 0)).all()
        ):
            raise ValueError("Invalid VAE latent normalization")

    @classmethod
    def from_pretrained(
        cls,
        root: Path,
        *,
        device,
        dtype=torch.bfloat16,
        text_device=None,
        vae_microbatch=1,
        text_length=512,
        view_fusion="token",
        prediction_views="head",
        prompt_format="raw",
        text_batch_optimized=False,
        reuse_head_latent=False,
        vae_dtype="float32",
        backbone="wan21_i2v_14b",
        text_assets=None,
        text_embedding_cache_dir=None,
        text_embedding_cache_manifest=None,
        text_embedding_cache_manifest_sha256=None,
        reference_text=False,
    ):
        """Retain the source ``FrozenEncoders.from_pretrained`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FrozenEncoders.from_pretrained; see module
            provenance (F067).
        """
        from diffusers import AutoencoderKLWan
        from transformers import (
            AutoTokenizer,
            CLIPImageProcessor,
            CLIPVisionModelWithProjection,
            UMT5EncoderModel,
        )

        root = Path(root)
        from .model import backbone_spec

        backbone_spec(backbone)
        text_root = root if text_assets is None else Path(text_assets)
        if vae_dtype not in {"float32", "bfloat16"}:
            raise ValueError("vae_dtype must be float32 or bfloat16")
        if backbone == "wan22_ti2v_5b":
            from .encoders import NativeWan22VAE

            vae = NativeWan22VAE(root, device=device, dtype=getattr(torch, vae_dtype))
        else:
            vae = _load_frozen(
                AutoencoderKLWan,
                root / "vae",
                device=device,
                dtype=getattr(torch, vae_dtype),
            )
        vae.disable_slicing()
        if vae.use_slicing or any(
            p.dtype != getattr(torch, vae_dtype) for p in vae.parameters()
        ):
            raise ValueError("VAE effective dtype or slicing differs from recipe")
        if reference_text and backbone == "wan22_ti2v_5b":
            from .reference_text import configure_reference_vae, load_reference_text

            configure_reference_vae(vae)
            text, tokenizer = load_reference_text(
                root,
                device=device if text_device is None else text_device,
                dtype=dtype,
                text_length=text_length,
            )
        else:
            text = (
                None
                if text_embedding_cache_dir
                else _load_frozen(
                    UMT5EncoderModel,
                    text_root / "text_encoder",
                    device=device if text_device is None else text_device,
                    dtype=dtype,
                )
            )
            if reference_text:
                from noe_wam.model.modules.wam.wan_video_text_encoder import (
                    HuggingfaceTokenizer,
                )

                tokenizer = HuggingfaceTokenizer(
                    str(text_root / "tokenizer"),
                    seq_len=text_length,
                    clean="whitespace",
                    local_files_only=True,
                )
            else:
                tokenizer = (
                    None
                    if text_embedding_cache_dir
                    else AutoTokenizer.from_pretrained(
                        str(text_root / "tokenizer"), local_files_only=True
                    )
                )
        clip = (
            None
            if backbone == "wan22_ti2v_5b"
            else _load_frozen(
                CLIPVisionModelWithProjection,
                root / "image_encoder",
                device=device,
                dtype=dtype,
            )
        )
        return cls(
            vae=vae,
            tokenizer=tokenizer,
            text=text,
            clip=clip,
            image_processor=None
            if clip is None
            else CLIPImageProcessor.from_pretrained(
                str(root / "image_processor"), local_files_only=True
            ),
            device=device,
            dtype=dtype,
            vae_microbatch=vae_microbatch,
            text_length=text_length,
            view_fusion=view_fusion,
            prediction_views=prediction_views,
            prompt_format=prompt_format,
            text_batch_optimized=text_batch_optimized,
            reuse_head_latent=reuse_head_latent,
            text_embedding_cache_dir=text_embedding_cache_dir,
            text_embedding_cache_manifest=text_embedding_cache_manifest,
            text_embedding_cache_manifest_sha256=text_embedding_cache_manifest_sha256,
        )

    @torch.no_grad()
    def video(self, rgb: torch.Tensor) -> torch.Tensor:
        """Retain the source ``FrozenEncoders.video`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FrozenEncoders.video; see module provenance (F067).
        """
        if (
            rgb.ndim != 5
            or rgb.dtype != torch.uint8
            or rgb.shape[1] != 3
            or min(rgb.shape) < 1
            or (rgb.shape[2] - 1) % 4
            or rgb.shape[3] % 16
            or rgb.shape[4] % 16
        ):
            raise ValueError(
                "Expected RGB uint8 [B,3,4k+1,H,W] and H/W multiples of 16"
            )
        chunks = []
        parameter = next(self.vae.parameters())
        timings = getattr(self, "stage_timings", None)
        for raw in rgb.split(self.vae_microbatch):
            values = raw.to(parameter.device, parameter.dtype).mul(2.0 / 255.0).sub(1)
            name = "vae_head_clip" if rgb.shape[2] > 1 else "vae_current_views"
            with timings.stage(name) if timings else nullcontext():
                z = (
                    self.vae.encode(values)
                    .latent_dist.mode()
                    .to(self.device, torch.float32)
                )
            chunks.append(((z - self.mean) / self.std).to(self.dtype))
        latent = torch.cat(chunks, dim=0)
        expected = (
            rgb.shape[0],
            self.latent_channels,
            (rgb.shape[2] - 1) // 4 + 1,
            rgb.shape[3] // self.spatial_stride,
            rgb.shape[4] // self.spatial_stride,
        )
        if latent.shape != expected:
            raise ValueError(
                f"Unexpected Wan VAE latent shape: {latent.shape} != {expected}"
            )
        return latent

    @torch.no_grad()
    def observation(
        self,
        image,
        prompts,
        proprio,
        proprio_valid,
        *,
        wrist_rgb=None,
        wrist_valid=None,
        first_latent=None,
        projection_profiles=None,
    ):
        """Retain the source ``FrozenEncoders.observation`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FrozenEncoders.observation; see module provenance
            (F067).
        """
        if image.ndim != 5 or image.shape[2] != 1 or len(prompts) != image.shape[0]:
            raise ValueError(
                "Observation requires a single image and prompt per sample"
            )
        first, wrists, wrist_valid, clip_image = self.view_fusion.observation(
            self, image, wrist_rgb, wrist_valid, first_latent=first_latent
        )
        timings = getattr(self, "stage_timings", None)
        with timings.stage("t5") if timings else nullcontext():
            prompts = [format_prompt(prompt, self.prompt_format) for prompt in prompts]
            if self.text_cache is None:
                text, mask = encode_text(
                    self.text,
                    self.tokenizer,
                    prompts,
                    length=self.text_length,
                    optimized=self.text_batch_optimized,
                )
            else:
                cached = [self.text_cache(prompt) for prompt in prompts]
                text = torch.stack([item[0] for item in cached])
                mask = torch.stack([item[1] for item in cached])
        text = text.to(self.device, self.dtype)
        clip = None
        if self.clip is not None:
            clip = self.encode_image_context(clip_image)
        if text.shape[-1] != 4096:
            raise ValueError("Unexpected UMT5 output shape")
        observation = EncodedObservation(
            first,
            None if clip is None else clip.to(self.device, self.dtype),
            text,
            mask.to(self.device, torch.bool),
            proprio.to(self.device, self.dtype),
            proprio_valid.to(self.device),
            wrists,
            None if wrist_valid is None else wrist_valid.to(self.device),
            projection_profiles,
        )
        if self.prediction_views == "all":
            from .video_prediction import expand_observation

            return expand_observation(observation)
        return observation

    def encode_image_context(self, clip_image):
        """Retain the source ``FrozenEncoders.encode_image_context`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FrozenEncoders.encode_image_context; see module
            provenance (F067).
        """
        timings = getattr(self, "stage_timings", None)
        images = [
            Image.fromarray(row)
            for row in clip_image[:, :, 0].permute(0, 2, 3, 1).cpu().numpy()
        ]
        pixels = self.image_processor(images=images, return_tensors="pt").pixel_values
        clip_parameter = next(self.clip.parameters())
        with timings.stage("clip") if timings else nullcontext():
            clip = self.clip(
                pixel_values=pixels.to(clip_parameter), output_hidden_states=True
            ).hidden_states[-2]
        if clip.shape != (clip_image.shape[0], 257, 1280):
            raise ValueError("Unexpected original Wan CLIP or UMT5 output shape")
        return clip

    @torch.no_grad()
    def current_wrists(self, rgb, valid, head):
        """Retain the source ``FrozenEncoders.current_wrists`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FrozenEncoders.current_wrists; see module
            provenance (F067).
        """
        if rgb is None and valid is None:
            return None
        validate_wrists(rgb, valid, head)
        # Missing cameras are padding for collation only. They never enter VAE.
        selected = valid.to(rgb.device)
        output = torch.zeros(
            (
                head.shape[0],
                2,
                self.latent_channels,
                1,
                rgb.shape[-2] // self.spatial_stride,
                rgb.shape[-1] // self.spatial_stride,
            ),
            device=self.device,
            dtype=self.dtype,
        )
        if selected.any():
            output[selected.to(self.device)] = self.video(rgb[selected])
        return output

    @torch.no_grad()
    def training_batch(
        self,
        rgb,
        prompts,
        *,
        proprio,
        proprio_valid,
        action,
        action_valid,
        projection_profiles=None,
        wrist_rgb=None,
        wrist_valid=None,
        wrist_video_rgb=None,
        reference_video=None,
        reference_spatial_valid=None,
        reference_video_valid=None,
        action_loss_suppress=None,
        reference_action_forward_valid=None,
    ):
        """Retain the source ``FrozenEncoders.training_batch`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FrozenEncoders.training_batch; see module
            provenance (F067).
        """
        if reference_video is not None:
            from .reference_text import encode_reference_batch

            return encode_reference_batch(
                self,
                reference_video,
                reference_spatial_valid,
                reference_video_valid,
                prompts,
                proprio,
                action,
                action_valid,
                reference_action_forward_valid,
                action_loss_suppress,
            )
        if rgb.ndim != 5 or rgb.shape[2] < 5:
            raise ValueError("Training requires a clip containing future video")
        if self.prediction_views == "all":
            from .video_prediction import encode_targets

            observation = self.observation(
                rgb[:, :, :1],
                prompts,
                proprio,
                proprio_valid,
                wrist_rgb=wrist_rgb,
                wrist_valid=wrist_valid,
                projection_profiles=projection_profiles,
            )
            video, _ = encode_targets(self, rgb, wrist_video_rgb, wrist_valid)
            return EncodedBatch(
                observation,
                video,
                action.to(self.device, self.dtype),
                action_valid.to(self.device),
            )
        reuse = self.reuse_head_latent and self.view_fusion.reuses_head_latent
        video = self.view_fusion.video(self, rgb) if reuse else None
        observation = self.observation(
            rgb[:, :, :1],
            prompts,
            proprio,
            proprio_valid,
            wrist_rgb=wrist_rgb,
            wrist_valid=wrist_valid,
            first_latent=video[:, :, :1] if reuse else None,
            projection_profiles=projection_profiles,
        )
        if video is None:
            video = self.view_fusion.video(self, rgb)
        return EncodedBatch(
            observation,
            video,
            action.to(self.device, self.dtype),
            action_valid.to(self.device),
        )
