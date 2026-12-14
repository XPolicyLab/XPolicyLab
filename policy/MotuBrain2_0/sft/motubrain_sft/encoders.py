"""Frozen public encoders used without inference-tensor semantics during SFT."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from motubrain2.data.robot import _crop, prepare_views
from motubrain2.model.encoders import T5GemmaTextEncoder, WanVideoEncoder, _video_tokens, load_wan_vae
from motubrain2.model.geometry import DA3Encoder

from .augment import blend_strength, jitter_clips
from .files import digest


class WanEncoder(WanVideoEncoder):
    @classmethod
    def from_settings(cls, settings, device):
        precision = {"fp32": torch.float32, "bf16": torch.bfloat16}[settings["vae_precision"]]
        # Wan stores FP32 weights; the original encoder casts its affine
        # constants to the recipe dtype before taking the reciprocal.
        source = settings["wan"]
        if settings.get("wan_file"):
            from huggingface_hub import hf_hub_download

            source = hf_hub_download(source, settings["wan_file"])
        vae = load_wan_vae(source, dtype=torch.float32,
                           subfolder=settings.get("wan_subfolder"), config_source=settings.get("wan_config"))
        encoder = cls(vae, device=device, dtype=torch.float32)
        encoder.compute_dtype = precision if torch.device(device).type == "cuda" else torch.float32
        encoder.mean = encoder.mean.to(encoder.compute_dtype)
        std = torch.as_tensor(vae.config.latents_std, device=device, dtype=encoder.compute_dtype)
        encoder.inv_std = std.reciprocal().reshape_as(encoder.mean)
        return encoder

    @torch.no_grad()
    def _encode_clip(self, frames):
        if frames.dtype == torch.uint8:
            pixels = self.rgb_levels[frames.to(device=self.device, dtype=torch.long)]
        else:
            pixels = frames.to(device=self.device, dtype=torch.float32)
        pixels = pixels.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        with torch.autocast(self.device.type, dtype=self.compute_dtype,
                            enabled=self.device.type == "cuda" and self.compute_dtype == torch.bfloat16):
            z = self.vae.encode(pixels).latent_dist.mode()[0]
            z = (z - self.mean) * self.inv_std
        return z.float().cpu()


class RecipeTextEncoder(T5GemmaTextEncoder):
    """Apply the exported text precision in every consumer of encode()."""

    @torch.no_grad()
    def encode(self, prompt):
        if self.precision == "bf16_fp32_autocast":
            # Keep the upstream precision context, but return regular tensors for SFT.
            return T5GemmaTextEncoder.encode.__wrapped__(self, prompt)
        tokens = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_length)
        ids = tokens["input_ids"].to(self.device)
        text = self.model(input_ids=ids, attention_mask=None).last_hidden_state[0].cpu().contiguous()
        return {"text": text, "text_valid": torch.ones(len(text), dtype=torch.bool)}


def load_text(config, profile, settings, device):
    precision = settings.get("text_precision", "bf16_fp32_autocast")
    if precision not in ("bf16", "bf16_fp32_autocast"):
        raise ValueError(f"Unsupported text precision: {precision}")
    limit = profile.get("max_text_tokens", settings.get("text_max_length", config.null_text_length or 4096))
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    encoder = RecipeTextEncoder.from_pretrained(settings["text_encoder"], device=device, dtype=dtype,
                                               max_length=limit)
    encoder.precision = precision
    return encoder


@torch.no_grad()
def encode_geometry(encoder, frames):
    parameter = next(encoder.backbone.parameters())
    images = [F.interpolate(frame[None].to(device=parameter.device, dtype=torch.float32),
                            encoder.image_size, mode="bilinear", align_corners=False)[0] for frame in frames]
    rgb = (torch.stack(images) + 1) * 0.5
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    outputs, _ = encoder.backbone(((rgb - mean) / std).to(parameter.dtype)[None])
    by_layer = dict(zip(sorted(set(encoder.layers)), outputs, strict=True))
    features = torch.stack([by_layer[layer][0][0].flatten(0, 1) for layer in encoder.layers])
    return {"features": features.cpu().contiguous(),
            "features_valid": torch.ones(features.size(1), dtype=torch.bool)}


class FrozenEncoders:
    def __init__(self, config, profile, settings, device, *, cached_text=False):
        self.profile = profile
        self.video = WanEncoder.from_settings(settings, device)
        dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.text = None if cached_text else load_text(config, profile, settings, device)
        self.geometry = None
        if config.feature_layers:
            layers = profile["geometry_layers"]
            if tuple(n - 1 for n in layers) != tuple(config.feature_layers):
                raise ValueError("DA3 layers do not match the checkpoint's geometry blocks")
            self.geometry = DA3Encoder.from_pretrained(
                settings["da3"], layers, device=device, dtype=dtype,
                image_size=tuple(profile.get("geometry_size", (280, 504))), config_path=settings.get("da3_config"),
            )
        if self.video.temporal_stride != 4:
            raise ValueError("The recipe requires Wan2.2 causal 4x temporal compression")

    @torch.no_grad()
    def encode(self, current, history, prompt, flow, *, generator=None, text=None):
        views = self.profile["views"]
        clips, _ = prepare_views({k: torch.from_numpy(v) for k, v in current.items()}, views)
        past = []
        if history:
            past, _ = prepare_views({k: torch.from_numpy(v) for k, v in history.items()}, views)
        device = self.video.device
        rng_device = generator.device if generator is not None else device
        all_clips = [(clip.float() / 255).to(device) for clip in clips + past]
        all_clips = jitter_clips(all_clips, flow.get("color_jitter", {}), generator)
        clips, past = all_clips[:len(clips)], all_clips[len(clips):]
        strength = blend_strength(flow.get("pixel_condition_noise", {}), generator, device=rng_device).item()
        result = {key: [] for key in ("video", "video_positions", "observed", "current_observed", "view_ids")}
        latest = []
        row_offset = col_offset = 0
        patch = self.profile.get("patch_size", 1)
        for i, (view, clip) in enumerate(zip(views, clips, strict=True)):
            pixels = clip * 2 - 1
            condition = pixels[:1]
            if strength:
                noise = torch.randn(condition.shape, generator=generator, device=rng_device).to(device)
                condition = (1 - strength) * condition + strength * noise
            current_grid = _video_tokens(self.video._encode_clip(pixels), patch)
            if len(current_grid) != self.profile["latent_frames"]:
                raise ValueError("Unexpected causal latent horizon")
            if strength:
                # The noisy observed branch does not corrupt future target latents.
                current_grid[0] = _video_tokens(self.video._encode_clip(condition), patch)[0]
            if past:
                memory = _video_tokens(self.video._encode_clip(past[i] * 2 - 1), patch)
                grid = torch.cat((memory, current_grid))
                memory_frames = len(memory)
            else:
                grid, memory_frames = current_grid, 0
            frames, height, width, _ = grid.shape
            pos = torch.cartesian_prod(torch.arange(frames), torch.arange(height) + row_offset,
                                       torch.arange(width) + col_offset)
            result["video"].append(grid.flatten(0, 2))
            result["video_positions"].append(pos)
            result["observed"].append(pos[:, 0] <= memory_frames)
            result["current_observed"].append(pos[:, 0] == memory_frames)
            result["view_ids"].append(torch.full((len(pos),), view.get("view_id", i), dtype=torch.long))
            if self.profile.get("rope_mode", "per_view") == "hw_offset":
                row_offset += height
                col_offset += width
            latest.append(_crop(condition[0], view.get("geometry_crop")))
        result = {name: torch.cat(parts) for name, parts in result.items()}
        result.update(text if text is not None else self.text.encode(prompt))
        if self.geometry is not None:
            result.update(encode_geometry(self.geometry, latest))
        return result


class FeatureCache:
    """Immutable, complete causal windows; variants freeze sampled RGB augmentation."""

    def __init__(self, directory, windows, profile, encoder_settings, architecture, *, text_only=False):
        self.directory = Path(directory)
        recipe = windows.recipe
        common = {
            "version": 2,
            "text_limit": profile.get("max_text_tokens", encoder_settings.get("text_max_length",
                                                                            architecture.null_text_length or 4096)),
            "encoder": {k: v for k, v in encoder_settings.items() if k.startswith("text")} if text_only
                       else encoder_settings,
        }
        self.namespace = digest(common if text_only else {
            **common,
            "version": 3,
            "manifest": {k: v for k, v in windows.manifest.items() if k != "stats_sha256"},
            "profile": profile,
            "geometry_layers": list(architecture.feature_layers),
            "prompt_template": recipe["prompt_template"],
            "rgb_augmentation": {k: recipe["flow"].get(k) for k in ("color_jitter", "pixel_condition_noise")},
        })

    def key(self, episode, anchor, variant):
        return digest([self.namespace, episode, anchor, variant])

    def text_key(self, prompt):
        return digest([self.namespace, prompt])

    def path(self, key):
        return self.directory / key[:2] / f"{key}.pt"

    def load(self, key):
        return torch.load(self.path(key), weights_only=True, map_location="cpu")

    def save(self, key, features):
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent, prefix=".encode-") as directory:
            staged = Path(directory) / "features.pt"
            torch.save(features, staged)
            # A second writer can only publish the same reproducible variant.
            staged.replace(path)


def collate(samples, device):
    def combine(name):
        values = [sample[name] for sample in samples]
        if name in ("text", "text_valid"):
            return pad_sequence(values, batch_first=True)
        return torch.stack(values)

    return {name: combine(name).to(device) for name in samples[0]}
