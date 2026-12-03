"""Frozen V-JEPA 2.1 visual backbone."""

import torch
from torch import nn

from .vjepa import build_vjepa_encoder, parse_model_size


class Backbone(nn.Module):
    """Minimal interface the policy relies on."""

    embed_dim: int
    num_patches: int
    patch_grid: tuple

    def encode_clip_last_group(self, clip):
        raise NotImplementedError


class VJEPABackbone(Backbone):
    """Frozen V-JEPA 2.1 encoder; multi-camera images arrive pre-tiled into one frame."""

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        ckpt_path: str,
        *,
        model_name: str = "vjepa2_1_vit_large_384",
        model_size: str | None = None,
        torch_hub_dir: str | None = None,
        image_size=(384, 320),
        patch_size: int = 16,
        num_cameras: int = 2,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.model_name = model_name
        self.model_size = model_size or parse_model_size(model_name)
        self.image_size = tuple(int(s) for s in image_size)
        self.patch_size = int(patch_size)
        self.patch_grid = (self.image_size[0] // self.patch_size, self.image_size[1] // self.patch_size)
        self.num_patches = self.patch_grid[0] * self.patch_grid[1]
        self.num_cameras = int(num_cameras)
        self._dtype = dtype

        self.encoder = build_vjepa_encoder(
            ckpt_path=ckpt_path,
            model_size=self.model_size,
            image_size=self.image_size,
            patch_size=self.patch_size,
            torch_hub_dir=torch_hub_dir,
        )
        self.embed_dim = int(self.encoder.embed_dim)
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        self.encoder.to(device=device, dtype=dtype)
        self.register_buffer("_mean", torch.tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1).to(device))
        self.register_buffer("_std", torch.tensor(self._IMAGENET_STD).view(1, 3, 1, 1).to(device))

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode_clip_last_group(self, clip: torch.Tensor) -> torch.Tensor:
        """Video-branch encode of ``[B, T, C, H, W]`` in [-1, 1]; returns the last tubelet group [B, N, D]."""
        b, t, c, hi, wi = clip.shape
        if t < 2 or t % 2 != 0:
            raise ValueError(f"clip length must be even and >= 2 (tubelet=2), got {t}")
        x = clip.reshape(b * t, c, hi, wi).to(dtype=self._dtype)
        x = (x + 1.0) * 0.5
        x = (x - self._mean) / self._std
        x = x.reshape(b, t, c, hi, wi).permute(0, 2, 1, 3, 4)  # [B, C, T, H, W]
        z = self.encoder(x)  # [B, (T/2)*N, D]
        n = (hi // self.patch_size) * (wi // self.patch_size)  # = num_patches unless a per-camera view
        return z[:, -n:, :]

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Single-frame encode of ``[B, C, H, W]`` in [-1, 1] through V-JEPA 2.1's image branch
        (``patch_embed_img``, tubelet 1, ``img_mod_embed``); returns [B, N, D]."""
        x = frames.to(dtype=self._dtype)
        x = (x + 1.0) * 0.5
        x = (x - self._mean) / self._std
        z = self.encoder(x.unsqueeze(2))  # [B, C, 1, H, W] -> image mode
        if z.shape[1] != self.num_patches:
            raise RuntimeError(f"image-branch encode returned {z.shape[1]} tokens, expected {self.num_patches}")
        return z


class DINOVideoBackbone(Backbone):
    """Frozen DINO-Video (DINOv3 + 3D RoPE, block-causal) encoder; cameras pre-tiled into one frame.

    Unlike V-JEPA there is no tubelet: every frame yields its own patch tokens, and block-causal
    attention lets the last frame's tokens aggregate the earlier frames of the clip. ``fps`` is the
    effective frame rate of the clip (dataset fps / frame_interval) used by the temporal RoPE; ``None``
    means a unit frame step (the model's base_fps).
    """

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        ckpt_path: str,
        *,
        model_name: str = "dinovideo_vit_large_16",
        config_path: str | None = None,
        attention_mode: str = "flex_block_causal",
        image_size=(224, 448),
        patch_size: int = 16,
        num_cameras: int = 2,
        fps: float | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        from .dinovideo import build_dinovideo_encoder
        from .lumos_dinov3.models.inference import CausalEvalAdapter

        self.model_name = model_name
        self.image_size = tuple(int(s) for s in image_size)
        self.patch_size = int(patch_size)
        self.patch_grid = (self.image_size[0] // self.patch_size, self.image_size[1] // self.patch_size)
        self.num_patches = self.patch_grid[0] * self.patch_grid[1]
        self.num_cameras = int(num_cameras)
        self.fps = float(fps) if fps is not None else None
        self._dtype = dtype

        self.encoder, self.meta = build_dinovideo_encoder(
            ckpt_path=ckpt_path, config_path=config_path, attention_mode=attention_mode,
            image_size=self.image_size, device=device,
        )
        if self.meta["patch_size"] != self.patch_size:
            raise ValueError(f"patch_size {self.patch_size} != checkpoint patch_size {self.meta['patch_size']}")
        self.model_size = self.meta["model_size"]
        self.embed_dim = int(self.encoder.embed_dim)
        self.adapter = CausalEvalAdapter(self.encoder, cls_pool="last")
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        # Cast weights but keep the RoPE period buffers in their own (fp32) precision, as upstream does.
        rope = self.encoder.rope_embed
        rope_buffers = {n: b.detach().clone() for n, b in rope.named_buffers()}
        self.encoder.to(device=device, dtype=dtype)
        for n, b in rope_buffers.items():
            rope.get_buffer(n).data = b.to(device=device)
        self.register_buffer("_mean", torch.tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1).to(device))
        self.register_buffer("_std", torch.tensor(self._IMAGENET_STD).view(1, 3, 1, 1).to(device))

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode_clip(self, clip: torch.Tensor) -> torch.Tensor:
        """``[B, T, C, H, W]`` in [-1, 1] -> normed patch tokens of every frame ``[B, T, N, D]``."""
        b, t, c, hi, wi = clip.shape
        x = clip.reshape(b * t, c, hi, wi).to(dtype=self._dtype)
        x = (x + 1.0) * 0.5
        x = (x - self._mean) / self._std
        x = x.reshape(b, t, c, hi, wi).permute(0, 2, 1, 3, 4).contiguous()  # [B, C, T, H, W]
        (patches,) = self.adapter.get_intermediate_layers(x, n=1, norm=True, fps=self.fps)  # [B, T*N, D]
        return patches.reshape(b, t, -1, patches.shape[-1])

    @torch.no_grad()
    def encode_clip_last_group(self, clip: torch.Tensor) -> torch.Tensor:
        """``[B, T, C, H, W]`` in [-1, 1]; returns the last frame's patch tokens ``[B, N, D]``."""
        z = self.encode_clip(clip)[:, -1]
        if z.shape[1] != self.num_patches:
            raise RuntimeError(f"got {z.shape[1]} patch tokens, expected {self.num_patches}")
        return z


class WanVAEBackbone(Backbone):
    """Frozen Wan2.2 VAE encoder (z_dim 48, 16x spatial / 4x temporal, causal), as in FastWAM.

    Each latent position is one token, so a 224x448 frame gives the same 14x28 grid as a ViT-/16.
    A video of ``1 + 4k`` frames encodes to ``1 + k`` latents: latent 0 sees only frame 0 (identical to
    encoding that frame alone), latent j sees frames ``0 .. 4j``. Latents are the posterior mean,
    normalized with the VAE's own per-channel mean/std.
    """

    temporal_factor = 4

    def __init__(
        self,
        ckpt_path: str,
        *,
        model_name: str = "wan22_vae",
        image_size=(224, 448),
        patch_size: int = 16,
        num_cameras: int = 2,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        from Roboactualizer.models.wan22.helpers.io import load_state_dict
        from Roboactualizer.models.wan22.wan_video_vae import WanVideoVAE38

        self.model_name = model_name
        self.model_size = "z48"
        self.image_size = tuple(int(s) for s in image_size)
        self.patch_size = int(patch_size)
        self.vae = WanVideoVAE38()
        if self.patch_size != self.vae.upsampling_factor:
            raise ValueError(f"patch_size must be {self.vae.upsampling_factor} for the Wan2.2 VAE, got {patch_size}")
        if self.image_size[0] % self.patch_size or self.image_size[1] % self.patch_size:
            raise ValueError(f"image_size {self.image_size} must be a multiple of {self.patch_size}")
        self.patch_grid = (self.image_size[0] // self.patch_size, self.image_size[1] // self.patch_size)
        self.num_patches = self.patch_grid[0] * self.patch_grid[1]
        self.num_cameras = int(num_cameras)
        self.embed_dim = int(self.vae.z_dim)
        self._dtype = dtype

        sd = load_state_dict(ckpt_path, torch_dtype=torch.float32, device="cpu")
        sd = sd.get("model_state", sd)
        if not all(k.startswith("model.") for k in sd):
            sd = {f"model.{k}": v for k, v in sd.items()}
        self.vae.load_state_dict(sd, strict=True)  # mean / inv_std are non-persistent buffers
        self.vae.eval()
        self.vae.requires_grad_(False)
        self.vae.to(device=device, dtype=dtype)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        return self

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """``[B, T, C, H, W]`` in [-1, 1] with ``T % 4 == 1`` -> ``[B, 1 + (T-1)/4, N, D]``."""
        b, t, c, hi, wi = video.shape
        if (t - 1) % self.temporal_factor != 0:
            raise ValueError(f"video length must be 1 + {self.temporal_factor}k, got {t}")
        if (hi, wi) != self.image_size:
            raise ValueError(f"expected frames of {self.image_size}, got {(hi, wi)}")
        x = video.to(dtype=self._dtype).permute(0, 2, 1, 3, 4).contiguous()  # [B, C, T, H, W]
        mu = self.vae.model.encode(x, self.vae.scale)  # [B, D, L, h, w]
        return mu.permute(0, 2, 3, 4, 1).reshape(b, mu.shape[2], self.num_patches, self.embed_dim)

    @torch.no_grad()
    def encode_clip_last_group(self, clip: torch.Tensor) -> torch.Tensor:
        """z0: the last (current) frame of ``[B, T, C, H, W]`` encoded alone -> ``[B, N, D]``."""
        return self.encode_video(clip[:, -1:])[:, 0]
