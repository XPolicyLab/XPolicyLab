"""World-action model for eager and CUDA graph inference."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn

from bagel_robotics.model.action_dit import ActionDiT
from bagel_robotics.model.loader import load_wan21_i2v_14b_components
from bagel_robotics.model.mot import MoT
from bagel_robotics.model.scheduler import WanContinuousFlowMatchScheduler


class WorldActionModel(torch.nn.Module):
    """Joint Video-Action Mixture-of-Transformers World-Action Model."""

    component_loader = staticmethod(load_wan21_i2v_14b_components)

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        clip_encoder=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        action_visible_video_frames: int = 5,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        self.dit = self.mot
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.clip_encoder = clip_encoder
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.action_chunk_size = 1
        self.action_visible_video_frames = int(action_visible_video_frames)
        if self.action_visible_video_frames <= 0:
            raise ValueError(
                f"`action_visible_video_frames` must be positive, got {self.action_visible_video_frames}"
            )
        self.raw_action_dim = int(self.action_expert.action_dim)
        self.to(self.device)

    @classmethod
    def from_wan21_14b_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "weights/Wan2.1-I2V-14B-480P",
        dit_checkpoint_path: str | None = None,
        tokenizer_model_id: str | None = None,
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        load_clip_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        action_visible_video_frames: int = 5,
    ) -> "WorldActionModel":
        video_dit_config = dict(video_dit_config or {})
        video_dit_config.setdefault("text_dim", 4096)
        components = cls.component_loader(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            dit_checkpoint_path=dit_checkpoint_path,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
            load_clip_encoder=load_clip_encoder,
        )
        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=dict(action_dit_config or {}),
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
        )
        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            clip_encoder=components.clip_encoder,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            action_visible_video_frames=action_visible_video_frames,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "clip_encoder": components.clip_encoder_path,
            "action_dit_backbone": "SKIPPED_PRETRAIN"
            if skip_dit_load_from_pretrain
            else action_dit_pretrained_path,
        }
        return model

    def train(self, mode: bool = True):
        self._fast_eval_ready = False
        return super().train(mode)

    def _restore_auxiliary_component_dtypes(self):
        from bagel_robotics.inference.fast_exact import fast_exact_enabled

        if fast_exact_enabled() and getattr(self, "_aux_dtypes_ready", False):
            return
        if self.clip_encoder is not None:
            self.clip_encoder.eval().requires_grad_(False).to(
                device=self.device, dtype=torch.float16
            )
        self.vae.eval().requires_grad_(False).to(device=self.device, dtype=torch.float32)
        self._aux_dtypes_ready = True

    def to(self, *args, **kwargs):
        self._aux_dtypes_ready = False
        self._fast_eval_ready = False
        self._fast_graph_engine = None
        self._fast_schedule_cache = {}
        self._fast_t_vid_cache = {}
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self._restore_auxiliary_component_dtypes()
        return self

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        from bagel_robotics.inference.fast_exact import PromptLRUCache, fast_exact_enabled

        if fast_exact_enabled() and isinstance(prompt, str):
            cache = getattr(self, "_fast_prompt_cache", None)
            if cache is None:
                cache = PromptLRUCache(max_size=128)
                self._fast_prompt_cache = cache
            hit = cache.get(prompt)
            if hit is not None:
                return hit
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        out = (prompt_emb.to(device=self.device), mask)
        if fast_exact_enabled() and isinstance(prompt, str):
            self._fast_prompt_cache.put(prompt, out[0], out[1])
        return out

    def _append_proprio_to_context(
        self, context: torch.Tensor, context_mask: torch.Tensor, proprio: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return (context, context_mask)
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)
        proprio_mask = torch.ones(
            (context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device
        )
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(
        self, video_tensor: torch.Tensor, tiled: bool = False, tile_size=(30, 52), tile_stride=(15, 26)
    ) -> torch.Tensor:
        self._restore_auxiliary_component_dtypes()
        videos = [
            video_tensor[i].to(device=self.device, dtype=torch.float32)
            for i in range(video_tensor.shape[0])
        ]
        z = self.vae.encode(
            videos, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        )
        if isinstance(z, list):
            z = torch.stack(z)
        return z.to(device=self.device, dtype=self.torch_dtype)

    @torch.no_grad()
    def _encode_input_image_latents_tensor(
        self, input_image: torch.Tensor, tiled: bool = False, tile_size=(30, 52), tile_stride=(15, 26)
    ) -> torch.Tensor:
        self._restore_auxiliary_component_dtypes()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device, dtype=torch.float32)[0].unsqueeze(1)
        z = self.vae.encode(
            [image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        )
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z.to(device=self.device, dtype=self.torch_dtype)

    @torch.no_grad()
    def _encode_separate_condition_latents(
        self,
        condition_video: torch.Tensor,
        condition_observation_video: Optional[torch.Tensor] = None,
        tiled: bool = False,
    ) -> torch.Tensor:
        history_latents = self._encode_video_latents(condition_video, tiled=tiled)
        if condition_observation_video is None:
            return history_latents
        if condition_observation_video.ndim == 4:
            condition_observation_video = condition_observation_video.unsqueeze(0)
        if condition_observation_video.ndim != 5 or condition_observation_video.shape[1] != 3:
            raise ValueError(
                f"`condition_observation_video` must be [B,3,1,H,W], got {tuple(condition_observation_video.shape)}"
            )
        if condition_observation_video.shape[2] != 1:
            raise ValueError(f"Expected 1 observation frame, got T={condition_observation_video.shape[2]}")
        observation_latents = self._encode_video_latents(condition_observation_video, tiled=tiled)
        return torch.cat([history_latents, observation_latents], dim=2)

    @torch.no_grad()
    def _encode_clip_fea_from_video(self, video_tensor: torch.Tensor) -> torch.Tensor:
        self._restore_auxiliary_component_dtypes()
        if self.clip_encoder is None:
            raise ValueError("Wan2.1-I2V-14B requires CLIP image features (`clip_encoder`).")
        if video_tensor.ndim != 5:
            raise ValueError(f"`video_tensor` must be [B,C,T,H,W], got {tuple(video_tensor.shape)}")
        videos = [
            video_tensor[i].to(device=self.device, dtype=torch.float16)
            for i in range(video_tensor.shape[0])
        ]
        return self.clip_encoder(videos).to(device=self.device, dtype=self.torch_dtype)

    @torch.no_grad()
    def _encode_clip_fea_from_image(self, input_image: torch.Tensor) -> torch.Tensor:
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        video = input_image.to(device=self.device, dtype=torch.float16).unsqueeze(2)
        return self._encode_clip_fea_from_video(video)

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        action_visible_video_frames: Optional[int] = None,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        mask[video_seq_len:, video_seq_len:] = True
        visible_frames = (
            self.action_visible_video_frames
            if action_visible_video_frames is None
            else int(action_visible_video_frames)
        )
        visible_video_tokens = min(video_tokens_per_frame * visible_frames, video_seq_len)
        mask[video_seq_len:, :visible_video_tokens] = True
        return mask

    def _build_frozen_video_cache(
        self,
        latents: torch.Tensor,
        timestep_video: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        condition_latents: torch.Tensor,
        clip_fea: torch.Tensor,
        action_seq_len: int,
        fuse_vae_embedding_in_latents: bool = False,
        return_video_prediction: bool = False,
        action_visible_video_frames: Optional[int] = None,
        max_video_layers: Optional[int] = None,
    ):
        from bagel_robotics.inference.fast_exact import FastExactGraphEngine, fast_exact_enabled

        if self.training:
            raise RuntimeError("Frozen video K/V cache is only valid in eval mode.")
        visible_frames = (
            self.action_visible_video_frames
            if action_visible_video_frames is None
            else int(action_visible_video_frames)
        )
        _clip_ctx = getattr(self, "_fast_active_clip_ctx", (None, False))
        self._fast_active_clip_ctx = (None, False)
        if fast_exact_enabled():
            engine = getattr(self, "_fast_graph_engine", None)
            if engine is None:
                engine = FastExactGraphEngine(self)
                self._fast_graph_engine = engine
            if engine.can_accelerate_video_prefill(
                latents=latents,
                return_video_prediction=return_video_prediction,
                max_video_layers=max_video_layers,
            ):
                return engine.run_video_prefill(
                    latents=latents,
                    timestep_video=timestep_video,
                    context=context,
                    context_mask=context_mask,
                    condition_latents=condition_latents,
                    clip_fea=clip_fea,
                    action_seq_len=action_seq_len,
                    fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                    visible_frames=visible_frames,
                    clip_env_cache=_clip_ctx[0],
                    is_anchor_clip=bool(_clip_ctx[1]),
                )

        with torch.no_grad():
            video_pre = self.video_expert.pre_dit(
                x=latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                clip_fea=clip_fea,
                condition_latents=condition_latents,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=action_seq_len,
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
                action_visible_video_frames=visible_frames,
            )
            prefill_kwargs = {
                "video_tokens": video_pre["tokens"],
                "video_freqs": video_pre["freqs"],
                "video_t_mod": video_pre["t_mod"],
                "video_context_payload": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "video_attention_mask": attention_mask[:video_seq_len, :video_seq_len],
            }
            if return_video_prediction:
                video_kv_cache, final_video_tokens = self.mot.prefill_video_cache(
                    **prefill_kwargs, return_final_tokens=True
                )
                video_prediction = self.video_expert.post_dit(final_video_tokens, video_pre)
            else:
                video_kv_cache = self.mot.prefill_video_cache(
                    **prefill_kwargs, max_layers=max_video_layers
                )
                video_prediction = None

        if return_video_prediction:
            return (video_kv_cache, attention_mask, video_seq_len, video_prediction)
        return (video_kv_cache, attention_mask, video_seq_len)

    def _sample_action_video_latents(
        self,
        *,
        first_frame_latents: torch.Tensor,
        num_video_frames: int,
        generator: Optional[torch.Generator],
        rand_device: str,
    ) -> torch.Tensor:
        temporal_factor = int(self.vae.temporal_downsample_factor)
        latent_t = (num_video_frames - 1) // temporal_factor + 1
        batch_size, channels, _, latent_h, latent_w = first_frame_latents.shape
        return torch.randn(
            (batch_size, channels, latent_t, latent_h, latent_w),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        condition_video: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 10,
        sigma_shift: Optional[float] = 1.0,
        clip_condition_mode: str = "anchor",
        clip_current_weight: float = 0.0,
        _fast_selected_steps: Optional[list[int]] = None,
        _fast_vae_env_cache: Optional[dict[str, Any]] = None,
        _fast_clip_env_cache: Optional[dict[str, Any]] = None,
        seed: Optional[int] = None,
        video_seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        num_video_frames: int = 17,
        condition_observation_video: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        from bagel_robotics.inference.fast_exact import (
            FastExactGraphEngine,
            encode_vae_9frames_cached,
            fast_exact_enabled,
            fast_setup_cache_enabled,
        )

        del negative_prompt, text_cfg_scale
        if not fast_setup_cache_enabled() or self.training or not getattr(self, "_fast_eval_ready", False):
            self.eval()
            self._fast_eval_ready = True
        _is_anchor_clip = False

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`input_image` dims must be multiples of 16, got ({height},{width})")

        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        action_generator = (
            None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        )
        video_generator = (
            None
            if video_seed is None and seed is None
            else torch.Generator(device=rand_device).manual_seed(
                seed if video_seed is None else video_seed
            )
        )
        latents_action = torch.randn(
            (1, int(action_horizon), self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)

        if condition_video is None:
            condition_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
            clip_fea = self._encode_clip_fea_from_image(input_image)
        else:
            if condition_video.ndim == 4:
                condition_video = condition_video.unsqueeze(0)
            condition_video = condition_video.to(device=self.device, dtype=self.torch_dtype)
            if condition_observation_video is not None:
                if condition_observation_video.ndim == 4:
                    condition_observation_video = condition_observation_video.unsqueeze(0)
                condition_observation_video = condition_observation_video.to(
                    device=self.device, dtype=self.torch_dtype
                )
            if (
                fast_exact_enabled()
                and condition_observation_video is None
                and not tiled
                and _fast_selected_steps is not None
                and len(_fast_selected_steps) == 9
                and condition_video.shape[0] == 1
                and condition_video.shape[2] == 9
                and _fast_vae_env_cache is not None
            ):
                condition_latents = encode_vae_9frames_cached(
                    self, condition_video, _fast_selected_steps, _fast_vae_env_cache
                )
            else:
                condition_latents = self._encode_separate_condition_latents(
                    condition_video,
                    condition_observation_video=condition_observation_video,
                    tiled=tiled,
                )

            _clip_mode = str(clip_condition_mode or "anchor").strip().lower()
            if _clip_mode == "anchor":
                if fast_exact_enabled() and _fast_clip_env_cache is not None:
                    if "anchor_clip" not in _fast_clip_env_cache:
                        _fast_clip_env_cache["anchor_clip"] = self._encode_clip_fea_from_video(
                            condition_video[:, :, :1]
                        )
                    clip_fea = _fast_clip_env_cache["anchor_clip"]
                    _is_anchor_clip = True
                else:
                    clip_fea = self._encode_clip_fea_from_video(condition_video[:, :, :1])
            elif _clip_mode == "current":
                clip_fea = self._encode_clip_fea_from_video(condition_video[:, :, -1:])
            elif _clip_mode == "anchor_current_blend":
                _w = float(clip_current_weight)
                _anchor_frame = condition_video[:, :, :1]
                _curr_frame = condition_video[:, :, -1:]
                if fast_exact_enabled() and _fast_clip_env_cache is not None:
                    if "anchor_clip" not in _fast_clip_env_cache:
                        _fast_clip_env_cache["anchor_clip"] = self._encode_clip_fea_from_video(_anchor_frame)
                    _clip_anchor = _fast_clip_env_cache["anchor_clip"]
                else:
                    _clip_anchor = self._encode_clip_fea_from_video(_anchor_frame)
                if _w <= 0.0 or torch.equal(_anchor_frame, _curr_frame):
                    clip_fea = _clip_anchor
                    _is_anchor_clip = _fast_clip_env_cache is not None
                else:
                    _clip_curr = self._encode_clip_fea_from_video(_curr_frame)
                    clip_fea = ((1.0 - _w) * _clip_anchor + _w * _clip_curr).to(dtype=_clip_anchor.dtype)
            else:
                raise ValueError(f"Unsupported clip_condition_mode: {_clip_mode!r}")

        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))
        if prompt is not None:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("Either `prompt` or both `context` and `context_mask` are required.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context, context_mask=context_mask, proprio=proprio
            )

        latents_video = self._sample_action_video_latents(
            first_frame_latents=condition_latents[:, :, :1],
            num_video_frames=num_video_frames,
            generator=video_generator,
            rand_device=rand_device,
        )
        if fast_setup_cache_enabled():
            _tv_cache = getattr(self, "_fast_t_vid_cache", None)
            if _tv_cache is None:
                _tv_cache = {}
                self._fast_t_vid_cache = _tv_cache
            _tv_key = (
                int(latents_video.shape[0]),
                float(self.infer_video_scheduler.num_train_timesteps),
                condition_latents.dtype,
                str(self.device),
            )
            timestep_video = _tv_cache.get(_tv_key)
            if timestep_video is None:
                timestep_video = torch.full(
                    (latents_video.shape[0],),
                    float(self.infer_video_scheduler.num_train_timesteps),
                    dtype=condition_latents.dtype,
                    device=self.device,
                )
                _tv_cache[_tv_key] = timestep_video
        else:
            timestep_video = torch.full(
                (latents_video.shape[0],),
                float(self.infer_video_scheduler.num_train_timesteps),
                dtype=condition_latents.dtype,
                device=self.device,
            )

        self._fast_active_clip_ctx = (_fast_clip_env_cache, _is_anchor_clip)
        video_kv_cache, attention_mask, video_seq_len = self._build_frozen_video_cache(
            latents=latents_video,
            timestep_video=timestep_video,
            context=context,
            context_mask=context_mask,
            condition_latents=condition_latents,
            clip_fea=clip_fea,
            action_seq_len=latents_action.shape[1],
            fuse_vae_embedding_in_latents=fuse_flag,
        )

        if fast_setup_cache_enabled():
            _sc_cache = getattr(self, "_fast_schedule_cache", None)
            if _sc_cache is None:
                _sc_cache = {}
                self._fast_schedule_cache = _sc_cache
            _eff_shift = float(self.infer_action_scheduler.shift if sigma_shift is None else sigma_shift)
            _sc_key = (int(num_inference_steps), round(_eff_shift, 8), str(self.device), latents_action.dtype)
            _sc_hit = _sc_cache.get(_sc_key)
            if _sc_hit is None:
                _sc_hit = self.infer_action_scheduler.build_inference_schedule(
                    num_inference_steps=num_inference_steps,
                    device=self.device,
                    dtype=latents_action.dtype,
                    shift_override=sigma_shift,
                )
                _sc_cache[_sc_key] = _sc_hit
            infer_timesteps_action, infer_deltas_action = _sc_hit
        else:
            infer_timesteps_action, infer_deltas_action = (
                self.infer_action_scheduler.build_inference_schedule(
                    num_inference_steps=num_inference_steps,
                    device=self.device,
                    dtype=latents_action.dtype,
                    shift_override=sigma_shift,
                )
            )

        _action_fast_engine = getattr(self, "_fast_graph_engine", None) if fast_exact_enabled() else None
        if fast_exact_enabled() and _action_fast_engine is None:
            _action_fast_engine = FastExactGraphEngine(self)
            self._fast_graph_engine = _action_fast_engine
        if _action_fast_engine is not None and _action_fast_engine.can_accelerate_action_loop(
            latents_action=latents_action, clean_cache_kwargs={}
        ):
            latents_action = _action_fast_engine.run_action_euler_loop(
                latents_action=latents_action,
                infer_timesteps_action=infer_timesteps_action,
                infer_deltas_action=infer_deltas_action,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
        else:
            for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
                timestep_action = step_t_action.unsqueeze(0).to(
                    dtype=latents_action.dtype, device=self.device
                )
                pred_action = self._predict_action_noise_with_cache(
                    latents_action=latents_action,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                )
                latents_action = self.infer_action_scheduler.step(
                    pred_action, step_delta_action, latents_action
                )
            del video_kv_cache
        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }
