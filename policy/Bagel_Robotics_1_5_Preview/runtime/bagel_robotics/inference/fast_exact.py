"""CUDA graph execution and inference caches for the RoboDojo policy."""
from __future__ import annotations

from collections import OrderedDict
import os
from typing import Any, Optional

from einops import rearrange
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as transforms_F

from bagel_robotics.episode import fast_exact_enabled, is_history_step_reachable


def _subflag_disabled(env_name: str) -> bool:
    return os.environ.get(env_name, "0").strip().lower() in {"1", "true", "yes", "on"}


def fast_inference_context():
    """Return `torch.inference_mode()` when fast_exact is active (unless disabled via sub-flag), else `torch.no_grad()`."""
    if fast_exact_enabled() and not _subflag_disabled("BAGEL_FAST_NO_INFER_MODE"):
        return torch.inference_mode()
    return torch.no_grad()


def fast_setup_cache_enabled() -> bool:
    return fast_exact_enabled() and not _subflag_disabled("BAGEL_FAST_NO_SETUP_CACHE")


def fast_batch_obs_enabled() -> bool:
    return fast_exact_enabled() and not _subflag_disabled("BAGEL_FAST_NO_BATCH_OBS")


def cpu_bf16_normalized_to_uint8(condition_fp32_cpu: torch.Tensor) -> torch.Tensor:
    """Bit-exact CPU equivalent of `_normalized_to_uint8(condition.to(device='cuda', dtype=torch.bfloat16))`."""
    frame = condition_fp32_cpu.detach().to(dtype=torch.bfloat16).to(dtype=torch.float32)
    if frame.ndim == 4:
        if frame.shape[0] != 1:
            raise ValueError(f"Expected one image batch, got {tuple(condition_fp32_cpu.shape)}")
        frame = frame[0]
    if frame.ndim != 3 or frame.shape[0] != 3:
        raise ValueError(f"Expected normalized [3,H,W], got {tuple(condition_fp32_cpu.shape)}")
    return frame.clamp(-1, 1).add(1.0).mul(127.5).round().to(torch.uint8).contiguous()


def cpu_bf16_normalized_to_uint8_batch(conditions_fp32_cpu: torch.Tensor) -> torch.Tensor:
    """Vectorized `[K, 3, H, W]` bit-exact CPU equivalent of per-frame `_normalized_to_uint8(bf16)`."""
    if conditions_fp32_cpu.ndim != 4 or conditions_fp32_cpu.shape[1] != 3:
        raise ValueError(f"Expected normalized [K,3,H,W], got {tuple(conditions_fp32_cpu.shape)}")
    frames = conditions_fp32_cpu.detach().to(dtype=torch.bfloat16).to(dtype=torch.float32)
    return frames.clamp(-1, 1).add(1.0).mul(127.5).round().to(torch.uint8).contiguous()


def _rgb_to_chw_float01(image: Any, fallback_as_uint8_hwc) -> torch.Tensor:
    arr = np.asarray(image)
    if (
        arr.dtype == np.uint8
        and arr.ndim == 3
        and arr.shape[2] == 3
        and arr.flags.c_contiguous
        and arr.flags.writeable
    ):
        t = torch.from_numpy(arr)
    else:
        t = torch.from_numpy(np.array(fallback_as_uint8_hwc(arr), copy=True))
    return t.permute(2, 0, 1).to(torch.float32).div_(255.0)


def compose_tshape_batch_cpu(
    observations: list[dict[str, Any]],
    fallback_as_uint8_hwc,
    *,
    video_size: tuple[int, int] = (240, 416),
) -> torch.Tensor:
    """Bit-exact batched `[K, 3, 240, 416]` T-shape multi-camera composition on CPU (`max_abs_diff == 0.0`)."""
    target_size = (int(video_size[0]), int(video_size[1]))
    if target_size != (240, 416):
        raise ValueError(f"Expected (240, 416) for robodojo_tshape batch path, got {target_size}")
    heads: list[torch.Tensor] = []
    lefts: list[torch.Tensor] = []
    rights: list[torch.Tensor] = []
    for obs in observations:
        imgs = obs["observation"]
        heads.append(_rgb_to_chw_float01(imgs["head_camera"]["rgb"], fallback_as_uint8_hwc))
        lefts.append(_rgb_to_chw_float01(imgs["left_camera"]["rgb"], fallback_as_uint8_hwc))
        rights.append(_rgb_to_chw_float01(imgs["right_camera"]["rgb"], fallback_as_uint8_hwc))

    head_batch = transforms_F.resize(
        torch.stack(heads, dim=0),
        size=[480, 640],
        interpolation=transforms_F.InterpolationMode.BILINEAR,
        antialias=True,
    )
    left_batch = transforms_F.resize(
        torch.stack(lefts, dim=0),
        size=[240, 240],
        interpolation=transforms_F.InterpolationMode.BILINEAR,
        antialias=True,
    )
    right_batch = transforms_F.resize(
        torch.stack(rights, dim=0),
        size=[240, 240],
        interpolation=transforms_F.InterpolationMode.BILINEAR,
        antialias=True,
    )
    raw_layout = torch.cat([head_batch, torch.cat([left_batch, right_batch], dim=2)], dim=3)
    cond = transforms_F.resize(
        raw_layout,
        size=list(target_size),
        interpolation=transforms_F.InterpolationMode.BILINEAR,
        antialias=True,
    )
    return cond.mul(2.0).sub(1.0).contiguous()


def _clone_feat_map(feat_map: list[Any]) -> list[Any]:
    return [None if item is None else (item if isinstance(item, str) else item.clone()) for item in feat_map]


def encode_vae_9frames_cached(
    model: Any,
    condition_video: torch.Tensor,
    selected_steps: list[int],
    vae_env_cache: dict[str, Any],
) -> torch.Tensor:
    """Bit-exact causal 3D WanVideoVAE encoding of 9 history frames `[1, 3, 9, H, W]` with prefix cache + CUDAGraphs."""
    if not getattr(model, "_aux_dtypes_ready", False):
        model._restore_auxiliary_component_dtypes()
        model._aux_dtypes_ready = True

    engine = getattr(model, "_fast_graph_engine", None)
    if engine is None:
        engine = FastExactGraphEngine(model)
        model._fast_graph_engine = engine
    return engine.encode_vae_9frames(condition_video, selected_steps, vae_env_cache)


class FastExactGraphEngine:
    """Manages static CUDA Graphs for WanVideoVAE chunks, WanVideoDiT prefill (+ CLIP K/V), and ActionDiT Euler loop."""

    def __init__(self, model: Any):
        self.model = model
        self._vae_c1_graphs: dict[tuple, dict[str, Any]] = {}
        self._vae_c2_graphs: dict[tuple, dict[str, Any]] = {}
        self._video_graphs: dict[tuple, dict[str, Any]] = {}
        self._action_graphs: dict[tuple, dict[str, Any]] = {}
        self._freqs_on_gpu = False
        self._capture_streams: list[torch.cuda.Stream] = []
        self._token_seq = 0

    def next_token(self) -> int:
        self._token_seq += 1
        return self._token_seq

    def _new_persistent_stream(self, device: torch.device) -> torch.cuda.Stream:
        s = torch.cuda.Stream(device=device)
        self._capture_streams.append(s)
        return s

    def _ensure_gpu_freqs(self) -> None:
        if self._freqs_on_gpu:
            return
        dev = self.model.device
        with torch.inference_mode(False):
            a_exp = self.model.action_expert
            if isinstance(a_exp.freqs, torch.Tensor) and a_exp.freqs.device != dev:
                a_exp.freqs = a_exp.freqs.detach().to(dev)
            v_exp = self.model.video_expert
            if isinstance(v_exp.freqs, tuple):
                v_exp.freqs = tuple(f.detach().to(dev) if f.device != dev else f for f in v_exp.freqs)
        self._freqs_on_gpu = True

    def _run_vae_chunk1_graphed(
        self,
        vid4_src: torch.Tensor,
        snap0: list[Any],
        snap0_token: int,
    ) -> tuple[torch.Tensor, list[Any]]:
        dev = self.model.device
        vae_m = self.model.vae.model
        key = (tuple(vid4_src.shape), str(dev))
        entry = self._vae_c1_graphs.get(key)
        if entry is None:
            s_vid4 = torch.empty(tuple(vid4_src.shape), device=dev, dtype=torch.float32)
            s_vid4.copy_(vid4_src)
            s_in_cache = _clone_feat_map(snap0)

            def _c1_step():
                work_cache = list(s_in_cache)
                idx_box = [0]
                out1, work_cache, _ = vae_m.encoder(s_vid4, feat_cache=work_cache, feat_idx=idx_box)
                return out1, work_cache

            torch.cuda.synchronize()
            stream = self._new_persistent_stream(dev)
            stream.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _ = _c1_step()
            torch.cuda.current_stream(device=dev).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_out1, static_out_cache = _c1_step()
            torch.cuda.synchronize()

            entry = {
                "graph": graph,
                "stream": stream,
                "s_vid4": s_vid4,
                "s_in_cache": s_in_cache,
                "out1": static_out1,
                "out_cache": static_out_cache,
                "loaded_snap0_token": snap0_token,
            }
            self._vae_c1_graphs[key] = entry
            entry["graph"].replay()
        else:
            if entry["loaded_snap0_token"] != snap0_token:
                for dst, src in zip(entry["s_in_cache"], snap0):
                    if dst is not None and src is not None:
                        dst.copy_(src)
                entry["loaded_snap0_token"] = snap0_token
            entry["s_vid4"].copy_(vid4_src)
            entry["graph"].replay()

        return entry["out1"].clone(), _clone_feat_map(entry["out_cache"])

    def _run_vae_chunk2_graphed(
        self,
        vid4_src: torch.Tensor,
        out0: torch.Tensor,
        out1: torch.Tensor,
        snap1: list[Any],
        pair_token: tuple[int, int],
    ) -> torch.Tensor:
        dev = self.model.device
        target_dtype = self.model.torch_dtype
        vae = self.model.vae
        vae_m = vae.model
        key = (tuple(vid4_src.shape), target_dtype, str(dev))
        entry = self._vae_c2_graphs.get(key)
        if entry is None:
            s_vid4 = torch.empty(tuple(vid4_src.shape), device=dev, dtype=torch.float32)
            s_vid4.copy_(vid4_src)
            s_out0 = out0.clone()
            s_out1 = out1.clone()
            s_in_cache = _clone_feat_map(snap1)
            scale = vae.scale
            if isinstance(scale[0], torch.Tensor):
                s0 = scale[0].to(dtype=torch.float32, device=dev).view(1, vae.z_dim, 1, 1, 1)
                s1 = scale[1].to(dtype=torch.float32, device=dev).view(1, vae.z_dim, 1, 1, 1)
            else:
                sc = scale.to(dtype=torch.float32, device=dev)
                s0 = sc[0]
                s1 = sc[1]

            def _c2_step() -> torch.Tensor:
                work_cache = list(s_in_cache)
                idx_box = [0]
                out2, _, _ = vae_m.encoder(s_vid4, feat_cache=work_cache, feat_idx=idx_box)
                out_all = torch.cat([s_out0, s_out1, out2], dim=2)
                mu, _ = vae_m.conv1(out_all).chunk(2, dim=1)
                mu = (mu - s0) * s1
                return mu.to(dtype=target_dtype)

            torch.cuda.synchronize()
            stream = self._new_persistent_stream(dev)
            stream.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _ = _c2_step()
            torch.cuda.current_stream(device=dev).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_mu = _c2_step()
            torch.cuda.synchronize()

            entry = {
                "graph": graph,
                "stream": stream,
                "s_vid4": s_vid4,
                "s_out0": s_out0,
                "s_out1": s_out1,
                "s_in_cache": s_in_cache,
                "out": static_mu,
                "loaded_pair_token": pair_token,
                "keepalive": (s0, s1),
            }
            self._vae_c2_graphs[key] = entry
            entry["graph"].replay()
        else:
            if entry["loaded_pair_token"] != pair_token:
                entry["s_out0"].copy_(out0)
                entry["s_out1"].copy_(out1)
                for dst, src in zip(entry["s_in_cache"], snap1):
                    if dst is not None and src is not None:
                        dst.copy_(src)
                entry["loaded_pair_token"] = pair_token
            entry["s_vid4"].copy_(vid4_src)
            entry["graph"].replay()

        return entry["out"].clone()

    def encode_vae_9frames(
        self,
        condition_video: torch.Tensor,
        selected_steps: list[int],
        vae_env_cache: dict[str, Any],
    ) -> torch.Tensor:
        dev = self.model.device
        vae = self.model.vae
        vae_m = vae.model
        use_vae_cg = (
            fast_exact_enabled()
            and not _subflag_disabled("BAGEL_FAST_NO_VAE_CG")
            and not self.model.training
            and condition_video.is_cuda
        )

        # Chunk 0: frame 0 (step-0 episode anchor, constant throughout episode)
        if "out0" in vae_env_cache and selected_steps[0] == 0:
            out0 = vae_env_cache["out0"]
            snap0 = vae_env_cache["snap0"]
            snap0_token = int(vae_env_cache["snap0_token"])
        else:
            f0_fp32 = condition_video[:, :, :1, :, :].to(device=dev, dtype=torch.float32)
            vae_m.clear_cache()
            vae_m._enc_conv_idx = [0]
            out0, vae_m._enc_feat_map, vae_m._enc_conv_idx = vae_m.encoder(
                f0_fp32, feat_cache=vae_m._enc_feat_map, feat_idx=vae_m._enc_conv_idx
            )
            snap0 = _clone_feat_map(vae_m._enc_feat_map)
            snap0_token = self.next_token()
            if selected_steps[0] == 0:
                vae_env_cache["out0"] = out0
                vae_env_cache["snap0"] = snap0
                vae_env_cache["snap0_token"] = snap0_token

        # Chunk 1: frames 1..4 (selected_steps[1:5])
        chunk1_key = tuple(int(s) for s in selected_steps[1:5])
        if vae_env_cache.get("chunk1_key") == chunk1_key and "out1" in vae_env_cache:
            out1 = vae_env_cache["out1"]
            snap1 = vae_env_cache["snap1"]
            snap1_token = int(vae_env_cache["snap1_token"])
        else:
            if use_vae_cg:
                out1, snap1 = self._run_vae_chunk1_graphed(
                    condition_video[:, :, 1:5, :, :], snap0, snap0_token
                )
            else:
                f1_fp32 = condition_video[:, :, 1:5, :, :].to(device=dev, dtype=torch.float32)
                vae_m._enc_feat_map = _clone_feat_map(snap0)
                vae_m._enc_conv_idx = [0]
                out1, vae_m._enc_feat_map, vae_m._enc_conv_idx = vae_m.encoder(
                    f1_fp32, feat_cache=vae_m._enc_feat_map, feat_idx=vae_m._enc_conv_idx
                )
                snap1 = _clone_feat_map(vae_m._enc_feat_map)
            snap1_token = self.next_token()
            vae_env_cache["chunk1_key"] = chunk1_key
            vae_env_cache["out1"] = out1
            vae_env_cache["snap1"] = snap1
            vae_env_cache["snap1_token"] = snap1_token

        # Chunk 2: frames 5..8 (selected_steps[5:9]) + conv1 + scale
        if use_vae_cg:
            return self._run_vae_chunk2_graphed(
                condition_video[:, :, 5:9, :, :],
                out0,
                out1,
                snap1,
                (snap0_token, snap1_token),
            )

        f2_fp32 = condition_video[:, :, 5:9, :, :].to(device=dev, dtype=torch.float32)
        vae_m._enc_feat_map = _clone_feat_map(snap1)
        vae_m._enc_conv_idx = [0]
        out2, vae_m._enc_feat_map, vae_m._enc_conv_idx = vae_m.encoder(
            f2_fp32, feat_cache=vae_m._enc_feat_map, feat_idx=vae_m._enc_conv_idx
        )
        out_all = torch.cat([out0, out1, out2], dim=2)
        mu, _ = vae_m.conv1(out_all).chunk(2, dim=1)
        scale = vae.scale
        if isinstance(scale[0], torch.Tensor):
            s0 = scale[0].to(dtype=mu.dtype, device=mu.device).view(1, vae.z_dim, 1, 1, 1)
            s1 = scale[1].to(dtype=mu.dtype, device=mu.device).view(1, vae.z_dim, 1, 1, 1)
            mu = (mu - s0) * s1
        else:
            sc = scale.to(dtype=mu.dtype, device=mu.device)
            mu = (mu - sc[0]) * sc[1]
        return mu.to(device=dev, dtype=self.model.torch_dtype)

    def can_accelerate_video_prefill(
        self,
        *,
        latents: torch.Tensor,
        return_video_prediction: bool,
        max_video_layers: Optional[int],
    ) -> bool:
        if not fast_exact_enabled() or _subflag_disabled("BAGEL_FAST_NO_VID_CG") or self.model.training:
            return False
        if return_video_prediction or max_video_layers is not None:
            return False
        if self.model.mot.use_video_tokens or self.model.mot.use_fixed_video_layers is not None:
            return False
        if latents.shape[0] != 1 or not latents.is_cuda:
            return False
        if any(getattr(b, "compact_cache_block", False) for b in self.model.video_expert.blocks):
            return False
        return True

    def run_video_prefill(
        self,
        *,
        latents: torch.Tensor,
        timestep_video: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        condition_latents: torch.Tensor,
        clip_fea: torch.Tensor,
        action_seq_len: int,
        fuse_vae_embedding_in_latents: bool,
        visible_frames: int,
        clip_env_cache: Optional[dict[str, Any]] = None,
        is_anchor_clip: bool = False,
    ) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, int]:
        from bagel_robotics.model.video_dit import (
            flash_attention,
            modulate,
            rope_apply,
            sinusoidal_embedding_1d,
        )

        self._ensure_gpu_freqs()
        model = self.model
        v_exp = model.video_expert
        use_clip_kv_cache = (
            not _subflag_disabled("BAGEL_FAST_NO_CLIP_KV_CACHE")
            and all(hasattr(b.cross_attn, "k_img") for b in v_exp.blocks[:-1])
        )
        key = (
            tuple(latents.shape),
            tuple(condition_latents.shape),
            tuple(context.shape),
            tuple(clip_fea.shape),
            int(action_seq_len),
            int(visible_frames),
            bool(fuse_vae_embedding_in_latents),
            bool(use_clip_kv_cache),
            latents.dtype,
        )
        entry = self._video_graphs.get(key)
        if entry is None:
            dev = latents.device
            s_lat = latents.clone()
            s_t = timestep_video.clone()
            s_ctx = context.clone()
            s_mask = context_mask.clone()
            s_cond = condition_latents.clone()
            s_clip = clip_fea.clone()

            vp0 = v_exp.pre_dit(
                x=s_lat,
                timestep=s_t,
                context=s_ctx,
                context_mask=s_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                clip_fea=s_clip,
                condition_latents=s_cond,
            )
            v_seq = int(vp0["tokens"].shape[1])
            f_g, h_g, w_g = vp0["meta"]["grid_size"]
            batch_size = int(vp0["meta"]["batch_size"])
            v_freqs = (
                torch.cat(
                    [
                        v_exp.freqs[0][:f_g].view(f_g, 1, 1, -1).expand(f_g, h_g, w_g, -1),
                        v_exp.freqs[1][:h_g].view(1, h_g, 1, -1).expand(f_g, h_g, w_g, -1),
                        v_exp.freqs[2][:w_g].view(1, 1, w_g, -1).expand(f_g, h_g, w_g, -1),
                    ],
                    dim=-1,
                )
                .reshape(v_seq, 1, -1)
                .to(dev)
            )
            joint_mask = model._build_mot_attention_mask(
                video_seq_len=v_seq,
                action_seq_len=action_seq_len,
                video_tokens_per_frame=int(vp0["meta"]["tokens_per_frame"]),
                device=dev,
                action_visible_video_frames=visible_frames,
            )
            v_self_mask = joint_mask[:v_seq, :v_seq]
            n_layers = len(v_exp.blocks)
            t_dtype = v_exp.text_embedding[0].weight.dtype

            clip_kv_graph = None
            clip_stream = None
            s_k_img: list[torch.Tensor] = []
            s_v_img: list[torch.Tensor] = []
            image_mask_static = torch.ones((batch_size, 257), dtype=torch.bool, device=s_mask.device)

            if use_clip_kv_cache:
                s_k_img = [
                    torch.empty(
                        (batch_size, 257, v_exp.blocks[li].cross_attn.attn_hidden_dim),
                        device=dev,
                        dtype=t_dtype,
                    )
                    for li in range(n_layers - 1)
                ]
                s_v_img = [
                    torch.empty(
                        (batch_size, 257, v_exp.blocks[li].cross_attn.attn_hidden_dim),
                        device=dev,
                        dtype=t_dtype,
                    )
                    for li in range(n_layers - 1)
                ]

                def _clip_kv_step() -> None:
                    img_ctx = v_exp.img_emb(s_clip.to(device=dev, dtype=t_dtype))
                    for li in range(n_layers - 1):
                        ca = v_exp.blocks[li].cross_attn
                        s_k_img[li].copy_(ca.norm_k_img(ca.k_img(img_ctx)))
                        s_v_img[li].copy_(ca.v_img(img_ctx))

                torch.cuda.synchronize()
                clip_stream = self._new_persistent_stream(dev)
                clip_stream.wait_stream(torch.cuda.current_stream(device=dev))
                with torch.cuda.stream(clip_stream):
                    for _ in range(2):
                        _clip_kv_step()
                torch.cuda.current_stream(device=dev).wait_stream(clip_stream)
                clip_kv_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(clip_kv_graph, stream=clip_stream):
                    _clip_kv_step()
                torch.cuda.synchronize()

            def _prefill_step() -> list[dict[str, torch.Tensor]]:
                if use_clip_kv_cache:
                    x_in = s_lat
                    if x_in.shape[1] == v_exp.out_dim:
                        y_cond = v_exp._build_condition(x_in, s_cond)
                        x_in = torch.cat([x_in, y_cond], dim=1)
                    x_patch = v_exp.patchify(x_in)
                    vx = rearrange(x_patch, "b c f h w -> b (f h w) c").contiguous()

                    tw = v_exp.time_embedding[0].weight
                    t_in = sinusoidal_embedding_1d(v_exp.freq_dim, s_t).to(
                        device=tw.device, dtype=tw.dtype
                    )
                    t_emb = v_exp.time_embedding(t_in)
                    t_mod = v_exp.time_projection(t_emb).unflatten(1, (6, v_exp.hidden_dim))

                    text_context = v_exp.text_embedding(s_ctx)
                    combined_mask = torch.cat(
                        [image_mask_static, s_mask.to(dtype=torch.bool, device=s_mask.device)],
                        dim=1,
                    )
                    ctx_mask_4d = combined_mask.unsqueeze(1).expand(-1, v_seq, -1).unsqueeze(1)
                    text_mask_4d = ctx_mask_4d[..., 257:]

                    out_kv: list[dict[str, torch.Tensor]] = []
                    for li in range(n_layers - 1):
                        blk = v_exp.blocks[li]
                        q_l, k_l, v_l, rx, gm, shm, scm, gmlp, _ = model.mot._build_expert_attention_io(
                            v_exp, blk, vx, v_freqs, t_mod
                        )
                        mx = model.mot._mixed_attention(
                            q_l, k_l, v_l, v_self_mask, num_heads=v_exp.num_heads
                        )
                        out_kv.append({"k": k_l, "v": v_l})
                        x_mid = blk.gate(rx, gm, blk.self_attn.o(mx))
                        ca = blk.cross_attn
                        q_c = ca.norm_q(ca.q(blk.norm3(x_mid)))
                        img_x = flash_attention(q_c, s_k_img[li], s_v_img[li], ca.num_heads)
                        k_t = ca.norm_k(ca.k(text_context))
                        v_t = ca.v(text_context)
                        txt_x = flash_attention(q_c, k_t, v_t, ca.num_heads, ctx_mask=text_mask_4d)
                        x_mid = x_mid + ca.o(txt_x + img_x)
                        vx = blk.gate(x_mid, gmlp, blk.ffn(modulate(blk.norm2(x_mid), shm, scm)))
                else:
                    vp = v_exp.pre_dit(
                        x=s_lat,
                        timestep=s_t,
                        context=s_ctx,
                        context_mask=s_mask,
                        action=None,
                        fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                        clip_fea=s_clip,
                        condition_latents=s_cond,
                    )
                    vx = vp["tokens"]
                    t_mod = vp["t_mod"]
                    vcp = {"context": vp["context"], "mask": vp["context_mask"]}
                    out_kv = []
                    for li in range(n_layers - 1):
                        blk = v_exp.blocks[li]
                        q_l, k_l, v_l, rx, gm, shm, scm, gmlp, ugc = model.mot._build_expert_attention_io(
                            v_exp, blk, vx, vp["freqs"], t_mod
                        )
                        mx = model.mot._mixed_attention(
                            q_l, k_l, v_l, v_self_mask, num_heads=v_exp.num_heads
                        )
                        out_kv.append({"k": k_l, "v": v_l})
                        vx = model.mot._apply_post_with_optional_checkpoint(
                            blk, rx, gm, shm, scm, gmlp, ugc, mx, vcp
                        )

                # Terminal layer (layer 39): ActionDiT only reads K and V; post-attn/cross-attn/FFN are unused dead work!
                b_last = v_exp.blocks[n_layers - 1]
                sh_l, sc_l, _, _, _, _ = model.mot._split_modulation(b_last, t_mod)
                a_last = modulate(b_last.norm1(vx), sh_l, sc_l)
                k_last = rope_apply(
                    b_last.self_attn.norm_k(b_last.self_attn.k(a_last)), v_freqs, b_last.num_heads
                )
                v_last = b_last.self_attn.v(a_last)
                out_kv.append({"k": k_last, "v": v_last})
                return out_kv

            torch.cuda.synchronize()
            stream = self._new_persistent_stream(dev)
            stream.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _ = _prefill_step()
            torch.cuda.current_stream(device=dev).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_out_kv = _prefill_step()
            torch.cuda.synchronize()

            entry = {
                "graph": graph,
                "stream": stream,
                "clip_kv_graph": clip_kv_graph,
                "clip_stream": clip_stream,
                "use_clip_kv_cache": use_clip_kv_cache,
                "s_lat": s_lat,
                "s_t": s_t,
                "s_ctx": s_ctx,
                "s_mask": s_mask,
                "s_cond": s_cond,
                "s_clip": s_clip,
                "s_k_img": s_k_img,
                "s_v_img": s_v_img,
                "loaded_clip_kv_token": -1,
                "out_kv": static_out_kv,
                "joint_mask": joint_mask,
                "v_self_mask": v_self_mask,
                "v_seq": v_seq,
                "keepalive": (v_freqs, image_mask_static, s_k_img, s_v_img),
            }
            self._video_graphs[key] = entry

        if entry["use_clip_kv_cache"]:
            if is_anchor_clip and clip_env_cache is not None:
                tok = clip_env_cache.get("anchor_kv_token")
                if tok is None:
                    entry["s_clip"].copy_(clip_fea)
                    entry["clip_kv_graph"].replay()
                    tok = self.next_token()
                    clip_env_cache["anchor_kv_token"] = tok
                    clip_env_cache["anchor_k_img"] = [t.clone() for t in entry["s_k_img"]]
                    clip_env_cache["anchor_v_img"] = [t.clone() for t in entry["s_v_img"]]
                    entry["loaded_clip_kv_token"] = tok
                elif entry["loaded_clip_kv_token"] != tok:
                    for dst, src in zip(entry["s_k_img"], clip_env_cache["anchor_k_img"]):
                        dst.copy_(src)
                    for dst, src in zip(entry["s_v_img"], clip_env_cache["anchor_v_img"]):
                        dst.copy_(src)
                    entry["loaded_clip_kv_token"] = tok
            else:
                entry["s_clip"].copy_(clip_fea)
                entry["clip_kv_graph"].replay()
                entry["loaded_clip_kv_token"] = self.next_token()
        else:
            entry["s_clip"].copy_(clip_fea)

        entry["s_lat"].copy_(latents)
        entry["s_t"].copy_(timestep_video)
        entry["s_ctx"].copy_(context)
        entry["s_mask"].copy_(context_mask)
        entry["s_cond"].copy_(condition_latents)
        entry["graph"].replay()

        return entry["out_kv"], entry["joint_mask"], entry["v_seq"]

    def can_accelerate_action_loop(
        self,
        *,
        latents_action: torch.Tensor,
        clean_cache_kwargs: dict[str, Any],
    ) -> bool:
        if not fast_exact_enabled() or _subflag_disabled("BAGEL_FAST_NO_ACT_CG") or self.model.training:
            return False
        if clean_cache_kwargs:
            return False
        if getattr(self.model, "action_video_timestep_cutoff", None) is not None:
            return False
        if getattr(self.model, "action_clean_first_frame_timestep_cutoff", None) is not None:
            return False
        if self.model.mot.use_video_tokens or self.model.mot.use_fixed_video_layers is not None:
            return False
        if latents_action.shape[0] != 1 or not latents_action.is_cuda:
            return False
        return True

    def run_action_euler_loop(
        self,
        *,
        latents_action: torch.Tensor,
        infer_timesteps_action: torch.Tensor,
        infer_deltas_action: torch.Tensor,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        from bagel_robotics.model.video_dit import (
            modulate,
            rope_apply,
            sinusoidal_embedding_1d,
        )

        self._ensure_gpu_freqs()
        eff_shift = float(self.model.infer_action_scheduler.shift if sigma_shift is None else sigma_shift)
        a_seq = int(latents_action.shape[1])
        v_seq = int(video_seq_len)
        key = (
            int(num_inference_steps),
            round(eff_shift, 8),
            a_seq,
            int(context.shape[1]),
            v_seq,
            latents_action.dtype,
        )
        entry = self._action_graphs.get(key)
        if entry is None:
            model = self.model
            a_exp = model.action_expert
            n_layers = len(a_exp.blocks)
            s_act_in = latents_action.clone()
            s_ctx = context.clone()
            s_ctx_mask = context_mask.clone()
            s_kv = [{"k": lc["k"].clone(), "v": lc["v"].clone()} for lc in video_kv_cache]
            s_attn_mask = attention_mask.clone()

            ts_gpu = [
                st_a.unsqueeze(0).to(dtype=s_act_in.dtype, device=model.device)
                for st_a in infer_timesteps_action
            ]
            dl_gpu = [
                dl_a.to(dtype=s_act_in.dtype, device=model.device)
                if isinstance(dl_a, torch.Tensor)
                else dl_a
                for dl_a in infer_deltas_action
            ]
            a_freqs = a_exp.freqs[:a_seq].view(a_seq, 1, -1)
            act_mask_4d = s_attn_mask[v_seq : v_seq + a_seq, : v_seq + a_seq].unsqueeze(0).unsqueeze(0).to(torch.bool)

            k_bufs = [
                torch.empty(
                    (1, a_exp.num_heads, v_seq + a_seq, a_exp.attn_head_dim),
                    device=model.device,
                    dtype=s_act_in.dtype,
                )
                for _ in range(n_layers)
            ]
            v_bufs = [
                torch.empty(
                    (1, a_exp.num_heads, v_seq + a_seq, a_exp.attn_head_dim),
                    device=model.device,
                    dtype=s_act_in.dtype,
                )
                for _ in range(n_layers)
            ]
            cross_k_bufs = [
                torch.empty(
                    (1, a_exp.num_heads, s_ctx.shape[1], a_exp.attn_head_dim),
                    device=model.device,
                    dtype=s_act_in.dtype,
                )
                for _ in range(n_layers)
            ]
            cross_v_bufs = [
                torch.empty(
                    (1, a_exp.num_heads, s_ctx.shape[1], a_exp.attn_head_dim),
                    device=model.device,
                    dtype=s_act_in.dtype,
                )
                for _ in range(n_layers)
            ]

            def _euler_loop() -> torch.Tensor:
                ctx_e = a_exp.text_embedding(s_ctx)
                ctx_mask_4d = s_ctx_mask.unsqueeze(1).expand(-1, a_seq, -1).unsqueeze(1).to(torch.bool)
                for l_i, blk in enumerate(a_exp.blocks):
                    k_bufs[l_i][:, :, :v_seq, :].copy_(
                        rearrange(s_kv[l_i]["k"], "b s (n d) -> b n s d", n=a_exp.num_heads)
                    )
                    v_bufs[l_i][:, :, :v_seq, :].copy_(
                        rearrange(s_kv[l_i]["v"], "b s (n d) -> b n s d", n=a_exp.num_heads)
                    )
                    ck = blk.cross_attn.norm_k(blk.cross_attn.k(ctx_e))
                    cv = blk.cross_attn.v(ctx_e)
                    cross_k_bufs[l_i].copy_(rearrange(ck, "b s (n d) -> b n s d", n=a_exp.num_heads))
                    cross_v_bufs[l_i].copy_(rearrange(cv, "b s (n d) -> b n s d", n=a_exp.num_heads))

                ca = s_act_in
                tw = a_exp.time_embedding[0].weight
                for ta, dl_a in zip(ts_gpu, dl_gpu):
                    t_in = sinusoidal_embedding_1d(a_exp.freq_dim, ta).to(device=tw.device, dtype=tw.dtype)
                    t_emb = a_exp.time_embedding(t_in)
                    t_mod = a_exp.time_projection(t_emb).unflatten(1, (6, a_exp.hidden_dim))
                    x = a_exp.action_encoder(ca)
                    for l_i, blk in enumerate(a_exp.blocks):
                        sh_msa, sc_msa, g_msa, sh_m, sc_m, g_m = model.mot._split_modulation(blk, t_mod)
                        ain = modulate(blk.norm1(x), sh_msa, sc_msa)
                        qa = rope_apply(blk.self_attn.norm_q(blk.self_attn.q(ain)), a_freqs, blk.num_heads)
                        ka = rope_apply(blk.self_attn.norm_k(blk.self_attn.k(ain)), a_freqs, blk.num_heads)
                        va = blk.self_attn.v(ain)
                        qa_h = rearrange(qa, "b s (n d) -> b n s d", n=blk.num_heads)
                        k_bufs[l_i][:, :, v_seq:, :].copy_(
                            rearrange(ka, "b s (n d) -> b n s d", n=blk.num_heads)
                        )
                        v_bufs[l_i][:, :, v_seq:, :].copy_(
                            rearrange(va, "b s (n d) -> b n s d", n=blk.num_heads)
                        )
                        sa_out = rearrange(
                            F.scaled_dot_product_attention(
                                qa_h, k_bufs[l_i], v_bufs[l_i], attn_mask=act_mask_4d
                            ),
                            "b n s d -> b s (n d)",
                        )
                        x = blk.gate(x, g_msa, blk.self_attn.o(sa_out))
                        qc = rearrange(
                            blk.cross_attn.norm_q(blk.cross_attn.q(blk.norm3(x))),
                            "b s (n d) -> b n s d",
                            n=blk.num_heads,
                        )
                        ca_out = rearrange(
                            F.scaled_dot_product_attention(
                                qc, cross_k_bufs[l_i], cross_v_bufs[l_i], attn_mask=ctx_mask_4d
                            ),
                            "b n s d -> b s (n d)",
                        )
                        x = x + blk.cross_attn.o(ca_out)
                        x = blk.gate(x, g_m, blk.ffn(modulate(blk.norm2(x), sh_m, sc_m)))
                    pa = a_exp.head(x)
                    ca = model.infer_action_scheduler.step(pa, dl_a, ca)
                return ca

            torch.cuda.synchronize()
            stream = self._new_persistent_stream(s_act_in.device)
            stream.wait_stream(torch.cuda.current_stream(device=s_act_in.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _ = _euler_loop()
            torch.cuda.current_stream(device=s_act_in.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_out = _euler_loop()
            torch.cuda.synchronize()

            entry = {
                "graph": graph,
                "stream": stream,
                "s_act_in": s_act_in,
                "s_ctx": s_ctx,
                "s_ctx_mask": s_ctx_mask,
                "s_kv": s_kv,
                "out": static_out,
                "keepalive": (
                    ts_gpu,
                    dl_gpu,
                    a_freqs,
                    act_mask_4d,
                    s_attn_mask,
                    k_bufs,
                    v_bufs,
                    cross_k_bufs,
                    cross_v_bufs,
                ),
            }
            self._action_graphs[key] = entry

        entry["s_act_in"].copy_(latents_action)
        entry["s_ctx"].copy_(context)
        entry["s_ctx_mask"].copy_(context_mask)
        for l_i, lc in enumerate(video_kv_cache):
            entry["s_kv"][l_i]["k"].copy_(lc["k"])
            entry["s_kv"][l_i]["v"].copy_(lc["v"])
        entry["graph"].replay()

        return entry["out"].clone()


class PromptLRUCache:
    """Bit-exact bounded LRU cache for static `umt5-xxl` text embeddings."""

    def __init__(self, max_size: int = 128):
        self.max_size = int(max_size)
        self._store: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()

    def get(self, prompt: str) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        hit = self._store.get(prompt)
        if hit is None:
            return None
        self._store.move_to_end(prompt)
        return hit

    def put(self, prompt: str, emb: torch.Tensor, mask: torch.Tensor) -> None:
        with torch.inference_mode(False):
            e_copy = emb.detach().clone()
            m_copy = mask.detach().clone()
        self._store[prompt] = (e_copy, m_copy)
        self._store.move_to_end(prompt)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)
