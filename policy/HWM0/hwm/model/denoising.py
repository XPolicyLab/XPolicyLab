"""Joint flow sampling for video and action."""

from __future__ import annotations

import math

import torch

from .dit.types import MoTBranchBinding


class WanContinuousFlowMatchScheduler:
    """Continuous-time Flow-Matching scheduler with shift-based sampling."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, eps: float = 1e-10):
        if num_train_timesteps <= 0:
            raise ValueError(f"`num_train_timesteps` must be positive, got {num_train_timesteps}")
        if type(shift) not in (int, float) or not math.isfinite(shift) or shift <= 0:
            raise ValueError(f"`shift` must be a finite positive number, got {shift!r}")
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.eps = float(eps)

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return shift * u / (1.0 + (shift - 1.0) * u)

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be positive, got {num_inference_steps}")
        shift = self.shift if shift_override is None else float(shift_override)
        if type(shift) not in (int, float) or not math.isfinite(shift) or shift <= 0:
            raise ValueError(f"`shift` must be a finite positive number, got {shift!r}")

        u_steps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32)
        sigma_steps = self._phi(u_steps, shift)
        timesteps = sigma_steps[:-1] * float(self.num_train_timesteps)
        deltas = sigma_steps[1:] - sigma_steps[:-1]
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @staticmethod
    def step(model_output: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        delta = delta.to(sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        delta = delta.view(-1, *([1] * (sample.ndim - 1)))
        return sample + model_output * delta


def initial_latents(first, action_dim=20):
    """Repeat one seed-zero video/action draw, keeping each row's observed frame."""
    n = first.shape[0]
    generator = torch.Generator(device=first.device).manual_seed(0)
    options = dict(device=first.device, dtype=first.dtype, generator=generator)
    video = torch.randn((1, first.shape[1], 3, *first.shape[-2:]), **options)
    action = torch.randn((1, 48, action_dim), **options)
    if n > 1:
        video = video.repeat(n, 1, 1, 1, 1)
        action = action.repeat(n, 1, 1)
    video[:, :, :1] = first
    return video, action


def sample_actions(
    first,
    context,
    mask,
    subtask_condition,
    history,
    state,
    *,
    vnet,
    anet,
    video_schedule,
    action_schedule,
    attend,
    num_inference_steps,
):
    device, dtype, n = first.device, first.dtype, first.shape[0]
    video, action = initial_latents(first, anet.action_dim)
    valid, ids = vnet.build_token_layout(video)
    clock = torch.tensor([0.0, 0.8, 1.6], device=device, dtype=torch.float64).expand(n, -1)
    vc = vnet.prepare_conditioning(
        video,
        context,
        mask,
        valid,
        ids,
        latent_timestamps=clock,
        history_context=history,
        subtask_condition=subtask_condition,
    )
    ac = anet.prepare_conditioning(
        action,
        context,
        mask,
        condition=dict(
            state=state,
            state_mask=torch.ones_like(state, dtype=torch.bool),
            action_mask=torch.ones_like(action, dtype=torch.bool),
        ),
    )
    vt, vd = video_schedule.build_inference_schedule(num_inference_steps, device, dtype)
    at, ad = action_schedule.build_inference_schedule(num_inference_steps, device, dtype)
    nets = [vnet, anet]
    names = ["video", "action"]
    for ts, ds, ta, da in zip(vt, vd, at, ad, strict=True):
        states = [vnet.prepare_step(video, ts.expand(n), vc), anet.prepare_step(action, ta.expand(n), ac)]
        attention = attend.prepare(
            [MoTBranchBinding(*parts) for parts in zip(names, nets, states, strict=True)]
        )
        for i in range(len(vnet.blocks)):
            io = [net.mot_layer_qkv(i, s) for net, s in zip(nets, states, strict=True)]
            results = attention(i, names, nets, states, io)
            states = [
                net.mot_layer_post_attention(i, value, q, s)
                for net, value, q, s in zip(nets, results, io, states, strict=True)
            ]
        video = video_schedule.step(vnet.mot_finalize(states[0]), ds, video)
        action = action_schedule.step(anet.mot_finalize(states[1]), da, action)
        video[:, :, :1] = first
    return action.detach().float().cpu().numpy()
