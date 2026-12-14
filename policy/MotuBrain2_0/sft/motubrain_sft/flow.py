"""Independent video/action rectified-flow times and masked FP32 losses."""

from dataclasses import dataclass
import math

import torch

from motubrain2.inference.sampling import _video_frames

from .augment import blend_strength


@dataclass(frozen=True)
class FlowBatch:
    video: torch.Tensor
    action: torch.Tensor
    video_time: torch.Tensor
    action_time: torch.Tensor
    condition: dict
    video_target: torch.Tensor
    action_target: torch.Tensor
    action_loss_mask: torch.Tensor


def rectified(clean, noise, time):
    return (1 - time) * clean + time * noise, noise - clean


def rtc_delays(settings, batch_size, device):
    if "rtc_choices" in settings:
        choices = settings["rtc_choices"]
        if not choices or any(type(d) is not int or d < 0 for d in choices):
            raise ValueError("rtc_choices must contain nonnegative integer delays")
        values = torch.tensor(choices, device=device)
        return values[torch.randint(len(choices), (batch_size,), device=device)]
    limit = settings.get("rtc_max_delay", 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("rtc_max_delay must be a nonnegative integer")
    if not limit:
        return None
    distribution = settings.get("rtc_distribution", "exp_decay")
    if distribution == "uniform":
        return torch.randint(limit, (batch_size,), device=device)
    if distribution == "exp_decay":
        weights = (-torch.arange(limit, device=device, dtype=torch.float32)).softmax(0)
        return torch.multinomial(weights, batch_size, replacement=True)
    raise ValueError(f"Unknown RTC delay distribution: {distribution}")


def make_flow(batch, config, settings):
    clean_video = batch["video"].float()
    valid = batch["action_valid"]
    clean_action = batch["action"].float().masked_fill(~valid, 0)
    batch_size, steps = clean_action.shape[:2]
    device = clean_video.device
    sigma = settings.get("rf_sigma", 1.0)
    tv = (math.log(settings.get("timeshift", 6.0)) + sigma * torch.randn(batch_size, device=device)).sigmoid()
    ta = (settings.get("action_rf_mu", 0.0) + sigma * torch.randn(batch_size, device=device)).sigmoid()
    vn = torch.randn_like(clean_video)
    an = torch.randn_like(clean_action).masked_fill(~valid, 0)
    video, video_target = rectified(clean_video, vn, tv[:, None, None])
    action, action_target = rectified(clean_action, an, ta[:, None, None])

    strength = blend_strength(settings.get("latent_condition_noise", {}), device=device, shape=(batch_size,))
    strength = strength[:, None, None] * batch["current_observed"][..., None]
    observed = batch["observed"][..., None]
    video = torch.where(observed, (1 - strength) * clean_video + strength * vn, video)
    video_target = video_target.masked_fill(observed, 0)
    condition = {name: batch[name] for name in
                 ("text", "text_valid", "action_valid", "video_positions", "view_ids",
                  "observed", "features", "features_valid") if name in batch}

    action_loss_mask = valid
    delay = rtc_delays(settings, batch_size, device)
    if delay is not None:
        prefix = torch.arange(steps, device=device) < delay[:, None]
        action = torch.where(prefix[..., None], clean_action, action)
        ta = ta[:, None].expand_as(prefix).masked_fill(prefix, 0)
        action_loss_mask = valid & ~prefix[..., None]
        action_target = action_target.masked_fill(prefix[..., None], 0)
    if config.zero_condition_time:
        condition, frame_observed = _video_frames(condition)
        tv = tv[:, None].expand_as(frame_observed).masked_fill(frame_observed, 0)
    return FlowBatch(video, action, tv, ta, condition, video_target, action_target, action_loss_mask)


def loss_terms(prediction, flow, settings):
    """Return [batch, 2] video/action means, including zero-label samples."""
    video, action = prediction
    future = ~flow.condition["observed"][..., None]
    video_error = (video.float() - flow.video_target).masked_fill(~future, 0).square()
    action_error = (action.float() - flow.action_target).masked_fill(~flow.action_loss_mask, 0).square()
    reduction = settings.get("video_reduction", "full_span")
    if reduction == "full_span":
        video_count = video.size(1) * video.size(2)
    elif reduction == "future_only":
        video_count = (future.sum((1, 2), dtype=torch.float32) * video.size(-1)).clamp_min(1)
    else:
        raise ValueError(f"Unknown video reduction {reduction}")
    action_count = flow.action_loss_mask.sum((1, 2), dtype=torch.float32).clamp_min(1)
    return torch.stack((video_error.sum((1, 2)) / video_count,
                        action_error.sum((1, 2)) / action_count), dim=1)
