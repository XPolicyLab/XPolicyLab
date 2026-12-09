"""Flow-matching objective for an already encoded open-data batch.

Provenance:
    Internal source: archived NOE extraction (F074).
    Source SHA256: ab985c46c27e04c9a34de4d610438980a4cfcdae4a9595f4fecfcee2ea03d237.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F074 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from dataclasses import dataclass

import torch
from torch import nn

from noe_wam.model.modules.wam.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)

from .joint import EncodedObservation, JointDiT, clamp_video_observation


@dataclass
class EncodedBatch:
    """Retain the source ``EncodedBatch`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::EncodedBatch; see module provenance (F074).
    """

    observation: EncodedObservation
    video: torch.Tensor
    action: torch.Tensor
    action_valid: torch.Tensor
    # Optional [B, T] validity in latent time, including the observation.
    video_valid: torch.Tensor | None = None
    action_loss_suppress: torch.Tensor | None = None
    video_loss_spatial_valid: torch.Tensor | None = None
    action_forward_valid: torch.Tensor | None = None


def _masked_mean(values, valid, dim):
    """Retain the source ``_masked_mean`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_masked_mean; see module provenance (F074).
    """
    return values.masked_fill(~valid, 0).sum(dim) / valid.sum(dim).clamp_min(1)


def flow_schedulers():
    """Retain the source ``flow_schedulers`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::flow_schedulers; see module provenance (F074).
    """
    return WanContinuousFlowMatchScheduler(shift=5.0), WanContinuousFlowMatchScheduler(
        shift=1.0
    )


class FlowObjective(nn.Module):
    """Own no extra parameters beyond the joint denoiser.

    Uses independent shifted times for video and action, and for IDM a
    separately sampled, optionally noised teacher stream with no video loss.

    Provenance:
        Extracted from archived NOE source::FlowObjective; see module provenance (F074).
    """

    def __init__(self, denoiser: JointDiT):
        """Retain the source ``FlowObjective.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FlowObjective.__init__; see module provenance
            (F074).
        """
        super().__init__()
        self.denoiser = denoiser
        self.video_scheduler, self.action_scheduler = flow_schedulers()

    def _sample(self, sample, scheduler):
        """Retain the source ``FlowObjective._sample`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FlowObjective._sample; see module provenance
            (F074).
        """
        noise = torch.randn_like(sample)
        t = scheduler.sample_training_t(sample.shape[0], sample.device, sample.dtype)
        return (
            scheduler.add_noise(sample, noise, t),
            scheduler.training_target(sample, noise, t),
            t,
        )

    def _teacher(self, video):
        """Retain the source ``FlowObjective._teacher`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FlowObjective._teacher; see module provenance
            (F074).
        """
        scheduler = self.video_scheduler
        selected = torch.rand(video.shape[0], device=video.device) < 0.5
        if not bool(selected.any()):
            return video, video.new_zeros((video.shape[0],))
        sampled_t = scheduler.sample_training_t(
            video.shape[0], video.device, video.dtype
        )
        t = sampled_t.masked_fill(~selected, 0)
        noised = scheduler.add_noise(video, torch.randn_like(video), sampled_t)
        return torch.where(selected[:, None, None, None, None], noised, video), t

    def forward(self, batch: EncodedBatch):
        """Retain the source ``FlowObjective.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::FlowObjective.forward; see module provenance
            (F074).
        """
        obs, video, action = batch.observation, batch.video, batch.action
        if (
            video.ndim != 5
            or video.shape[2] < 2
            or obs.first_latent.shape != video[:, :, :1].shape
            or action.ndim != 3
            or action.shape[0] != video.shape[0]
            or action.shape[-1] != self.denoiser.action.action_dim
            or batch.action_valid.shape != action.shape
            or batch.action_valid.dtype != torch.bool
        ):
            raise ValueError(
                "Expected aligned latent video, observed first latent and compact action validity"
            )
        valid = batch.video_valid
        if valid is None:
            valid = torch.ones(
                (video.shape[0], video.shape[2]), device=video.device, dtype=torch.bool
            )
        if valid.shape != (video.shape[0], video.shape[2]) or valid.dtype != torch.bool:
            raise ValueError("Expected [batch, latent frames] boolean video validity")
        video_mask = valid[:, None, :, None, None]
        spatial = obs.video_spatial_valid
        if spatial is not None:
            if (
                spatial.shape != (video.shape[0], 1, 1, *video.shape[-2:])
                or spatial.dtype != torch.bool
            ):
                raise ValueError(
                    "Video spatial validity must match the predicted latent layout"
                )
            video_mask = video_mask & spatial
        # The camera and temporal masks govern supervision only. The
        # generic model path also masks its video conditioning and attention.
        loss_spatial = batch.video_loss_spatial_valid
        if loss_spatial is None:
            loss_spatial = spatial
            video = video.masked_fill(~video_mask, 0)
        elif (
            loss_spatial.shape != (video.shape[0], 1, 1, *video.shape[-2:])
            or loss_spatial.dtype != torch.bool
        ):
            raise ValueError("Video loss spatial validity must match the latent layout")
        forward_valid = batch.action_forward_valid
        if forward_valid is None:
            forward_valid = batch.action_valid
        elif forward_valid.shape != action.shape or forward_valid.dtype != torch.bool:
            raise ValueError("Action forward validity must match the action tensor")
        action = action.masked_fill(~forward_valid, 0)
        noisy_video, target_video, video_t = self._sample(video, self.video_scheduler)
        noisy_action, target_action, action_t = self._sample(
            action, self.action_scheduler
        )
        teacher, teacher_t = None, None
        if self.denoiser.mode == "idm":
            teacher, teacher_t = self._teacher(video)
            teacher = clamp_video_observation(teacher.masked_fill(~video_mask, 0), obs)
        if batch.video_loss_spatial_valid is None:
            noisy_video = noisy_video.masked_fill(~video_mask, 0)
        pred_video, pred_action = self.denoiser(
            obs,
            video=clamp_video_observation(noisy_video, obs),
            video_t=video_t,
            action=noisy_action.masked_fill(~forward_valid, 0),
            action_t=action_t,
            teacher_video=teacher,
            teacher_t=teacher_t,
        )
        # Never supervise the clean video observation. Mask operands before
        # squaring to keep invalid coordinates out of the backward pass, too.
        video_error = pred_video[:, :, 1:].float() - target_video[:, :, 1:].float()
        # The legacy temporal-only path retains its exact reduction. Full-view
        # targets exclude absent cameras from both numerator and denominator.
        if batch.video_loss_spatial_valid is not None:
            weights = loss_spatial.to(video_error.dtype)
            count = (weights.sum((1, 3, 4)) * video_error.shape[1]).clamp_min(1)
            video_error = (video_error.square() * weights).sum((1, 3, 4)) / count
        elif loss_spatial is None:
            video_error = (
                video_error.masked_fill(~video_mask[:, :, 1:], 0)
                .square()
                .mean((1, 3, 4))
            )
        else:
            error = video_error.masked_fill(~video_mask[:, :, 1:], 0).square().mean(1)
            video_error = _masked_mean(
                error, loss_spatial[:, 0].expand_as(error), dim=(2, 3)
            )
        video_loss = _masked_mean(video_error, valid[:, 1:], dim=1)
        action_error = (
            (pred_action.float() - target_action.float())
            .masked_fill(~batch.action_valid, 0)
            .square()
        )
        action_tokens = _masked_mean(action_error, batch.action_valid, dim=-1)
        action_loss = _masked_mean(action_tokens, batch.action_valid.any(dim=-1), dim=1)
        video_loss = (video_loss * self.video_scheduler.training_weight(video_t)).mean()
        action_loss = action_loss * self.action_scheduler.training_weight(action_t)
        if batch.action_loss_suppress is not None:
            suppress = batch.action_loss_suppress
            if suppress.shape != action_loss.shape or suppress.dtype != torch.bool:
                raise ValueError(
                    "Action-loss suppression requires one boolean per sample"
                )
            action_loss = action_loss.masked_fill(suppress, 0)
        action_loss = action_loss.mean()
        return video_loss + action_loss, {
            "loss_video": video_loss.detach(),
            "loss_action": action_loss.detach(),
        }
