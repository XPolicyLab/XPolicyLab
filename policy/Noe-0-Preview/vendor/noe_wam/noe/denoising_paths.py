"""Mode-specific inference loops for the shared latent sampler.

Provenance:
    Internal source: archived NOE extraction (F064).
    Source SHA256: 1a940526141797706d72974fde625b2135620dd67f5c08c8c76e1d53f028c6db.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F064 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from abc import ABC, abstractmethod

import torch

from .joint import EncodedObservation, JointDiT, clamp_video_observation


class DenoisingPath(ABC):
    """Run one complete video/action inference protocol.

    Provenance:
        Extracted from archived NOE source::DenoisingPath; see module provenance (F064).
    """

    @abstractmethod
    def run(
        self,
        model: JointDiT,
        obs: EncodedObservation,
        video: torch.Tensor,
        action: torch.Tensor,
        *,
        video_scheduler,
        action_scheduler,
        video_times,
        video_deltas,
        action_times,
        action_deltas,
        action_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retain the source ``DenoisingPath.run`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::DenoisingPath.run; see module provenance (F064).
        """
        raise NotImplementedError


class MutualDenoisingPath(DenoisingPath):
    """Jointly denoise video and action with one synchronized schedule.

    Provenance:
        Extracted from archived NOE source::MutualDenoisingPath; see module provenance (F064).
    """

    def run(
        self,
        model,
        obs,
        video,
        action,
        *,
        video_scheduler,
        action_scheduler,
        video_times,
        video_deltas,
        action_times,
        action_deltas,
        action_valid,
    ):
        """Retain the source ``MutualDenoisingPath.run`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::MutualDenoisingPath.run; see module provenance
            (F064).
        """
        batch = video.shape[0]
        for vtime, vdelta, atime, adelta in zip(
            video_times, video_deltas, action_times, action_deltas, strict=True
        ):
            predicted_video, predicted_action = model(
                obs,
                video=video,
                video_t=vtime.expand(batch),
                action=action,
                action_t=atime.expand(batch),
            )
            video = clamp_video_observation(
                video_scheduler.step(predicted_video, vdelta, video), obs
            )
            action = action_scheduler.step(
                predicted_action, adelta, action
            ).masked_fill(~action_valid, 0)
        return video, action


class IDMDenoisingPath(DenoisingPath):
    """Generate video first, then denoise action from cached video features.

    Provenance:
        Extracted from archived NOE source::IDMDenoisingPath; see module provenance (F064).
    """

    def run(
        self,
        model,
        obs,
        video,
        action,
        *,
        video_scheduler,
        action_scheduler,
        video_times,
        video_deltas,
        action_times,
        action_deltas,
        action_valid,
    ):
        """Retain the source ``IDMDenoisingPath.run`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::IDMDenoisingPath.run; see module provenance (F064).
        """
        batch = video.shape[0]
        for time, delta in zip(video_times, video_deltas, strict=True):
            predicted = model.predict_idm_video(obs, video, time.expand(batch))
            video = clamp_video_observation(
                video_scheduler.step(predicted, delta, video), obs
            )
        condition = model.prepare_idm_condition(obs, video, horizon=action.shape[1])
        for time, delta in zip(action_times, action_deltas, strict=True):
            predicted = model.predict_idm_action(condition, action, time.expand(batch))
            action = action_scheduler.step(predicted, delta, action).masked_fill(
                ~action_valid, 0
            )
        return video, action


def build_denoising_path(mode: str) -> DenoisingPath:
    """Retain the source ``build_denoising_path`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::build_denoising_path; see module provenance (F064).
    """
    if mode == "mutual":
        return MutualDenoisingPath()
    if mode == "idm":
        return IDMDenoisingPath()
    raise ValueError(f"Unsupported denoising mode: {mode!r}")
