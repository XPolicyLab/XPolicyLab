"""Mix the native I2V video expert and shared ActionDiT with explicit visibility.

Provenance:
    Internal source: archived NOE extraction (F070).
    Source SHA256: baa5a1f5be15f6819697a56f7ee8f52d22c0f922f56e0f2d806b274c896356f2.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F070 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from dataclasses import dataclass

import torch
from torch import nn

from noe_wam.model.modules.wam.wan_video_dit import WanVideoDiT

from .action_path import build_action_path
from .actions import EEF_DIM, HYBRID_DIM
from .attention import OpenMoT, RowBlocks, joint_blocks, video_blocks
from .model import AttentionMode
from .multiview import (
    mask_camera_keys,
    prepare_video,
    project_video,
    token_modulation,
)
from .shared import SharedTransformer


@dataclass
class EncodedObservation:
    """Retain the source ``EncodedObservation`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::EncodedObservation; see module provenance (F070).
    """

    first_latent: torch.Tensor
    clip: torch.Tensor | None
    text: torch.Tensor
    text_mask: torch.Tensor
    proprio: torch.Tensor
    proprio_mask: torch.Tensor
    wrist_latents: torch.Tensor | None = None
    wrist_valid: torch.Tensor | None = None
    action_profiles: tuple[str, ...] | None = None
    video_spatial_valid: torch.Tensor | None = None
    unmasked_cross_attention: bool = False

    @property
    def has_camera_mask(self):
        """Retain the source ``EncodedObservation.has_camera_mask`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::EncodedObservation.has_camera_mask; see module
            provenance (F070).
        """
        return self.wrist_latents is not None or self.video_spatial_valid is not None


def clamp_video_observation(
    video: torch.Tensor, obs: EncodedObservation
) -> torch.Tensor:
    """Retain the source ``clamp_video_observation`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::clamp_video_observation; see module provenance
        (F070).
    """
    result = torch.cat((obs.first_latent.detach(), video[:, :, 1:]), dim=2)
    return (
        result
        if obs.video_spatial_valid is None
        else result.masked_fill(~obs.video_spatial_valid, 0)
    )


@dataclass
class IDMVideoCondition:
    """Retain the source ``IDMVideoCondition`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::IDMVideoCondition; see module provenance (F070).
    """

    context: torch.Tensor
    context_mask: torch.Tensor
    kv: list[dict[str, torch.Tensor]]
    visibility: torch.Tensor | RowBlocks
    video_tokens: int
    action_profiles: tuple[str, ...] | None = None


def joint_mask(
    mode: AttentionMode,
    video: int,
    observation: int,
    actions: int,
    *,
    teacher_forcing: bool,
    device: torch.device,
) -> torch.Tensor:
    """Boolean visibility for Mutual or IDM, including standalone IDM inference.

    Provenance:
        Extracted from archived NOE source::joint_mask; see module provenance (F070).
    """
    if not (0 < observation <= video and actions > 0):
        raise ValueError("Invalid joint token layout")
    if mode == "mutual":
        if teacher_forcing:
            raise ValueError("Mutual has no teacher-forcing video stream")
        ids = torch.arange(video + actions, device=device)
        return (ids[:, None] >= observation) | (ids[None, :] < observation)
    if mode != "idm":
        raise ValueError(f"Unsupported attention mode: {mode!r}")
    ids = torch.arange(video, device=device)
    video_mask = (ids[:, None] >= observation) | (ids[None, :] < observation)
    video_end = video * (2 if teacher_forcing else 1)
    mask = torch.zeros(
        (video_end + actions, video_end + actions), dtype=torch.bool, device=device
    )
    mask[:video, :video] = video_mask
    if teacher_forcing:
        mask[video:video_end, video:video_end] = video_mask
    mask[video_end:, video_end - video :] = True
    return mask


class JointDiT(nn.Module):
    """One owner per expert; IDM's two video streams share all video weights.

    Provenance:
        Extracted from archived NOE source::JointDiT; see module provenance (F070).
    """

    def __init__(
        self,
        video: WanVideoDiT,
        action: nn.Module,
        *,
        mode: AttentionMode,
        text_dim: int,
        checkpoint_layers: int | None = None,
        compile_blocks: bool = False,
        attention_backend: str = "sdpa",
        fa3_kernel=None,
        architecture: str = "mot",
    ):
        """Retain the source ``JointDiT.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT.__init__; see module provenance (F070).
        """
        super().__init__()
        if mode not in ("mutual", "idm") or action.action_dim not in (
            EEF_DIM,
            HYBRID_DIM,
        ):
            raise ValueError(
                "Expected Mutual/IDM and a compact EEF16 or Hybrid30 action expert"
            )
        self.mode = mode
        if architecture not in {"mot", "shared"}:
            raise ValueError("Expected mot or shared transformer architecture")
        self.architecture = architecture
        self.action_path = build_action_path(architecture)
        if architecture == "shared":
            self.action_io = action
            self.mot = SharedTransformer(
                video, backend=attention_backend, fa3_kernel=fa3_kernel
            )
        else:
            self.mot = OpenMoT(
                {"video": video, "action": action},
                backend=attention_backend,
                fa3_kernel=fa3_kernel,
            )
        self.proprio_encoder = nn.Linear(action.action_dim, text_dim)
        if (
            checkpoint_layers is not None
            and not 0 <= checkpoint_layers <= self.mot.num_layers
        ):
            raise ValueError("Checkpoint layers must be within the MoT depth")
        self.mot.checkpoint_layer_limit = checkpoint_layers
        if compile_blocks:
            self.mot.enable_compiled_blocks()

    @property
    def video(self):
        """Retain the source ``JointDiT.video`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT.video; see module provenance (F070).
        """
        return self.mot.mixtures["video"]

    @property
    def action(self):
        """Retain the source ``JointDiT.action`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT.action; see module provenance (F070).
        """
        return (
            self.action_io
            if self.architecture == "shared"
            else self.mot.mixtures["action"]
        )

    def _action_pre(
        self,
        action,
        timestep,
        context,
        context_mask,
        *,
        video_state=None,
        action_profiles=None,
    ):
        """Retain the source ``JointDiT._action_pre`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT._action_pre; see module provenance (F070).
        """
        return self.action_path.prepare(
            self.action,
            self.video,
            action,
            timestep,
            context,
            context_mask,
            video_state=video_state,
            action_profiles=action_profiles,
        )

    def _action_post(self, tokens, state):
        """Retain the source ``JointDiT._action_post`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT._action_post; see module provenance
            (F070).
        """
        return self.action_path.project(self.action, self.video, tokens, state)

    def _context(self, obs: EncodedObservation):
        """Retain the source ``JointDiT._context`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT._context; see module provenance (F070).
        """
        expected = (obs.text.shape[0], self.action.action_dim)
        if (
            obs.proprio.shape != expected
            or obs.proprio_mask.shape != expected
            or obs.proprio_mask.dtype != torch.bool
        ):
            raise ValueError(
                "Proprio values and mask must match compact action dimensions"
            )
        state = self.proprio_encoder(obs.proprio.masked_fill(~obs.proprio_mask, 0))
        return (
            torch.cat((obs.text, state[:, None]), dim=1),
            torch.cat(
                (obs.text_mask, obs.proprio_mask.any(dim=-1, keepdim=True)), dim=1
            ),
        )

    def _video_pre(self, x, t, obs, context, mask):
        """Retain the source ``JointDiT._video_pre`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT._video_pre; see module provenance (F070).
        """
        return prepare_video(self.video, x, t, obs, context, mask)

    def _visibility(
        self,
        video,
        observation,
        actions,
        *,
        teacher_forcing,
        device,
        camera_states=None,
    ):
        """Retain the source ``JointDiT._visibility`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT._visibility; see module provenance (F070).
        """
        args = (self.mode, video, observation, actions)
        if camera_states is not None:
            return mask_camera_keys(
                joint_blocks(
                    *args,
                    teacher_forcing=teacher_forcing,
                    wrists=camera_states[0]["wrist_tokens"],
                ),
                camera_states,
                actions,
            )
        if self.mot.backend == "sdpa":
            return joint_mask(*args, teacher_forcing=teacher_forcing, device=device)
        return joint_blocks(*args, teacher_forcing=teacher_forcing)

    def forward(
        self,
        obs: EncodedObservation,
        *,
        video,
        video_t,
        action,
        action_t,
        teacher_video=None,
        teacher_t=None,
    ):
        """Retain the source ``JointDiT.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT.forward; see module provenance (F070).
        """
        teacher = teacher_video is not None
        if teacher != (teacher_t is not None) or (self.mode == "mutual" and teacher):
            raise ValueError(
                "Teacher video and timestep belong together and only to IDM"
            )
        if self.mode == "idm" and self.training and not teacher:
            raise ValueError(
                "IDM training requires an independent teacher-forcing video stream"
            )
        context, context_mask = self._context(obs)
        first = self._video_pre(video, video_t, obs, context, context_mask)
        video_state = first
        streams = (first,)
        if teacher:
            if teacher_video.shape != video.shape:
                raise ValueError("IDM video streams must share the same latent layout")
            other = self._video_pre(
                teacher_video, teacher_t, obs, context, context_mask
            )
            streams = (first, other)
            video_state = {
                "tokens": torch.cat([s["tokens"] for s in streams], dim=1),
                "freqs": torch.cat([s["freqs"] for s in streams], dim=0),
                "t_mod": torch.cat(
                    [token_modulation(s) for s in streams],
                    dim=1,
                ),
                "context": first["context"],
                "context_mask": torch.cat([s["context_mask"] for s in streams], dim=1),
            }
        action_state = self._action_pre(
            action,
            action_t,
            context,
            context_mask,
            video_state=first,
            action_profiles=obs.action_profiles,
        )
        length = first["tokens"].shape[1]
        obs_tokens = first["observation_tokens"]
        mask = self._visibility(
            length,
            obs_tokens,
            action_state["tokens"].shape[1],
            teacher_forcing=teacher,
            device=video.device,
            camera_states=streams if obs.has_camera_mask else None,
        )
        states = {"video": video_state, "action": action_state}
        mixed = self.mot(
            embeds_all={k: s["tokens"] for k, s in states.items()},
            attention_mask=mask,
            freqs_all={k: s["freqs"] for k, s in states.items()},
            context_all={
                k: {
                    "context": s["context"],
                    "mask": None if obs.unmasked_cross_attention else s["context_mask"],
                }
                for k, s in states.items()
            },
            t_mod_all={k: s["t_mod"] for k, s in states.items()},
        )
        return project_video(
            self.video, mixed["video"][:, :length], first
        ), self._action_post(mixed["action"], action_state)

    def predict_idm_video(self, obs: EncodedObservation, video, timestep):
        """IDM inference's video-only first stage; no action expert is evaluated.

        Provenance:
            Extracted from archived NOE source::JointDiT.predict_idm_video; see module provenance
            (F070).
        """
        if self.training or self.mode != "idm":
            raise ValueError("Standalone video prediction is only for IDM inference")
        context, context_mask = self._context(obs)
        state = self._video_pre(video, timestep, obs, context, context_mask)
        tokens = state["tokens"]
        if self.mot.backend != "sdpa" or obs.has_camera_mask:
            layout = video_blocks(
                tokens.shape[1],
                state["observation_tokens"],
                wrists=state["wrist_tokens"],
            )
            if obs.has_camera_mask:
                layout = mask_camera_keys(layout, (state,), 0)
            return project_video(self.video, self.mot.video_only(state, layout), state)
        mask = self.video.build_video_to_video_mask(
            tokens.shape[1], state["observation_tokens"], tokens.device
        )
        for block in self.video.blocks:
            tokens = block(
                tokens,
                state["context"],
                state["t_mod"],
                state["freqs"],
                state["context_mask"],
                mask,
            )
        return project_video(self.video, tokens, state)

    def prepare_idm_condition(
        self, obs: EncodedObservation, video, *, horizon: int
    ) -> IDMVideoCondition:
        """Encode the completed video once at the clean conditioning time.

        Provenance:
            Extracted from archived NOE source::JointDiT.prepare_idm_condition; see module
            provenance (F070).
        """
        if self.training or self.mode != "idm":
            raise ValueError("Generated-video caching is only for IDM inference")
        context, context_mask = self._context(obs)
        state = self._video_pre(
            video, video.new_zeros(video.shape[0]), obs, context, context_mask
        )
        length = state["tokens"].shape[1]
        visibility = self._visibility(
            length,
            state["observation_tokens"],
            horizon,
            teacher_forcing=False,
            device=video.device,
            camera_states=(state,) if obs.has_camera_mask else None,
        )
        kv = self.mot.prefill_video_cache(
            video_tokens=state["tokens"],
            video_freqs=state["freqs"],
            video_t_mod=state["t_mod"],
            video_context_payload={
                "context": state["context"],
                "mask": state["context_mask"],
            },
            video_attention_mask=visibility[:length, :length],
        )
        context, context_mask = self.action_path.condition_context(
            state, context, context_mask
        )
        return IDMVideoCondition(
            context, context_mask, kv, visibility, length, obs.action_profiles
        )

    def predict_idm_action(self, condition: IDMVideoCondition, action, timestep):
        """Retain the source ``JointDiT.predict_idm_action`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::JointDiT.predict_idm_action; see module provenance
            (F070).
        """
        if self.training or self.mode != "idm":
            raise ValueError("Cached action prediction is only for IDM inference")
        state = self._action_pre(
            action,
            timestep,
            condition.context,
            condition.context_mask,
            action_profiles=condition.action_profiles,
        )
        tokens = self.mot.forward_action_with_video_cache(
            action_tokens=state["tokens"],
            action_freqs=state["freqs"],
            action_t_mod=state["t_mod"],
            action_context_payload={
                "context": state["context"],
                "mask": state["context_mask"],
            },
            video_kv_cache=condition.kv,
            attention_mask=condition.visibility,
            video_seq_len=condition.video_tokens,
        )
        return self._action_post(tokens, state)
