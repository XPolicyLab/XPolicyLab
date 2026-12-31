"""Provide the frozen inference implementation.

Provenance:
    Internal source: archived NOE extraction (F007).
    Source SHA256: 8a4795f7cba1ef1d3b66c7c8ed0fbe633eec993f6e400bbe9014597aa997d66a.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: Adapted the native evaluation model into a standalone policy; kept image latent encoding, separate seeded noise and ten mutual denoising steps.
    Audit record: F007 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from .contracts import validate_action, validate_state
from .preprocess import build_canvas


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _add_runtime_paths(root: Path) -> None:
    vendor = root / "vendor"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))


def _build_processor(config: dict, root: Path):
    """Retain the source ``FastWAMInferenceEngine.__init__`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::FastWAMInferenceEngine.__init__; see module
        provenance (F007).
    """
    from noe_wam.dataloader.wam_datasets.wam_processor import (
        WAMProcessor,
        load_dataset_stats_from_json,
    )

    data_config = config["datasets"]["vla_data"]
    processor_config = data_config["processor"]
    processor = WAMProcessor(
        shape_meta=data_config["shape_meta"],
        num_obs_steps=1,
        action_output_dim=int(processor_config["action_output_dim"]),
        proprio_output_dim=int(processor_config["proprio_output_dim"]),
        use_stepwise_action_norm=bool(processor_config["use_stepwise_action_norm"]),
        norm_default_mode=str(processor_config["norm_default_mode"]),
        norm_exception_mode=processor_config.get("norm_exception_mode"),
    )
    stats_path = Path(
        config["runtime"].get("inference_norm_stats")
        or data_config["pretrained_norm_stats"]
    )
    if not stats_path.is_absolute():
        stats_path = root / stats_path
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))
    return processor


def denormalize_action_on_cpu(processor, action: torch.Tensor) -> np.ndarray:
    return processor.postprocess_action(action.detach().float().cpu()).numpy()


class NativePolicy:
    """Single-card inference path, including normalization and prompt contract.

    Provenance:
        Adapted from archived NOE source::NativeModel; see module provenance (F007).
    """

    def __init__(self, config: dict, root: Path):
        """Retain the source ``NativeModel`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::NativeModel; see module provenance (F007).
        """
        _add_runtime_paths(root)
        from .native16_engine import load_model
        from noe_wam.noe.denoising_paths import build_denoising_path
        from noe_wam.noe.reference_text import encode_reference_text
        from noe_wam.noe.joint import EncodedObservation, clamp_video_observation
        from noe_wam.model.modules.wam.schedulers.scheduler_continuous import (
            WanContinuousFlowMatchScheduler,
        )

        self._build_denoising_path = build_denoising_path
        self._encode_reference_text = encode_reference_text
        self._EncodedObservation = EncodedObservation
        self._clamp_video_observation = clamp_video_observation
        self._scheduler = WanContinuousFlowMatchScheduler
        self.config = config
        self.processor = _build_processor(config, root)
        runtime = config["runtime"]
        checkpoint = Path(runtime["checkpoint"])
        if not checkpoint.is_dir() and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.model, self.encoders, self.profile = load_model(
            checkpoint,
            torch.device(runtime["device"]),
            config=config,
            compile_blocks=bool(runtime.get("compile_blocks", False)),
            vae_microbatch=1,
        )
        if self.profile != "agilex" or self.encoders.clip is None:
            raise ValueError("Expected the audited AgileX EEF16 checkpoint with CLIP")
        self.video_shift = float(config["model"]["video_shift"])
        self.action_shift = float(config["model"]["action_shift"])
        self.rand_device = torch.device(config["model"].get("rand_device", "cpu"))

    @torch.inference_mode()
    def infer(
        self, images: dict[str, np.ndarray], state: np.ndarray, prompt: str, seed: int
    ) -> np.ndarray:
        """Retain the source ``NativeModel.infer_action`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::NativeModel.infer_action; see module provenance
            (F007).
        """
        canvas = build_canvas(images)
        first_image = canvas[:, :, None]
        encoders = self.encoders
        parameter = next(encoders.vae.parameters())
        latent = encoders.vae.encode(
            first_image.to(parameter).contiguous(memory_format=torch.channels_last_3d)
        ).latent_dist.mode()
        first = (
            (latent.to(encoders.device, torch.float32) - encoders.mean) / encoders.std
        ).to(encoders.dtype)
        if tuple(first.shape) != (1, 16, 1, 48, 40):
            raise ValueError(
                f"Unexpected Wan2.1 first-frame latent {tuple(first.shape)}"
            )
        rgb = ((first_image + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
        clip = encoders.encode_image_context(rgb).to(encoders.device, encoders.dtype)
        formatted_prompt = DEFAULT_PROMPT.format(task=prompt)
        text = self._encode_reference_text(encoders, [formatted_prompt]).to(
            encoders.device, encoders.dtype
        )
        raw_state = torch.from_numpy(validate_state(state))
        state_tensor = self.processor.preprocess_state(raw_state).to(
            encoders.device, encoders.dtype
        )
        observation = self._EncodedObservation(
            first,
            clip,
            text,
            torch.ones(text.shape[:2], device=text.device, dtype=torch.bool),
            state_tensor,
            torch.ones_like(state_tensor, dtype=torch.bool),
            action_profiles=(self.profile,),
            unmasked_cross_attention=True,
        )

        def noise(shape):
            """Retain the source ``NativeModel.infer_action.noise`` implementation with documented adaptations.

            Provenance:
                Adapted from archived NOE source::NativeModel.infer_action.noise; see module
                provenance (F007).
            """
            generator = torch.Generator(device=self.rand_device).manual_seed(int(seed))
            return torch.randn(
                shape, generator=generator, device=self.rand_device, dtype=torch.float32
            ).to(first)

        video = self._clamp_video_observation(noise((1, 16, 3, 48, 40)), observation)
        action = noise((1, 32, 16))
        video_scheduler = self._scheduler(shift=self.video_shift)
        action_scheduler = self._scheduler(shift=self.action_shift)
        video_times, video_deltas = video_scheduler.build_inference_schedule(
            10, video.device, video.dtype
        )
        action_times, action_deltas = action_scheduler.build_inference_schedule(
            10, action.device, action.dtype
        )
        _, result = self._build_denoising_path("mutual").run(
            self.model.denoiser,
            observation,
            video,
            action,
            video_scheduler=video_scheduler,
            action_scheduler=action_scheduler,
            video_times=video_times,
            video_deltas=video_deltas,
            action_times=action_times,
            action_deltas=action_deltas,
            action_valid=torch.ones_like(action, dtype=torch.bool),
        )
        denormalized = denormalize_action_on_cpu(self.processor, result[0])
        return validate_action(denormalized)
