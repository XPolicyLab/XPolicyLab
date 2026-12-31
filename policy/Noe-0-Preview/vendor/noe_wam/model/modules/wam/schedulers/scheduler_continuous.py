"""Provide the frozen scheduler_continuous implementation.

Provenance:
    Internal source: archived NOE extraction (F049).
    Source SHA256: 1b9c17b8e8d60b36c5e39fa9e9293c0f1e122f3e1b7cee4952c51f95280585a4.
    Upstream: FastWAM: src/fastwam/models/wan22/schedulers/scheduler_continuous.py
    Local changes: The internal integration adaptation adds CPU-generator training draws; inference schedule and Euler update match FastWAM.
    Audit record: F049 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
    Public comparison revision: FastWAM 7faa71108368fbb3b6885649f112af607427a2d4.
"""

import torch


class WanContinuousFlowMatchScheduler:
    """Continuous-time Flow-Matching scheduler with shift-based sampling.

    Provenance:
        Extracted from archived NOE source::WanContinuousFlowMatchScheduler; see module
        provenance (F049). FastWAM lineage via internal integration; see the pinned comparison in the
        module record.
    """

    def __init__(
        self, num_train_timesteps: int = 1000, shift: float = 5.0, eps: float = 1e-10
    ):
        """Retain the source ``WanContinuousFlowMatchScheduler.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanContinuousFlowMatchScheduler.__init__; see
            module provenance (F049). FastWAM lineage via internal integration; see the pinned comparison in
            the module record.
        """
        if num_train_timesteps <= 0:
            raise ValueError(
                f"`num_train_timesteps` must be positive, got {num_train_timesteps}"
            )
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.eps = float(eps)
        self._y_min, self._weight_norm_const = self._precompute_training_weight_stats()

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        """Retain the source ``WanContinuousFlowMatchScheduler._phi`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanContinuousFlowMatchScheduler._phi; see module
            provenance (F049). FastWAM lineage via internal integration; see the pinned comparison in the
            module record.
        """
        return shift * u / (1.0 + (shift - 1.0) * u)

    def _precompute_training_weight_stats(self) -> tuple[float, float]:
        """Retain the source ``WanContinuousFlowMatchScheduler._precompute_training_weight_stats`` implementation with documented adaptations.

        Provenance:
            Extracted from
            archived NOE source::WanContinuousFlowMatchScheduler._precompute_training_weight_stats;
            see module provenance (F049). FastWAM lineage via internal integration; see the pinned comparison
            in the module record.
        """
        steps = self.num_train_timesteps
        u_grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
        t_grid = self._phi(u_grid, self.shift) * float(steps)
        y_grid = torch.exp(-2.0 * ((t_grid - (steps / 2.0)) / steps) ** 2)
        y_min = float(y_grid.min().item())
        y_shifted_grid = y_grid - y_min
        norm_const = float(y_shifted_grid.mean().item())
        return y_min, norm_const

    def sample_training_t(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Retain the source ``WanContinuousFlowMatchScheduler.sample_training_t`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanContinuousFlowMatchScheduler.sample_training_t;
            see module provenance (F049). FastWAM lineage via internal integration; see the pinned comparison
            in the module record.
        """
        if batch_size <= 0:
            raise ValueError(f"`batch_size` must be positive, got {batch_size}")
        # CPU generator + host draw keeps eval seeds device-agnostic and stable.
        if generator is not None:
            u = torch.rand(
                (batch_size,),
                device="cpu",
                dtype=torch.float32,
                generator=generator,
            ).to(device=device)
        else:
            u = torch.rand((batch_size,), device=device, dtype=torch.float32)
        sigma = self._phi(u, self.shift)
        timestep = sigma * float(self.num_train_timesteps)
        return timestep.to(dtype=dtype)

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        """Retain the source ``WanContinuousFlowMatchScheduler.training_weight`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanContinuousFlowMatchScheduler.training_weight;
            see module provenance (F049). FastWAM lineage via internal integration; see the pinned comparison
            in the module record.
        """
        t = timestep.to(dtype=torch.float32)
        steps = float(self.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        y_shifted = y - self._y_min
        weight = y_shifted / (self._weight_norm_const + self.eps)
        if weight.numel() == 1:
            return weight.reshape(())
        return weight

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        """Retain the source ``WanContinuousFlowMatchScheduler.add_noise`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanContinuousFlowMatchScheduler.add_noise; see
            module provenance (F049). FastWAM lineage via internal integration; see the pinned comparison in
            the module record.
        """
        sigma = (timestep / float(self.num_train_timesteps)).to(
            original_samples.device, dtype=original_samples.dtype
        )
        if sigma.ndim == 0:
            return (1 - sigma) * original_samples + sigma * noise
        sigma = sigma.view(-1, *([1] * (original_samples.ndim - 1)))
        return (1 - sigma) * original_samples + sigma * noise

    @staticmethod
    def training_target(
        sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        """Retain the source ``WanContinuousFlowMatchScheduler.training_target`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanContinuousFlowMatchScheduler.training_target;
            see module provenance (F049). FastWAM lineage via internal integration; see the pinned comparison
            in the module record.
        """
        del timestep
        return noise - sample

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retain the source ``WanContinuousFlowMatchScheduler.build_inference_schedule`` implementation with documented adaptations.

        Provenance:
            Extracted from
            archived NOE source::WanContinuousFlowMatchScheduler.build_inference_schedule; see
            module provenance (F049). FastWAM lineage via internal integration; see the pinned comparison in
            the module record.
        """
        if num_inference_steps <= 0:
            raise ValueError(
                f"`num_inference_steps` must be positive, got {num_inference_steps}"
            )
        shift = self.shift if shift_override is None else float(shift_override)
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")

        u_steps = torch.linspace(
            1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32
        )
        sigma_steps = self._phi(u_steps, shift)
        timesteps = sigma_steps[:-1] * float(self.num_train_timesteps)
        deltas = sigma_steps[1:] - sigma_steps[:-1]
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @staticmethod
    def step(
        model_output: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor
    ) -> torch.Tensor:
        """Retain the source ``WanContinuousFlowMatchScheduler.step`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanContinuousFlowMatchScheduler.step; see module
            provenance (F049). FastWAM lineage via internal integration; see the pinned comparison in the
            module record.
        """
        delta = delta.to(sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        delta = delta.view(-1, *([1] * (sample.ndim - 1)))
        return sample + model_output * delta
