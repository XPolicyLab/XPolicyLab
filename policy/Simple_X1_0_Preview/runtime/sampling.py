"""Chunk independent environments, then select the medoid in pose space."""

from dataclasses import replace
import logging

import numpy as np
import torch


logger = logging.getLogger(__name__)


class BatchedFlow:
    def __init__(self, model, size):
        self.wrapped = model
        self.size = size

    def __getattr__(self, key):
        return getattr(self.wrapped, key)

    def predict_action(self, examples, *, initial_noise=None, **kwargs):
        parts = []
        for first in range(0, len(examples), self.size):
            window = slice(first, first + self.size)
            noise = None if initial_noise is None else initial_noise[window]
            predict = getattr(self.wrapped, "predict_action_rows", self.wrapped.predict_action)
            result = predict(examples[window], initial_noise=noise, **kwargs)
            if (result["contract_sha256"], result["stats_sha256"]) != (
                self.contract.sha256,
                self.normalizer.sha256,
            ):
                raise ValueError("action contract changed between batches")
            rows = np.asarray(result["normalized_actions"])
            if rows.shape != (len(examples[window]), self.contract.horizon, self.contract.action_dim):
                raise ValueError("unexpected action shape in microbatch")
            parts.append(rows)
        actions = np.concatenate(parts)
        failed = np.flatnonzero(~np.isfinite(actions).all(axis=(1, 2)))
        actions[failed] = 0
        return dict(
            **({"failed_slots": failed.tolist()} if failed.size else {}),
            normalized_actions=actions,
            contract_sha256=self.contract.sha256,
            stats_sha256=self.normalizer.sha256,
        )


def expand_sample(context, index, count):
    def expand(x):
        return None if x is None else x[index : index + 1].expand(count, *x.shape[1:])

    return replace(
        context,
        keys=tuple(map(expand, context.keys)),
        values=tuple(map(expand, context.values)),
        valid_mask=expand(context.valid_mask),
        continuation_cos=expand(context.continuation_cos),
        continuation_sin=expand(context.continuation_sin),
        final_summary=expand(context.final_summary),
        continuation_start=expand(context.continuation_start),
        linear_states=(),
    )


class MedoidFlow(BatchedFlow):
    def __init__(self, model, size, count, horizon):
        super().__init__(model, size)
        self.count = count
        self.horizon = horizon

    @torch.inference_mode()
    def predict_action(self, examples, *, initial_noise=None, num_inference_timesteps):
        selected, failed = [], []
        shape = (self.count, self.contract.horizon, self.contract.action_dim)
        for start in range(0, len(examples), self.size):
            batch = examples[start : start + self.size]
            context, _ = self.wrapped._encode_motion_native_context(batch)
            with self.wrapped._action_autocast():
                for i in range(len(batch)):
                    expanded = expand_sample(context, i, self.count)
                    if initial_noise is None:
                        noise = torch.randn(shape, device=context.device, dtype=context.dtype)
                    else:
                        noise = torch.as_tensor(
                            initial_noise[start + i], device=context.device, dtype=context.dtype
                        ).reshape(shape)
                    prediction = self.wrapped._action_head.prediction_output(
                        expanded,
                        initial_noise=noise,
                        num_inference_timesteps=num_inference_timesteps,
                    )
                    candidates = prediction.require_normalized_actions(
                        expected_contract=self.wrapped.expected_action_contract
                    )
                    if tuple(candidates.shape) != shape:
                        raise ValueError("unexpected candidate shape")
                    finite = torch.isfinite(candidates).all(dim=(1, 2))
                    if not finite.all():
                        candidates = candidates[finite]
                        logger.warning("Slot %d has %d finite candidates", start + i, len(candidates))
                    count = len(candidates)
                    if count == 0:
                        failed.append(start + i)
                        selected.append(candidates.new_zeros(shape[1:]))
                        continue
                    if count == 1:
                        selected.append(candidates[0])
                        continue
                    pose_indices = [*range(9), *range(10, 19)]
                    poses = (
                        candidates[..., pose_indices]
                        .float()[:, : self.horizon]
                        .reshape(count, -1)
                    )
                    distance = torch.cdist(poses, poses).sum(1) / (count - 1)
                    selected.append(candidates[distance.argmin()])
        return dict(
            **({"failed_slots": failed} if failed else {}),
            normalized_actions=torch.stack(selected).float().cpu().numpy(),
            contract_sha256=self.contract.sha256,
            stats_sha256=self.normalizer.sha256,
        )
