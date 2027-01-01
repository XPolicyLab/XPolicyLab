"""Configurable EE16 temporal ensemble supporting baseline 90/10 SE(3)-antipodal blending and exponential multi-chunk replanning."""
from __future__ import annotations

from collections import deque
import math

import numpy as np


def _normalize_quats_inplace(arr: np.ndarray) -> None:
    for sl in (slice(3, 7), slice(11, 15)):
        q = arr[:, sl].copy()
        n = np.linalg.norm(q, axis=-1, keepdims=True)
        if np.any(n < 1e-8):
            raise ValueError("Cannot normalize a zero-norm quaternion")
        arr[:, sl] = q / n


class TemporalEnsemble:
    """Two-chunk (0.9/0.1) or multi-chunk exponential temporal ensemble for 16-DoF dual-arm EE poses."""

    def __init__(
        self,
        horizon: int = 32,
        replan_steps: int = 16,
        mode: str = "two_chunk",
        new_weight: float = 0.9,
        old_weight: float = 0.1,
        decay: float = 1.3862943611198906,
        normalize_chunk0_quat: bool = False,
        sharp_gripper: bool = False,
    ):
        self.horizon = int(horizon)
        self.replan_steps = int(replan_steps)
        if self.horizon != 32 or self.replan_steps < 1 or self.horizon % self.replan_steps != 0:
            raise ValueError(f"Expected horizon=32 divisible by replan_steps, got ({horizon}, {replan_steps})")
        self.mode = str(mode or "two_chunk").strip().lower()
        self.new_weight = float(new_weight)
        self.old_weight = float(old_weight)
        self.decay = float(decay)
        self.normalize_chunk0_quat = bool(normalize_chunk0_quat)
        self.sharp_gripper = bool(sharp_gripper)
        self.max_overlap = self.horizon // self.replan_steps
        if self.mode == "two_chunk":
            if (self.horizon, self.replan_steps) != (32, 16):
                raise ValueError("two_chunk ensemble requires horizon=32 and replan_steps=16")
            if abs(self.new_weight + self.old_weight - 1.0) > 1e-6:
                raise ValueError("two_chunk weights must sum to 1.0")
        elif self.mode == "exp_multi":
            if self.decay < 0:
                raise ValueError("exp_multi decay must be non-negative")
        else:
            raise ValueError(f"Unsupported temporal ensemble mode: {self.mode!r}")
        self.previous: np.ndarray | None = None
        self.history: deque[np.ndarray] = deque(maxlen=self.max_overlap)
        self.step = 0
        self.last_info: dict | None = None

    def apply(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.shape != (self.horizon, 16) or not np.isfinite(chunk).all():
            raise ValueError(f"Expected a finite [{self.horizon},16] action prediction")
        R = self.replan_steps
        new = chunk[:R]

        if self.mode == "two_chunk":
            old = None if self.previous is None else self.previous[R : 2 * R]
            if old is None:
                output = new.copy()
                if self.normalize_chunk0_quat:
                    _normalize_quats_inplace(output)
            else:
                output = self.new_weight * new + self.old_weight * old
                for sl in (slice(3, 7), slice(11, 15)):
                    qnew, qold = new[:, sl].copy(), old[:, sl].copy()
                    nnew = np.linalg.norm(qnew, axis=-1, keepdims=True)
                    nold = np.linalg.norm(qold, axis=-1, keepdims=True)
                    if np.any(nnew < 1e-8) or np.any(nold < 1e-8):
                        raise ValueError("Cannot ensemble a zero-norm quaternion")
                    qnew /= nnew
                    qold /= nold
                    qold *= np.where(np.sum(qnew * qold, axis=-1, keepdims=True) < 0, -1, 1)
                    blended = self.new_weight * qnew + self.old_weight * qold
                    output[:, sl] = blended / np.linalg.norm(blended, axis=-1, keepdims=True)
                if self.sharp_gripper:
                    output[:, 7] = new[:, 7]
                    output[:, 15] = new[:, 15]
            self.last_info = dict(
                start_step=self.step,
                horizon=self.horizon,
                executed=R,
                mode=self.mode,
                new_weight=self.new_weight,
                old_weight=self.old_weight,
                normalize_chunk0_quat=self.normalize_chunk0_quat,
                sharp_gripper=self.sharp_gripper,
                overlap=old is not None,
                new_chunk=chunk.copy(),
                old_aligned=None if old is None else old.copy(),
                output=output.copy(),
            )
            self.previous = chunk.copy()
            self.step += R
            return output

        aligned_slices = [new.copy()]
        for age, past_chunk in enumerate(self.history, start=1):
            start = age * R
            end = start + R
            if end <= self.horizon:
                aligned_slices.append(past_chunk[start:end].copy())

        if len(aligned_slices) == 1:
            output = new.copy()
            if self.normalize_chunk0_quat:
                _normalize_quats_inplace(output)
            weights = [1.0]
        else:
            raw_w = np.array([math.exp(-self.decay * age) for age in range(len(aligned_slices))], dtype=np.float32)
            norm_w = raw_w / float(np.sum(raw_w))
            weights = [float(x) for x in norm_w]
            stacked = np.stack(aligned_slices, axis=0)
            output = np.tensordot(norm_w, stacked, axes=(0, 0)).astype(np.float32)
            for sl in (slice(3, 7), slice(11, 15)):
                q_ref = aligned_slices[0][:, sl].copy()
                n_ref = np.linalg.norm(q_ref, axis=-1, keepdims=True)
                if np.any(n_ref < 1e-8):
                    raise ValueError("Cannot ensemble a zero-norm reference quaternion")
                q_ref /= n_ref
                blended = norm_w[0] * q_ref
                for k in range(1, len(aligned_slices)):
                    qk = aligned_slices[k][:, sl].copy()
                    nk = np.linalg.norm(qk, axis=-1, keepdims=True)
                    if np.any(nk < 1e-8):
                        raise ValueError("Cannot ensemble a zero-norm historical quaternion")
                    qk /= nk
                    qk *= np.where(np.sum(q_ref * qk, axis=-1, keepdims=True) < 0, -1.0, 1.0)
                    blended = blended + norm_w[k] * qk
                output[:, sl] = blended / np.linalg.norm(blended, axis=-1, keepdims=True)
            if self.sharp_gripper:
                output[:, 7] = new[:, 7]
                output[:, 15] = new[:, 15]

        self.history.appendleft(chunk.copy())
        self.last_info = dict(
            start_step=self.step,
            horizon=self.horizon,
            executed=R,
            mode=self.mode,
            weights=weights,
            normalize_chunk0_quat=self.normalize_chunk0_quat,
            sharp_gripper=self.sharp_gripper,
            overlap=len(aligned_slices) > 1,
            output=output.copy(),
        )
        self.step += R
        return output
