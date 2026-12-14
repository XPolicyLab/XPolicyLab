"""WAM action/state normalization and processing.

Reimplements the normalization, delta-action, and action-state merger logic
from FastWAM's ``FastWAMProcessor`` + ``LinearNormalizer`` + ``ConcatLeftAlign``
so that internal integration carries no runtime dependency on the ``fastwam`` package.

Provenance:
    Internal source: archived NOE extraction (F036).
    Source SHA256: a0c4f25c300bdc9e102b45fb98d386f0d896ed122196ac23c5b16e4860473421.
    Upstream: FastWAM: FastWAMProcessor, BaseProcessor, normalizer.py, action_state_merger.py and base_lerobot_dataset.py (reimplemented).
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F036 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
    Public comparison revision: FastWAM 7faa71108368fbb3b6885649f112af607427a2d4.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import torch
from filelock import FileLock

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .wam_video_dataset import _EpisodeParquetStore


def _meta_indices(meta: Dict[str, Any]) -> Optional[List[int]]:
    """Retain the source ``_meta_indices`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_meta_indices; see module provenance (F036).
    """
    indices = meta.get("indices", meta.get("raw_indices", None))
    if indices is None:
        return None
    return [int(i) for i in indices]


def _select_last_dim(x: torch.Tensor, indices: Optional[List[int]]) -> torch.Tensor:
    """Retain the source ``_select_last_dim`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_select_last_dim; see module provenance (F036).
    """
    if indices is None:
        return x
    idx = torch.as_tensor(indices, dtype=torch.long, device=x.device)
    return x.index_select(-1, idx)


def _maybe_select_stats_for_meta(
    stats: Dict[str, torch.Tensor], meta: Dict[str, Any]
) -> Dict[str, torch.Tensor]:
    """Crop loaded raw-dim stats to the configured model dims when needed.

    Provenance:
        Extracted from archived NOE source::_maybe_select_stats_for_meta; see module provenance
        (F036).
    """
    expected_dim = int(meta["shape"])
    indices = _meta_indices(meta)
    selected: Dict[str, torch.Tensor] = {}
    for key, value in stats.items():
        if not torch.is_tensor(value) or value.ndim == 0:
            selected[key] = value
            continue
        if value.shape[-1] == expected_dim:
            selected[key] = value
            continue
        if indices is None:
            raise ValueError(
                f"Normalizer stats for {meta['key']} have last dim {value.shape[-1]} "
                f"but shape_meta declares {expected_dim}; set `indices` to select raw dims."
            )
        if max(indices, default=-1) >= value.shape[-1] or min(indices, default=0) < 0:
            raise ValueError(
                f"shape_meta indices {indices} are out of range for stats dim {value.shape[-1]}"
            )
        selected[key] = _select_last_dim(value, indices)
    return selected


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


class SingleFieldLinearNormalizer:
    """Affine normalizer for a single action/state field.

    For ``min/max`` mode the mapping is::

        x_norm = (x - input_min) / (input_max - input_min) * 2 - 1

    i.e. the output lives in ``[-1, 1]``.  ``forward`` also clamps to
    ``[-5, 5]`` for numerical safety.

    Provenance:
        Extracted from archived NOE source::SingleFieldLinearNormalizer; see module provenance
        (F036). Reimplemented from the corresponding FastWAM processing primitive.
    """

    STD_REG = 1e-8
    RANGE_TOL = 1e-4
    OUTPUT_MAX = 1.0
    OUTPUT_MIN = -1.0

    def __init__(self, stats: Dict[str, torch.Tensor], mode: str = "min/max"):
        """Retain the source ``SingleFieldLinearNormalizer.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SingleFieldLinearNormalizer.__init__; see module
            provenance (F036). Reimplemented from the corresponding FastWAM processing
            primitive.
        """
        self.stats = stats
        self.mode = mode

        if mode == "z-score":
            input_mean = stats["mean"]
            input_std = stats["std"]
            self.scale = 1.0 / (input_std + self.STD_REG)
            self.offset = -input_mean / (input_std + self.STD_REG)
        else:
            if mode == "min/max":
                input_min, input_max = stats["min"], stats["max"]
            elif mode == "q01/q99":
                input_min, input_max = stats["q01"], stats["q99"]
            else:
                lo, hi = map(float, mode.split("/"))
                input_min = torch.full_like(stats["min"], lo)
                input_max = torch.full_like(stats["max"], hi)

            input_range = input_max - input_min
            ignore_dim = input_range < self.RANGE_TOL
            input_range[ignore_dim] = self.OUTPUT_MAX - self.OUTPUT_MIN

            self.scale = (self.OUTPUT_MAX - self.OUTPUT_MIN) / input_range
            self.offset = self.OUTPUT_MIN - self.scale * input_min
            self.offset[ignore_dim] = (
                self.OUTPUT_MAX + self.OUTPUT_MIN
            ) / 2 - input_min[ignore_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retain the source ``SingleFieldLinearNormalizer.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SingleFieldLinearNormalizer.forward; see module
            provenance (F036). Reimplemented from the corresponding FastWAM processing
            primitive.
        """
        return torch.clamp(x * self.scale + self.offset, -5.0, 5.0)

    def backward(self, x: torch.Tensor) -> torch.Tensor:
        """Retain the source ``SingleFieldLinearNormalizer.backward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SingleFieldLinearNormalizer.backward; see module
            provenance (F036). Reimplemented from the corresponding FastWAM processing
            primitive.
        """
        return (x - self.offset) / self.scale


class LinearNormalizer:
    """Per-field normalizer for action and state dictionaries.

    Provenance:
        Extracted from archived NOE source::LinearNormalizer; see module provenance (F036).
        Reimplemented from the corresponding FastWAM processing primitive.
    """

    def __init__(
        self,
        shape_meta: Dict[str, Any],
        use_stepwise_action_norm: bool,
        default_mode: str,
        exception_mode: Optional[Dict[str, Dict[str, str]]],
        stats: Dict[str, Any],
    ):
        """Retain the source ``LinearNormalizer.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::LinearNormalizer.__init__; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        self.normalizers: Dict[str, Dict[str, SingleFieldLinearNormalizer]] = {
            "action": {},
            "state": {},
        }
        self.stats = stats

        for meta in shape_meta["action"]:
            key = meta["key"]
            prefix = "stepwise_" if use_stepwise_action_norm else "global_"
            cur_stats = {
                k.removeprefix(prefix): v
                for k, v in stats["action"][key].items()
                if k.startswith(prefix)
            }
            cur_stats = _maybe_select_stats_for_meta(cur_stats, meta)
            mode = default_mode
            if (
                exception_mode
                and "action" in exception_mode
                and key in exception_mode["action"]
            ):
                mode = exception_mode["action"][key]
            self.normalizers["action"][key] = SingleFieldLinearNormalizer(
                cur_stats, mode
            )

        for meta in shape_meta["state"]:
            key = meta["key"]
            cur_stats = {
                k.removeprefix("global_"): v
                for k, v in stats["state"][key].items()
                if k.startswith("global_")
            }
            cur_stats = _maybe_select_stats_for_meta(cur_stats, meta)
            mode = default_mode
            if (
                exception_mode
                and "state" in exception_mode
                and key in exception_mode["state"]
            ):
                mode = exception_mode["state"][key]
            self.normalizers["state"][key] = SingleFieldLinearNormalizer(
                cur_stats, mode
            )

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Retain the source ``LinearNormalizer.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::LinearNormalizer.forward; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        if "action" in batch:
            for key, norm in self.normalizers["action"].items():
                batch["action"][key] = norm.forward(batch["action"][key])
        for key, norm in self.normalizers["state"].items():
            batch["state"][key] = norm.forward(batch["state"][key])
        return batch

    def backward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Retain the source ``LinearNormalizer.backward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::LinearNormalizer.backward; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        for key, norm in self.normalizers["action"].items():
            batch["action"][key] = norm.backward(batch["action"][key])
        for key, norm in self.normalizers["state"].items():
            batch["state"][key] = norm.backward(batch["state"][key])
        return batch


# ---------------------------------------------------------------------------
# Action-state concatenation
# ---------------------------------------------------------------------------


class ConcatLeftAlign:
    """Concatenate per-key action/state dicts into flat tensors.

    ``forward``:  ``{key: [T, D_k]} -> [T, sum(D_k)]`` + ``dim_is_pad``
    ``backward``: ``[B, T, D] -> {key: [B, T, D_k]}``  (inverse)

    Provenance:
        Extracted from archived NOE source::ConcatLeftAlign; see module provenance (F036).
        Reimplemented from the corresponding FastWAM processing primitive.
    """

    def __init__(self, shape_meta: Dict[str, Any]):
        """Retain the source ``ConcatLeftAlign.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ConcatLeftAlign.__init__; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        self.action_meta = shape_meta["action"]
        self.state_meta = shape_meta["state"]

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Retain the source ``ConcatLeftAlign.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ConcatLeftAlign.forward; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        if "action" in batch:
            batch["action"] = self._concat(batch["action"], self.action_meta)
            batch["action"], batch["action_dim_is_pad"] = self._pad(
                batch["action"], None
            )
        batch["state"] = self._concat(batch["state"], self.state_meta)
        batch["state"], batch["state_dim_is_pad"] = self._pad(batch["state"], None)
        return batch

    def backward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Retain the source ``ConcatLeftAlign.backward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ConcatLeftAlign.backward; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        batch["action"] = self._crop(batch["action"], self.action_meta)
        batch["action"] = self._split(batch["action"], self.action_meta)
        batch["state"] = self._crop(batch["state"], self.state_meta)
        batch["state"] = self._split(batch["state"], self.state_meta)
        return batch

    @staticmethod
    def _concat(x: Dict[str, torch.Tensor], meta: List[Dict]) -> torch.Tensor:
        """Retain the source ``ConcatLeftAlign._concat`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ConcatLeftAlign._concat; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        return torch.cat([x[m["key"]] for m in meta], dim=-1)

    @staticmethod
    def _pad(x: torch.Tensor, dim: Optional[int]):
        """Retain the source ``ConcatLeftAlign._pad`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ConcatLeftAlign._pad; see module provenance (F036).
            Reimplemented from the corresponding FastWAM processing primitive.
        """
        if dim is None:
            dim = x.shape[-1]
        assert x.ndim == 2 and x.shape[-1] <= dim
        pad_dim = dim - x.shape[-1]
        x_padded = torch.nn.functional.pad(x, (0, pad_dim))
        mask = torch.zeros_like(x[0]).bool()
        mask = torch.nn.functional.pad(mask, (0, pad_dim), value=True)
        return x_padded, mask

    @staticmethod
    def _crop(x: torch.Tensor, meta: List[Dict]) -> torch.Tensor:
        """Retain the source ``ConcatLeftAlign._crop`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ConcatLeftAlign._crop; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        assert x.ndim == 3
        dim = sum(m["shape"] for m in meta)
        return x[:, :, :dim]

    @staticmethod
    def _split(x: torch.Tensor, meta: List[Dict]) -> Dict[str, torch.Tensor]:
        """Retain the source ``ConcatLeftAlign._split`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ConcatLeftAlign._split; see module provenance
            (F036). Reimplemented from the corresponding FastWAM processing primitive.
        """
        assert x.ndim == 3
        out: Dict[str, torch.Tensor] = {}
        idx = 0
        for m in meta:
            key, dim = m["key"], m["shape"]
            out[key] = x[:, :, idx : idx + dim]
            idx += dim
        return out


# ---------------------------------------------------------------------------
# Sliding window helper (for stats computation)
# ---------------------------------------------------------------------------


def sliding_window_with_replication(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """``[N, D] -> [N, window_size, D]`` with end-of-episode replication.

    Provenance:
        Extracted from archived NOE source::sliding_window_with_replication; see module
        provenance (F036). Reimplemented from the corresponding FastWAM processing
        primitive.
    """
    assert x.dim() == 2 and window_size > 0
    N = x.shape[0]
    i_idx = torch.arange(N).unsqueeze(1)
    j_idx = torch.arange(window_size).unsqueeze(0)
    indices = torch.clamp(i_idx + j_idx, max=N - 1)
    return x[indices]


# ---------------------------------------------------------------------------
# WAMProcessor
# ---------------------------------------------------------------------------


class WAMProcessor:
    """Action/state normalization, delta-action, and concat for WAM.

    This replaces ``fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor``
    with the subset of logic relevant to WAM training.

    Provenance:
        Extracted from archived NOE source::WAMProcessor; see module provenance (F036).
        Reimplements FastWAMProcessor and BaseProcessor behavior in NOE integration.
    """

    def __init__(
        self,
        shape_meta: Dict[str, Any],
        num_obs_steps: int,
        action_output_dim: int = 7,
        proprio_output_dim: int = 8,
        use_stepwise_action_norm: bool = False,
        norm_default_mode: str = "min/max",
        norm_exception_mode: Optional[Dict] = None,
        delta_action_dim_mask: Optional[List[bool]] = None,
    ):
        """Retain the source ``WAMProcessor.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMProcessor.__init__; see module provenance
            (F036).
        """
        self.shape_meta = shape_meta
        self.num_obs_steps = num_obs_steps
        self.action_output_dim = action_output_dim
        self.proprio_output_dim = proprio_output_dim
        self.use_stepwise_action_norm = use_stepwise_action_norm
        self.norm_default_mode = norm_default_mode
        self.norm_exception_mode = norm_exception_mode

        self._normalizer: Optional[LinearNormalizer] = None
        self._action_state_merger: Optional[ConcatLeftAlign] = None

        if delta_action_dim_mask is not None:
            if isinstance(delta_action_dim_mask, list):
                delta_action_dim_mask = {"default": delta_action_dim_mask}
            self.delta_action_dim_mask: Optional[Dict[str, torch.Tensor]] = {}
            action_meta = shape_meta["action"]
            for meta in action_meta:
                key = meta["key"]
                mask = delta_action_dim_mask.get(key)
                if mask is None:
                    raise ValueError(
                        f"delta_action_dim_mask missing key '{key}'. "
                        f"Available: {list(delta_action_dim_mask.keys())}"
                    )
                expected_dim = meta["shape"]
                if len(mask) != expected_dim:
                    raise ValueError(
                        f"delta_action_dim_mask[{key}] length {len(mask)} != shape {expected_dim}"
                    )
                self.delta_action_dim_mask[key] = torch.as_tensor(
                    mask, dtype=torch.bool
                )
        else:
            self.delta_action_dim_mask = None

    @property
    def normalizer(self) -> LinearNormalizer:
        """Retain the source ``WAMProcessor.normalizer`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMProcessor.normalizer; see module provenance
            (F036).
        """
        if self._normalizer is None:
            raise ValueError(
                "Normalizer not set. Call set_normalizer_from_stats() first."
            )
        return self._normalizer

    @property
    def action_state_merger(self) -> ConcatLeftAlign:
        """Retain the source ``WAMProcessor.action_state_merger`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMProcessor.action_state_merger; see module
            provenance (F036).
        """
        if self._action_state_merger is None:
            self._action_state_merger = ConcatLeftAlign(self.shape_meta)
        return self._action_state_merger

    def set_normalizer_from_stats(self, dataset_stats: Dict[str, Any]):
        """Retain the source ``WAMProcessor.set_normalizer_from_stats`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMProcessor.set_normalizer_from_stats; see module
            provenance (F036).
        """
        self._normalizer = LinearNormalizer(
            shape_meta=self.shape_meta,
            use_stepwise_action_norm=self.use_stepwise_action_norm,
            default_mode=self.norm_default_mode,
            exception_mode=self.norm_exception_mode,
            stats=dataset_stats,
        )

    def preprocess(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize action/state and concatenate multi-key dicts into flat tensors.

        ``data`` must contain nested ``action`` and ``state`` dicts keyed by
        shape_meta keys, plus ``action_is_pad``, ``state_is_pad``,
        ``image_is_pad``, and ``instruction`` (string).

        Provenance:
            Extracted from archived NOE source::WAMProcessor.preprocess; see module provenance
            (F036).
        """
        sample: Dict[str, Any] = {}
        sample["instruction"] = data.get("task", "")
        sample["image_is_pad"] = data["image_is_pad"]
        provided_action_valid_mask = data.get("action_valid_mask")

        # Delta action: zero out padded delta dims
        if "action" in data and self.delta_action_dim_mask is not None:
            action_is_pad = torch.as_tensor(data["action_is_pad"], dtype=torch.bool)
            if action_is_pad.any():
                for key, dim_mask in self.delta_action_dim_mask.items():
                    cur_action = data["action"][key]
                    pad_delta_mask = action_is_pad.unsqueeze(1) & dim_mask.unsqueeze(0)
                    cur_action[pad_delta_mask] = 0.0

        # Normalize
        data = self.normalizer.forward(data)
        data = self.action_state_merger.forward(data)

        if "action" in data:
            action = data["action"]  # [T, D] after ConcatLeftAlign
            action_is_pad_1d = torch.as_tensor(data["action_is_pad"], dtype=torch.bool)
            # Broadcast to [T, D] to match VLA mask contract
            pad_valid_mask = (~action_is_pad_1d).unsqueeze(-1).expand_as(action)
            if provided_action_valid_mask is None:
                action_valid_mask = pad_valid_mask.to(torch.float32)
            else:
                action_valid_mask = torch.as_tensor(
                    provided_action_valid_mask,
                    dtype=torch.float32,
                    device=action.device,
                )
                if action_valid_mask.ndim == 1:
                    action_valid_mask = action_valid_mask.unsqueeze(-1).expand_as(
                        action
                    )
                if tuple(action_valid_mask.shape) != tuple(action.shape):
                    raise ValueError(
                        "action_valid_mask shape mismatch after processing: "
                        f"got {tuple(action_valid_mask.shape)} vs action {tuple(action.shape)}"
                    )
                action_valid_mask = action_valid_mask * pad_valid_mask.to(
                    action_valid_mask.dtype
                )
                action = action.masked_fill(action_valid_mask < 0.5, 0.0)
            sample["action"] = action
            sample["action_valid_mask"] = action_valid_mask

        if data.get("action_structural_mask") is not None:
            structural = torch.as_tensor(
                data["action_structural_mask"], dtype=torch.bool
            )
            sample["action_forward_valid_mask"] = (
                sample["action_valid_mask"].bool() | action_is_pad_1d[:, None]
            ) & structural
            sample["action"] = sample["action"].masked_fill(~structural, 0)
        state = data["state"]  # [T, D] after ConcatLeftAlign
        sample["state_vec"] = state
        state_is_pad_1d = torch.as_tensor(data["state_is_pad"], dtype=torch.bool)
        sample["state_mask"] = (
            (~state_is_pad_1d).unsqueeze(-1).expand_as(state).to(torch.float32)
        )

        if data.get("state_structural_mask") is not None:
            structural = torch.as_tensor(
                data["state_structural_mask"], dtype=torch.bool
            )
            sample["state_vec"] = state.masked_fill(~structural, 0)
            sample["state_mask"] *= structural
        image_is_pad = torch.as_tensor(data["image_is_pad"], dtype=torch.bool)
        sample["image_valid_mask"] = (~image_is_pad).to(torch.float32)

        return sample

    # ------------------------------------------------------------------
    # Inference helpers (single-observation, no padding masks)
    # ------------------------------------------------------------------

    @staticmethod
    def _split_by_meta(
        x: torch.Tensor, meta: List[Dict[str, Any]]
    ) -> Dict[str, torch.Tensor]:
        """Split a key-concatenated tensor into a per-key dict.

        Accepts either an already-aligned tensor ``[..., sum(shape_k)]`` or a
        raw tensor ``[..., sum(raw_shape_k)]``. When given raw dims (e.g. the
        8-D LIBERO proprio while ``shape`` is 7, or the 23-D nedf proprio while
        ``shape`` is 16), each key is split by its ``raw_shape`` and then
        selected via ``indices``. This mirrors the training-time alignment
        (dataset ``_align_dim`` + ``_select_last_dim``) so inference and
        training share one contract.

        Provenance:
            Extracted from archived NOE source::WAMProcessor._split_by_meta; see module provenance
            (F036).
        """
        aligned_total = sum(int(m["shape"]) for m in meta)
        raw_total = sum(int(m.get("raw_shape", m["shape"])) for m in meta)
        last = int(x.shape[-1])

        out: Dict[str, torch.Tensor] = {}
        idx = 0
        if last == aligned_total:
            for m in meta:
                dim = int(m["shape"])
                out[m["key"]] = x[..., idx : idx + dim]
                idx += dim
            return out
        if last == raw_total and raw_total != aligned_total:
            for m in meta:
                raw_dim = int(m.get("raw_shape", m["shape"]))
                seg = x[..., idx : idx + raw_dim]
                out[m["key"]] = _select_last_dim(seg, _meta_indices(m))
                idx += raw_dim
            return out
        raise ValueError(
            f"Expected last dim {aligned_total} (sum of shape_meta shapes)"
            + (
                f" or {raw_total} (sum of raw shapes)"
                if raw_total != aligned_total
                else ""
            )
            + f", got {last}."
        )

    def preprocess_state(self, state: torch.Tensor) -> torch.Tensor:
        """Normalize a single raw proprio vector into model ``proprio`` input.

        Mirrors the state branch of :meth:`preprocess`: the raw, key-concatenated
        proprio tensor (``[D_raw]`` or ``[1, D_raw]``) is split per
        ``shape_meta['state']`` key, per-key normalized, then left-aligned back
        into a flat ``[1, D]`` tensor consumed by ``FastWAM.infer_action``.

        Provenance:
            Extracted from archived NOE source::WAMProcessor.preprocess_state; see module
            provenance (F036).
        """
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim != 2:
            raise ValueError(f"state must be [D] or [1, D], got {tuple(state.shape)}")
        batch: Dict[str, Any] = {
            "state": self._split_by_meta(state, self.shape_meta["state"])
        }
        batch = self.normalizer.forward(batch)
        batch = self.action_state_merger.forward(batch)
        return batch["state"]

    def postprocess_action(self, action: torch.Tensor) -> torch.Tensor:
        """Inverse of the action branch of :meth:`preprocess`.

        Takes the model's normalized, left-aligned action output (``[T, D]`` or
        ``[1, T, D]``), crops padding, splits per ``shape_meta['action']`` key,
        denormalizes each key, and re-concatenates into a flat ``[T, action_dim]``
        tensor in dataset units (the client applies the sim gripper mapping).

        Provenance:
            Extracted from archived NOE source::WAMProcessor.postprocess_action; see module
            provenance (F036).
        """
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(
                f"action must be [T, D] or [1, T, D], got {tuple(action.shape)}"
            )
        action_meta = self.shape_meta["action"]
        cropped = ConcatLeftAlign._crop(action, action_meta)
        action_dict = ConcatLeftAlign._split(cropped, action_meta)
        for key, norm in self.normalizer.normalizers["action"].items():
            action_dict[key] = norm.backward(action_dict[key])
        merged = torch.cat([action_dict[m["key"]] for m in action_meta], dim=-1)
        return merged[0]

    # ------------------------------------------------------------------
    # Dataset stats computation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_dataset_stats(
        datasets_parquet: List["_EpisodeParquetStore"],
        shape_meta: Dict[str, Any],
        action_size: int,
    ) -> Dict[str, Any]:
        """Compute per-field normalization stats from episode-level parquet data.

        Mimics ``BaseLerobotDataset.get_dataset_stats`` exactly.

        Provenance:
            Extracted from archived NOE source::WAMProcessor.compute_dataset_stats; see module
            provenance (F036).
        """
        action_meta = shape_meta["action"]
        state_meta = shape_meta["state"]

        s_min: Dict[str, list] = defaultdict(list)
        s_max: Dict[str, list] = defaultdict(list)
        s_mean: Dict[str, list] = defaultdict(list)
        s_var: Dict[str, list] = defaultdict(list)
        s_q01: Dict[str, list] = defaultdict(list)
        s_q99: Dict[str, list] = defaultdict(list)

        a_min: Dict[str, list] = defaultdict(list)
        a_max: Dict[str, list] = defaultdict(list)
        a_mean: Dict[str, list] = defaultdict(list)
        a_var: Dict[str, list] = defaultdict(list)
        a_q01: Dict[str, list] = defaultdict(list)
        a_q99: Dict[str, list] = defaultdict(list)

        total_episodes = 0
        total_frames = 0

        for store in datasets_parquet:
            for ep_idx in range(store.num_episodes):
                ep_data = store.get_episode_data(ep_idx)
                total_episodes += 1
                total_frames += len(ep_data["frame_index"])

                for meta in state_meta:
                    key = meta["key"]
                    lerobot_key = (
                        f"observation.state.{key}"
                        if key != "default"
                        else "observation.state"
                    )
                    raw = torch.tensor(
                        np.stack(ep_data[lerobot_key].tolist()), dtype=torch.float32
                    )
                    if raw.ndim == 1:
                        raw = raw.unsqueeze(-1)
                    raw = _select_last_dim(raw, _meta_indices(meta))
                    raw = raw.unsqueeze(1)  # [N, 1, D]
                    s_min[key].append(raw.amin(0))
                    s_max[key].append(raw.amax(0))
                    s_mean[key].append(raw.mean(0))
                    s_var[key].append(raw.var(0))
                    s_q01[key].append(torch.quantile(raw.float(), 0.01, dim=0))
                    s_q99[key].append(torch.quantile(raw.float(), 0.99, dim=0))

                for meta in action_meta:
                    key = meta["key"]
                    lerobot_key = f"action.{key}" if key != "default" else "action"
                    raw = torch.tensor(
                        np.stack(ep_data[lerobot_key].tolist()), dtype=torch.float32
                    )
                    if raw.ndim == 1:
                        raw = raw.unsqueeze(-1)
                    raw = _select_last_dim(raw, _meta_indices(meta))
                    raw = sliding_window_with_replication(raw, action_size)  # [N, W, D]
                    a_min[key].append(raw.amin(0))
                    a_max[key].append(raw.amax(0))
                    a_mean[key].append(raw.mean(0))
                    a_var[key].append(raw.var(0))
                    a_q01[key].append(torch.quantile(raw.float(), 0.01, dim=0))
                    a_q99[key].append(torch.quantile(raw.float(), 0.99, dim=0))

        def _mean_std(means, varis):
            """Retain the source ``WAMProcessor.compute_dataset_stats._mean_std`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::WAMProcessor.compute_dataset_stats._mean_std; see
                module provenance (F036).
            """
            means_t = torch.stack(means)
            varis_t = torch.stack(varis)
            sw_mean = means_t.mean(0)
            sw_std = (varis_t + (means_t - sw_mean) ** 2).mean(0).sqrt()
            g_mean = means_t.mean((0, 1))
            g_std = (varis_t + (means_t - g_mean) ** 2).mean((0, 1)).sqrt()
            return sw_mean, sw_std, g_mean, g_std

        stats: Dict[str, Any] = {
            "state": defaultdict(dict),
            "action": defaultdict(dict),
            "num_episodes": total_episodes,
            "num_transition": total_frames,
        }

        for meta in state_meta:
            k = meta["key"]
            stats["state"][k]["stepwise_min"] = torch.stack(s_min[k]).amin(0)
            stats["state"][k]["stepwise_max"] = torch.stack(s_max[k]).amax(0)
            stats["state"][k]["global_min"] = stats["state"][k]["stepwise_min"].amin(0)
            stats["state"][k]["global_max"] = stats["state"][k]["stepwise_max"].amax(0)
            stats["state"][k]["stepwise_q01"] = torch.stack(s_q01[k]).amin(0)
            stats["state"][k]["stepwise_q99"] = torch.stack(s_q99[k]).amax(0)
            stats["state"][k]["global_q01"] = stats["state"][k]["stepwise_q01"].amin(0)
            stats["state"][k]["global_q99"] = stats["state"][k]["stepwise_q99"].amax(0)
            (
                stats["state"][k]["stepwise_mean"],
                stats["state"][k]["stepwise_std"],
                stats["state"][k]["global_mean"],
                stats["state"][k]["global_std"],
            ) = _mean_std(s_mean[k], s_var[k])

        for meta in action_meta:
            k = meta["key"]
            stats["action"][k]["stepwise_min"] = torch.stack(a_min[k]).amin(0)
            stats["action"][k]["stepwise_max"] = torch.stack(a_max[k]).amax(0)
            stats["action"][k]["global_min"] = stats["action"][k]["stepwise_min"].amin(
                0
            )
            stats["action"][k]["global_max"] = stats["action"][k]["stepwise_max"].amax(
                0
            )
            stats["action"][k]["stepwise_q01"] = torch.stack(a_q01[k]).amin(0)
            stats["action"][k]["stepwise_q99"] = torch.stack(a_q99[k]).amax(0)
            stats["action"][k]["global_q01"] = stats["action"][k]["stepwise_q01"].amin(
                0
            )
            stats["action"][k]["global_q99"] = stats["action"][k]["stepwise_q99"].amax(
                0
            )
            (
                stats["action"][k]["stepwise_mean"],
                stats["action"][k]["stepwise_std"],
                stats["action"][k]["global_mean"],
                stats["action"][k]["global_std"],
            ) = _mean_std(a_mean[k], a_var[k])

        return stats


# ---------------------------------------------------------------------------
# Stats I/O
# ---------------------------------------------------------------------------


def save_dataset_stats_to_json(dataset_stats: dict, file_path: str):
    """Retain the source ``save_dataset_stats_to_json`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::save_dataset_stats_to_json; see module provenance
        (F036).
    """

    def _convert(obj):
        """Retain the source ``save_dataset_stats_to_json._convert`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::save_dataset_stats_to_json._convert; see module
            provenance (F036).
        """
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy().tolist()
        if isinstance(obj, (defaultdict, dict)):
            return {k: _convert(v) for k, v in dict(obj).items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(i) for i in obj]
        return obj

    dest = Path(file_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(_convert(dataset_stats), f, ensure_ascii=False, indent=2)
        os.replace(temp_path, dest)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _dataset_stats_to_tensors(obj: Any) -> Any:
    """Retain the source ``_dataset_stats_to_tensors`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_dataset_stats_to_tensors; see module provenance
        (F036).
    """

    def _is_numeric_list(value: Any) -> bool:
        """Retain the source ``_dataset_stats_to_tensors._is_numeric_list`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_dataset_stats_to_tensors._is_numeric_list; see
            module provenance (F036).
        """
        if not isinstance(value, list) or not value:
            return isinstance(value, list)
        first = value[0]
        if isinstance(first, (int, float)):
            return all(isinstance(item, (int, float)) for item in value)
        if isinstance(first, list):
            return all(_is_numeric_list(item) for item in value)
        return False

    if isinstance(obj, dict):
        return {key: _dataset_stats_to_tensors(value) for key, value in obj.items()}
    if isinstance(obj, list) and _is_numeric_list(obj):
        return torch.from_numpy(np.array(obj)).to(torch.float32)
    if isinstance(obj, list):
        return [_dataset_stats_to_tensors(value) for value in obj]
    return obj


def _dataset_stats_equal(left, right):
    """Retain the source ``_dataset_stats_equal`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_dataset_stats_equal; see module provenance (F036).
    """
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _dataset_stats_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _dataset_stats_equal(a, b) for a, b in zip(left, right)
        )
    if torch.is_tensor(left) or torch.is_tensor(right):
        return (
            torch.is_tensor(left)
            and torch.is_tensor(right)
            and torch.equal(left, right)
        )
    return left == right


def load_or_materialize_dataset_stats(
    dest_path: str,
    *,
    source_path: Optional[str] = None,
    compute_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    missing_error: Optional[BaseException] = None,
    validate_fn: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    materialize: bool = True,
    validated_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load shared dataset stats, optionally validating and materializing them.

    Multi-rank FastWAM builds train then val against the same ``dataset_stats.json``.
    A non-atomic write lets one rank's val loader read another rank's in-progress
    dump and raise ``JSONDecodeError``. ``validate_fn`` may return replacement
    stats (for example, a freshly merged relative-action result); inference uses
    ``materialize=False`` so validation never rewrites the source or destination.

    Provenance:
        Extracted from archived NOE source::load_or_materialize_dataset_stats; see module
        provenance (F036).
    """
    if validated_stats is not None:
        if source_path is not None or compute_fn is not None or validate_fn is not None:
            raise ValueError("validated_stats cannot be combined with stats callbacks")
        stats = _dataset_stats_to_tensors(validated_stats)
        if materialize:
            dest = Path(dest_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            # All expensive immutable-source checks already ran outside the lock.
            # Only publication is serialized; identical train/rank copies reuse it.
            with FileLock(str(dest) + ".lock"):
                if not dest.is_file() or not _dataset_stats_equal(
                    load_dataset_stats_from_json(str(dest)), stats
                ):
                    save_dataset_stats_to_json(stats, str(dest))
        return stats
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest) + ".lock"):
        if source_path:
            stats = load_dataset_stats_from_json(str(source_path))
            if validate_fn is not None:
                validated = validate_fn(stats)
                if validated is not None:
                    stats = validated
            if materialize:
                save_dataset_stats_to_json(stats, str(dest))
            return _dataset_stats_to_tensors(stats)
        if dest.is_file():
            stats = load_dataset_stats_from_json(str(dest))
            if validate_fn is not None:
                validated = validate_fn(stats)
                if validated is not None:
                    stats = validated
                    if materialize:
                        save_dataset_stats_to_json(stats, str(dest))
            return _dataset_stats_to_tensors(stats)
        if compute_fn is not None:
            stats = compute_fn()
            if validate_fn is not None:
                validated = validate_fn(stats)
                if validated is not None:
                    stats = validated
            if materialize:
                save_dataset_stats_to_json(stats, str(dest))
            return _dataset_stats_to_tensors(stats)
        if missing_error is not None:
            raise missing_error
        raise FileNotFoundError(f"dataset stats file does not exist: {dest}")


def load_dataset_stats_from_json(file_path: str) -> Dict[str, Any]:
    """Retain the source ``load_dataset_stats_from_json`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::load_dataset_stats_from_json; see module provenance
        (F036).
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return _dataset_stats_to_tensors(data)
