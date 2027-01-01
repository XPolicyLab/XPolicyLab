"""EE16 normalization and Hydra checkpoint processors."""
from __future__ import annotations

import json
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

import torch
import torch.nn as nn
from torch.nn.functional import pad

ConstConstStr = Annotated[str, "format: 'const_min/const_max'"]
NormMode = Union[Literal["min/max", "q01/q99", "z-score"], ConstConstStr]


class SingleFieldLinearNormalizer:
    """Per-field linear normalizer supporting `z-score`, `min/max`, `q01/q99`, and symmetric clamping."""

    std_reg = 1e-8
    range_tol = 1e-4
    output_max = 1.0
    output_min = -1.0

    def __init__(self, stats: dict[str, torch.Tensor], mode: NormMode = "min/max", clamp_limit: Optional[float] = 5.0):
        self.stats = stats
        self.mode = mode
        if clamp_limit is not None and float(clamp_limit) <= 0.0:
            raise ValueError(f"`clamp_limit` must be positive or None, got {clamp_limit}")
        self.clamp_limit = None if clamp_limit is None else float(clamp_limit)

        if mode == "z-score":
            input_mean, input_std = stats["mean"], stats["std"]
            scale = 1.0 / (input_std + self.std_reg)
            offset = -input_mean / (input_std + self.std_reg)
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
            ignore_dim = input_range < self.range_tol
            input_range[ignore_dim] = self.output_max - self.output_min
            scale = (self.output_max - self.output_min) / input_range
            offset = self.output_min - scale * input_min
            offset[ignore_dim] = (self.output_max + self.output_min) / 2 - input_min[ignore_dim]

        self.scale = scale
        self.offset = offset

    def get_stats(self) -> dict[str, torch.Tensor]:
        return self.stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * self.scale.to(device=x.device, dtype=x.dtype) + self.offset.to(device=x.device, dtype=x.dtype)
        if self.clamp_limit is not None:
            out = torch.clamp(out, -self.clamp_limit, self.clamp_limit)
        return out

    def backward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.offset.to(device=x.device, dtype=x.dtype)) / self.scale.to(device=x.device, dtype=x.dtype)


class LinearNormalizer:
    """Multi-field `action` / `state` normalizer matching serialized bundle metadata."""

    def __init__(
        self,
        shape_meta: Dict[str, Any],
        use_stepwise_action_norm: bool,
        default_mode: NormMode,
        exception_mode: Optional[Dict[str, Dict[str, NormMode]]],
        stats: Dict[str, Dict[str, Dict[str, torch.Tensor]]],
        clamp_limit: Optional[float] = 5.0,
    ):
        self.normalizers: dict[str, dict[str, SingleFieldLinearNormalizer]] = {"action": {}, "state": {}}
        self.stats = stats
        self.clamp_limit = clamp_limit

        for meta in shape_meta["action"]:
            key = meta["key"]
            prefix = "stepwise_" if use_stepwise_action_norm else "global_"
            cur_stats = {
                k.removeprefix(prefix): v
                for k, v in stats["action"][key].items()
                if k.startswith(prefix)
            }
            cur_mode = (
                exception_mode["action"][key]
                if exception_mode and "action" in exception_mode and key in exception_mode["action"]
                else default_mode
            )
            self.normalizers["action"][key] = SingleFieldLinearNormalizer(
                stats=cur_stats, mode=cur_mode, clamp_limit=clamp_limit
            )

        for meta in shape_meta["state"]:
            key = meta["key"]
            cur_stats = {
                k.removeprefix("global_"): v
                for k, v in stats["state"][key].items()
                if k.startswith("global_")
            }
            cur_mode = (
                exception_mode["state"][key]
                if exception_mode and "state" in exception_mode and key in exception_mode["state"]
                else default_mode
            )
            self.normalizers["state"][key] = SingleFieldLinearNormalizer(
                stats=cur_stats, mode=cur_mode, clamp_limit=clamp_limit
            )

    def get_stats(self) -> dict[str, Any]:
        return {
            "action": {k: n.get_stats() for k, n in self.normalizers["action"].items()},
            "state": {k: n.get_stats() for k, n in self.normalizers["state"].items()},
        }

    def forward(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        if "action" in batch:
            for key, norm in self.normalizers["action"].items():
                batch["action"][key] = norm.forward(batch["action"][key])
        for key, norm in self.normalizers["state"].items():
            batch["state"][key] = norm.forward(batch["state"][key])
        return batch

    def backward(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        for key, norm in self.normalizers["action"].items():
            batch["action"][key] = norm.backward(batch["action"][key])
        for key, norm in self.normalizers["state"].items():
            batch["state"][key] = norm.backward(batch["state"][key])
        return batch


class ConcatLeftAlign:
    """Hydra-compatible state/action field concatenator used by `BagelProcessor`."""

    def __init__(self, action_target_dim: int | None = None, state_target_dim: int | None = None):
        self.action_target_dim = action_target_dim
        self.state_target_dim = state_target_dim

    def set_shape_meta(self, shape_meta: Dict[str, Any]) -> None:
        self.action_meta = shape_meta["action"]
        self.state_meta = shape_meta["state"]

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if "action" in batch:
            batch["action"] = self._concat(batch["action"], self.action_meta)
            batch["action"], batch["action_dim_is_pad"] = self._pad(batch["action"], self.action_target_dim)
        batch["state"] = self._concat(batch["state"], self.state_meta)
        batch["state"], batch["state_dim_is_pad"] = self._pad(batch["state"], self.state_target_dim)
        return batch

    @staticmethod
    def _pad(x: torch.Tensor, dim: int | None) -> tuple[torch.Tensor, torch.Tensor]:
        target_dim = x.shape[-1] if dim is None else int(dim)
        assert x.ndim == 2 and x.shape[-1] <= target_dim
        pad_dim = target_dim - x.shape[-1]
        x_padded = pad(x, (0, pad_dim))
        mask = pad(torch.zeros_like(x[0]).bool(), (0, pad_dim), value=True)
        return x_padded, mask

    @staticmethod
    def _concat(x: Dict[str, torch.Tensor], meta: List[Dict[str, Any]]) -> torch.Tensor:
        out = torch.cat([x[m["key"]] for m in meta], dim=-1)
        assert out.ndim == 2
        return out


class ToTensor(nn.Module):
    """Hydra-compatible uint8 -> float32 [0, 1] image transform placeholder."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == torch.uint8
        return x.to(torch.float32) / 255.0


class BagelProcessor:
    """Hydra-compatible EE-16 normalizer & state/action processor loaded from `action.pt`."""

    def __init__(
        self,
        shape_meta: Dict[str, Any],
        action_output_dim: int,
        proprio_output_dim: int,
        action_state_transforms: Optional[List[Any]],
        use_stepwise_action_norm: bool,
        norm_default_mode: NormMode,
        norm_exception_mode: Optional[Dict[str, Dict[str, NormMode]]],
        action_state_merger: ConcatLeftAlign,
        val_transforms: Optional[Any] = None,
        clamp_limit: Optional[float] = 5.0,
        **_ignored: Any,
    ):
        self.shape_meta = shape_meta
        self.action_output_dim = int(action_output_dim)
        self.proprio_output_dim = int(proprio_output_dim)
        self.action_state_transforms = action_state_transforms
        self.action_state_merger = action_state_merger
        self.action_state_merger.set_shape_meta(self.shape_meta)
        self.val_transforms = val_transforms
        self.use_stepwise_action_norm = bool(use_stepwise_action_norm)
        self.norm_default_mode = norm_default_mode
        self.norm_exception_mode = norm_exception_mode
        self.clamp_limit = None if clamp_limit is None else float(clamp_limit)
        self._normalizer: Optional[LinearNormalizer] = None

    @property
    def normalizer(self) -> LinearNormalizer:
        if self._normalizer is None:
            raise ValueError("Call set_normalizer_from_stats() before accessing processor.normalizer.")
        return self._normalizer

    def eval(self) -> "BagelProcessor":
        return self

    def set_normalizer_from_stats(self, dataset_stats: Dict[str, Any]) -> None:
        self._normalizer = LinearNormalizer(
            use_stepwise_action_norm=self.use_stepwise_action_norm,
            shape_meta=self.shape_meta,
            default_mode=self.norm_default_mode,
            exception_mode=self.norm_exception_mode,
            stats=dataset_stats,
            clamp_limit=self.clamp_limit,
        )

    def action_state_transform(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if self.action_state_transforms is not None:
            for trans in self.action_state_transforms:
                batch = trans.forward(batch)
        return batch


def load_dataset_stats_from_json(file_path: str, try_convert_tensor: bool = True) -> Dict[str, Any]:
    def _is_num_list(obj: Any) -> bool:
        if not isinstance(obj, list):
            return False
        if not obj:
            return True
        if isinstance(obj[0], (int, float)):
            return all(isinstance(x, (int, float)) for x in obj)
        if isinstance(obj[0], list):
            return all(_is_num_list(item) for item in obj)
        return False

    def _convert(obj: Any) -> Any:
        if not try_convert_tensor:
            return obj
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if _is_num_list(obj):
            return torch.tensor(obj, dtype=torch.float32)
        if isinstance(obj, list):
            return [_convert(x) for x in obj]
        return obj

    with open(file_path, "r", encoding="utf-8") as f:
        return _convert(json.load(f))
