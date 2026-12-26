"""EDM2-style Power-function EMA over FP32 model parameters."""
from __future__ import annotations

import torch
from torch import nn

# Largest real root of gamma^3 + 7*gamma^2 + (16 - sigma_rel^-2)*gamma + 12 - sigma_rel^-2 for sigma_rel = 0.1.
GAMMA = 6.937203937601807
SIGMA_REL = 0.1


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


class PowerEMA:
    def __init__(self, model: nn.Module, *, trainable_only: bool = True) -> None:
        self.model = model
        self.trainable_only = trainable_only
        self.updates = 0
        self.values: dict[str, torch.Tensor] = {}
        self.parameter_names: list[str] = []
        self.buffer_names: list[str] = []

        params = dict(model.named_parameters(remove_duplicate=False))
        for name, raw in model.state_dict(keep_vars=True).items():
            if name in params or isinstance(raw, nn.Parameter):
                if trainable_only and not raw.requires_grad:
                    continue
                self.parameter_names.append(name)
                self.values[name] = raw.detach().float().clone()
            else:
                self.buffer_names.append(name)
                self.values[name] = raw.detach().clone()

    @torch.no_grad()
    def update(self, step: int) -> None:
        state = self.model.state_dict()
        dst = [_local(self.values[name]) for name in self.parameter_names]
        src = [_local(state[name]).to(dtype=self.values[name].dtype) for name in self.parameter_names]
        if step <= 1 or self.updates == 0:
            torch._foreach_copy_(dst, src)
        else:
            beta = (1.0 - 1.0 / float(step)) ** (GAMMA + 1.0)
            torch._foreach_lerp_(dst, src, 1.0 - beta)
        for name in self.buffer_names:
            _local(self.values[name]).copy_(_local(state[name]))
        self.updates = step

    def full_state_dict(self) -> dict[str, torch.Tensor]:
        """Return full model state_dict with EMA-tracked parameters substituted."""
        merged = {}
        for name, tensor in self.model.state_dict().items():
            src = self.values.get(name, tensor)
            if hasattr(src, "full_tensor"):
                src = src.full_tensor()
            merged[name] = src.detach().cpu()
        return merged

    def state_dict(self) -> dict:
        return {"updates": self.updates, "values": {k: v.detach().cpu() for k, v in self.values.items()}}

    def load_state_dict(self, state: dict) -> None:
        self.updates = int(state["updates"])
        for k, v in state["values"].items():
            if k in self.values:
                _local(self.values[k]).copy_(v.to(device=self.values[k].device, dtype=self.values[k].dtype))
