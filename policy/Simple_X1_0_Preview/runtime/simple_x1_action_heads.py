from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch
from torch import nn
from .simple_x1_contract import ActionTrajectoryContract, validate_action_trajectory_contract


@dataclass(frozen=True)
class ActionHeadOutput:
    """Continuous targets and their decoding contract."""

    normalized_actions: torch.Tensor | None = None
    action_contract: ActionTrajectoryContract | None = None

    def require_normalized_actions(
        self, *, expected_contract: ActionTrajectoryContract
    ) -> torch.Tensor:
        """Return decoded actions only when shape and semantic seal agree."""
        if self.normalized_actions is None:
            raise RuntimeError("action-head output does not contain decoded normalized_actions")
        if self.action_contract is None:
            raise RuntimeError("action-head output does not contain a decoded action contract")
        validate_action_trajectory_contract(
            self.action_contract.sealed_payload(),
            expected=expected_contract,
            label="decoded action contract",
        )
        expected_shape = (expected_contract.horizon, expected_contract.action_dim)
        if (
            self.normalized_actions.ndim != 3
            or tuple(self.normalized_actions.shape[1:]) != expected_shape
        ):
            raise ValueError(
                f"decoded normalized_actions must have shape (B, {expected_shape[0]}, {expected_shape[1]}), got {tuple(self.normalized_actions.shape)}"
            )
        return self.normalized_actions


class FlowMatchingActionHeadAdapter:
    """Validate the output of the continuous action head."""

    kind = "continuous_flow"

    def __init__(
        self,
        head: nn.Module,
        *,
        action_contract: ActionTrajectoryContract,
    ) -> None:
        required = ("num_layers", "action_horizon", "action_dim", "predict_action")
        missing = [name for name in required if not hasattr(head, name)]
        if missing:
            raise TypeError(f"flow action head is missing required attributes: {missing}")
        if int(head.action_horizon) != action_contract.horizon:
            raise ValueError(
                f"flow head/action contract horizon mismatch: head={int(head.action_horizon)}, contract={action_contract.horizon}"
            )
        if int(head.action_dim) != action_contract.action_dim:
            raise ValueError(
                f"flow head/action contract layout width mismatch: head={int(head.action_dim)}, contract={action_contract.action_dim}"
            )
        self._head = head
        self._action_contract = action_contract

    @property
    def num_context_layers(self) -> int:
        return int(self._head.num_layers)

    @property
    def continuation_token_count(self) -> int:
        return int(self._head.action_horizon)

    @property
    def action_contract(self) -> ActionTrajectoryContract:
        return self._action_contract

    def prediction_output(
        self,
        context: Any,
        *,
        initial_noise: torch.Tensor | None = None,
        num_inference_timesteps: int | None = None,
        action_adapter_context: Any = None,
    ) -> ActionHeadOutput:
        if action_adapter_context is not None:
            raise ValueError("continuous flow head must not consume action-adapter context")
        actions = self._head.predict_action(
            context, initial_noise=initial_noise, num_inference_timesteps=num_inference_timesteps
        )
        if not isinstance(actions, torch.Tensor):
            raise TypeError(
                f"flow action head predict_action must return a tensor, got {type(actions).__name__}"
            )
        output = ActionHeadOutput(normalized_actions=actions, action_contract=self.action_contract)
        output.require_normalized_actions(expected_contract=self.action_contract)
        return output
