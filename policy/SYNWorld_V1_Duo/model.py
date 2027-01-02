"""SYNWorld-V1-Duo adapter for RoboDojo joint control."""

from pathlib import Path

import numpy as np
import torch
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info, unpack_robot_state

from .synworld import PREDICTION_HORIZON, REPLAN_STRIDE
from .synworld.checkpoint import Checkpoint, resolve_checkpoint
from .synworld.policy import SYNWorldPolicy
from .synworld.processing.history import History
from .synworld.vlm import VLMClient


def _environment_id(value: int) -> int:
    """Reject ambiguous identifiers before looking up an episode history."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"Expected a nonnegative integer environment ID, got {value!r}")
    return int(value)


class Model(ModelTemplate):
    """Run one SYNWorld-V1-Duo policy with a separate observation history per environment."""

    def __init__(self, model_cfg: dict) -> None:
        """Check the X5 control layout and load one local or Hugging Face snapshot."""
        super().__init__()
        if model_cfg["env_cfg_type"] != "arx_x5" or model_cfg["action_type"] != "joint":
            raise ValueError("SYNWorld-V1-Duo requires arx_x5 joint control")
        self.dims = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        if tuple(self.dims["arm_dim"]) != (6, 6) or tuple(self.dims["ee_dim"]) != (1, 1):
            raise ValueError("Expected two six-joint X5 arms with one gripper each")
        self.action_dim = sum(self.dims["arm_dim"]) + sum(self.dims["ee_dim"])
        root = resolve_checkpoint(model_cfg, Path(__file__).resolve().parent)
        checkpoint = Checkpoint.load(root)
        self.processor = checkpoint.processor
        self.vlm = VLMClient(model_cfg)
        # The server launcher maps the selected GPU to cuda:0.
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = SYNWorldPolicy(checkpoint, device)
        self.reset()

    def reset(self) -> None:
        """Discard all episode histories while keeping the policy loaded."""
        self.histories: dict[int, History] = {}
        self.active: list[int] = []

    def update_obs(self, obs: dict) -> None:
        """Record one control tick with the RGB images decoded by XPolicyLab."""
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list: list[dict]) -> None:
        """Append one measurement per environment and remember the active order."""
        indices = [_environment_id(obs["env_idx"]) for obs in obs_list]
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate environment ID in observation batch")
        for index, obs in zip(indices, obs_list, strict=True):
            if index not in self.histories:
                self.histories[index] = History(obs["synworld_episode"], self.dims, self.processor)
            self.histories[index].append(obs)
        self.active = indices

    def _plan(self, index: int) -> list[dict]:
        """Validate the full prediction and return the prefix to execute before replanning."""
        history = self.histories[index]
        if history.tick % REPLAN_STRIDE:
            raise ValueError(f"Expected a measurement at a multiple of {REPLAN_STRIDE} ticks")
        instruction, remember = self.vlm.plan(history.planner.messages())
        targets = self.model.predict(history.observation(instruction))
        expected = (PREDICTION_HORIZON, self.action_dim)
        if targets.shape != expected or targets.dtype != np.float32 or not np.isfinite(targets).all():
            raise ValueError(f"Expected finite float32 targets of shape {expected}")
        if remember:
            history.planner.remember()
        return unpack_robot_state(targets[:REPLAN_STRIDE], "joint", self.dims)

    def get_action(self) -> list[dict]:
        """Return a joint action chunk for the single active environment."""
        if len(self.active) != 1:
            raise ValueError("Expected one active environment for get_action")
        return self._plan(self.active[0])

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict]]:
        """Predict serially in the requested order, defaulting to the latest observation batch."""
        if env_idx_list is None:
            env_idx_list = self.active
        else:
            requested = {_environment_id(index) for index in env_idx_list}
            if len(requested) != len(env_idx_list) or not requested.issubset(self.active):
                raise ValueError("Expected unique, active environment IDs")
        return [self._plan(index) for index in env_idx_list]
