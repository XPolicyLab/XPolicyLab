"""Measured X5 joint and RGB histories, maintained separately for each environment."""

import json
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from XPolicyLab.utils.process_data import get_robot_state_schema

from .. import EXECUTION_HORIZON
from .image import compose_observation_rgb
from .kinematics import FloatArray


@dataclass(frozen=True)
class Observation:
    """One replan with 19 RGB frames, seven latent timestamps and 251 measured states."""

    request_id: str
    instruction: str
    pixels: NDArray[np.uint8]
    latent_ticks: NDArray[np.int64]
    joints: FloatArray
    grippers: FloatArray


class History:
    """Maintain the rolling 25 Hz history and a separate episode anchor for one environment."""

    def __init__(self, identity: dict, dims: dict, processor: dict) -> None:
        self.identity = identity.copy()
        self.schema = get_robot_state_schema("joint", dims)
        self.window = processor["action"]["observation_ticks"]
        self.video = processor["video"]
        self.frames = deque(maxlen=self.window)
        self.states = deque(maxlen=self.window)
        self.tick = -1

    def append(self, obs: dict) -> None:
        """Validate and store one consecutive RGB and proprioception measurement."""
        if obs["synworld_episode"] != self.identity:
            raise ValueError("Episode identity changed without a reset")
        tick = obs["synworld_tick"]
        if type(tick) is not int or tick != self.tick + 1:
            raise ValueError(f"Expected contiguous control tick {self.tick + 1}, got {tick}")
        instruction = obs.get("instruction", obs.get("instructions"))
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Expected a nonempty RoboDojo instruction")
        state = []
        for key, width in self.schema.items():
            value = np.asarray(obs["state"][key], dtype=np.float32).reshape(-1)
            if value.size != width or not np.isfinite(value).all():
                raise ValueError(f"Expected {width} finite measurements in {key}")
            state.append(value)
        image = compose_observation_rgb(obs)
        if tick == 0:
            self.anchor = image
        self.frames.append(image)
        self.states.append(np.concatenate(state))
        self.instruction = instruction
        self.tick = tick

    def observation(self) -> Observation:
        """Repeat the reset measurement for timestamps before the start of the episode."""
        if self.tick < 0 or self.tick % EXECUTION_HORIZON:
            raise ValueError(f"Expected a measurement at a multiple of {EXECUTION_HORIZON} ticks")
        replan = dict(self.identity, replan_index=self.tick // EXECUTION_HORIZON)
        video = self.video
        # Two nine-frame windows cover the distant past and recent motion. The anchor
        # stays fixed even after the rolling buffer discards the reset observation.
        offsets = video["sparse_tick_offsets"] + video["recent_tick_offsets"]
        first = self.tick - len(self.frames) + 1
        frames = [self.frames[max(0, self.tick + dt) - first] for dt in offsets]
        ticks = np.maximum(0, self.tick + np.asarray(video["history_latent_tick_offsets"]))
        states = np.stack([self.states[0]] * (self.window - len(self.states)) + list(self.states))
        arms = states.reshape(self.window, 2, -1)
        # The compact, sorted ID is part of the per-request noise seed.
        return Observation(
            request_id=json.dumps(replan, sort_keys=True, separators=(",", ":")),
            instruction=self.instruction,
            pixels=np.stack([self.anchor, *frames]),
            latent_ticks=np.r_[0, ticks],
            joints=arms[:, :, :-1].reshape(self.window, -1),
            grippers=arms[:, :, -1],
        )
