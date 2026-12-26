"""Tick-by-tick backend execution driver with neutral episode-termination signaling."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import numpy as np

from knowin_agent.backends.base import ArmCommand, Observation, RobotBackend


class EpisodeEnded(RuntimeError):
    """Raised when the underlying environment ends the episode (always neutral message)."""

    def __init__(self, reason: str = "episode_ended") -> None:
        super().__init__(f"episode is over ({reason})")
        self.reason = reason


class Executor:
    """Executes single-tick commands on a ``RobotBackend`` and tracks execution telemetry."""

    def __init__(self, backend: RobotBackend) -> None:
        self.backend = backend
        self.episode_over: bool = False
        self.end_reason: Optional[str] = None
        self.tracks: list[dict[str, Any]] = []
        self._track_seq: int = 0
        self.on_step: Optional[Callable[[Observation], None]] = None
        self._held_joints: dict[str, np.ndarray] = {
            arm: np.asarray(st.joints, dtype=np.float64).copy()
            for arm, st in backend.observe().arms.items()
        }

    @property
    def obs(self) -> Observation:
        return self.backend.observe()

    def hold_joints(self, arm: str) -> np.ndarray:
        """Return the locked PD joint setpoint for ``arm`` (prevents gravity-sag ratcheting)."""
        q = self._held_joints.get(arm)
        if q is None:
            q = np.asarray(self.obs.arms[arm].joints, dtype=np.float64).copy()
            self._held_joints[arm] = q
        return q.copy()

    def sync_hold_joints(self, arm: str, joints: Optional[np.ndarray] = None) -> None:
        """Explicitly synchronize ``arm``'s locked hold setpoint (e.g. after unexpected collision)."""
        src = self.obs.arms[arm].joints if joints is None else joints
        self._held_joints[arm] = np.asarray(src, dtype=np.float64).copy()

    def next_track_id(self) -> str:
        self._track_seq += 1
        return f"t{self._track_seq}"

    def step(self, commands: Mapping[str, ArmCommand]) -> Observation:
        if self.episode_over:
            raise EpisodeEnded("episode_ended")
        for arm, cmd in commands.items():
            if cmd.joints is not None:
                self._held_joints[arm] = np.asarray(cmd.joints, dtype=np.float64).copy()
        outcome = self.backend.step(commands)
        if self.on_step is not None and outcome.observation is not None:
            try:
                self.on_step(outcome.observation)
            except Exception:
                pass
        if outcome.episode_over:
            self.episode_over = True
            self.end_reason = "episode_ended"
            raise EpisodeEnded("episode_ended")
        return outcome.observation

    def hold_step(self, *, ticks: int = 1, gripper_override: Optional[Mapping[str, float]] = None) -> Observation:
        """Hold locked PD joint setpoints for ``ticks`` control steps (zero gravity-sag drift)."""
        n = max(0, int(ticks))
        obs = self.obs
        locked = {arm: self.hold_joints(arm) for arm in obs.arms}
        for _ in range(n):
            cmds: dict[str, ArmCommand] = {}
            for arm, st in obs.arms.items():
                g = st.gripper_command if gripper_override is None else gripper_override.get(arm, st.gripper_command)
                cmds[arm] = ArmCommand(ee_pose=None, gripper=float(g), joints=locked[arm])
            obs = self.step(cmds)
        return obs

    def record_track(self, entry: dict[str, Any]) -> None:
        self.tracks.append(entry)
