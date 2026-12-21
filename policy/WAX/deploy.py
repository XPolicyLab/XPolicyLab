"""Run the upstream rollout with calibrated observations and the episode clock."""
from contextlib import contextmanager

import numpy as np

from XPolicyLab.policy.demo_policy import deploy as upstream


class _PolicyObservations:
    def __init__(self, env):
        self.env = env
        self.is_sim = hasattr(env, "obs_manager")
        self.is_debug = not self.is_sim and hasattr(env, "episode_step_limit")
        if not self.is_sim and not self.is_debug:
            raise TypeError("WAX requires the RoboDojo simulator or XPolicyLab debug client")

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _attach(self, observation):
        index = int(observation["env_idx"])
        if self.is_sim:
            origin = np.asarray(self.env.env_origins[index].detach().cpu(), dtype=np.float32)
            step = int(self.env.take_action_cnt[index])
            vision = observation["vision"]
        else:
            origin = np.zeros(3, dtype=np.float32)
            step = self.env.episode_step
            # The built-in debug client fills depth with dummy RGB arrays.
            vision = {key: {k: v for k, v in camera.items() if k != "depth"}
                      for key, camera in observation["vision"].items()}
        return {**observation, "vision": vision, "env_origin": origin, "memory_control_step": step}

    def get_obs(self):
        return self._attach(self.env.get_obs())

    def get_obs_batch(self, env_idx_list):
        return [self._attach(obs) for obs in self.env.get_obs_batch(env_idx_list)]


@contextmanager
def _calibration(env):
    manager = getattr(env, "obs_manager", None)
    if manager is None:
        yield
        return
    previous = (manager.collect_intrinsic_matrix, manager.collect_extrinsic_matrix)
    manager.collect_intrinsic_matrix = True
    manager.collect_extrinsic_matrix = True
    try:
        yield
    finally:
        manager.collect_intrinsic_matrix, manager.collect_extrinsic_matrix = previous


def eval_one_episode(TASK_ENV, model_client):
    with _calibration(TASK_ENV):
        upstream.eval_one_episode(_PolicyObservations(TASK_ENV), model_client)


def eval_one_episode_batch(TASK_ENV, model_client):
    with _calibration(TASK_ENV):
        upstream.eval_one_episode_batch(_PolicyObservations(TASK_ENV), model_client)
