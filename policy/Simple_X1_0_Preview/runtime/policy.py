from __future__ import annotations

import numpy as np
from XPolicyLab.model_template import ModelTemplate

from .eef import InvalidMotion


def _env_index(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("env_idx must be an integer")
    if value < 0:
        raise ValueError("env_idx must be nonnegative")
    return int(value)


class Model(ModelTemplate):
    """Return an action chunk per requested environment, in request order.

    ``reset()`` and ``on_trial_end()`` clear all environments in the current
    evaluation. Direct callers may reset one environment explicitly. A changed
    trial identifier requires reset before observations or predictions.
    """

    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = dict(model_cfg)
        from .modeling_robodojo import RoboDojoPolicy
        from .adapters import RoboDojoIO

        model = RoboDojoPolicy.from_checkpoint(
            self.model_cfg["checkpoint_path"],
            device=self.model_cfg.get("device", "cuda"),
            flow_steps=self.model_cfg["flow_steps"],
        )
        self.model = model
        self.io = RoboDojoIO(
            model.normalizer, model.absolute_eef_fk, self.model_cfg["env_cfg_type"], model.run_config.data
        )
        self.execute_horizon = self.model_cfg["execute_horizon"]
        self.num_inference_timesteps = self.model_cfg["flow_steps"]
        self._steps = {}
        self._active = {}
        self._trials = {}
        self._poisoned = set()
        self.model.eval()

    @property
    def _faulted_envs(self):
        return self.io.faulted_envs

    def _scope(self, *, resetting=False):
        scope = (self.model_cfg["evaluation_id"], None)
        evaluation_id, trial_id = scope
        if not isinstance(evaluation_id, str) or not evaluation_id.strip():
            raise ValueError(
                "use the context-aware server or configure evaluation_id for direct calls"
            )
        if not resetting and evaluation_id in self._poisoned:
            raise RuntimeError("observation update failed; reset this evaluation before continuing")
        if (
            not resetting
            and evaluation_id in self._trials
            and (self._trials[evaluation_id] != trial_id)
        ):
            raise RuntimeError("trial changed; reset this evaluation before continuing")
        return (evaluation_id, trial_id)

    def reset(self, *, evaluation_id=None, env_idx=None):
        current_eval, trial_id = self._scope(resetting=True)
        if evaluation_id is not None and evaluation_id != current_eval:
            raise ValueError("explicit reset scope differs from request evaluation")
        if env_idx is not None:
            env_idx = _env_index(env_idx)
            if current_eval in self._poisoned:
                raise RuntimeError("failed batch update requires a whole-evaluation reset")
            if current_eval in self._trials and self._trials[current_eval] != trial_id:
                raise RuntimeError("new trial requires a whole-evaluation reset")
        keys = {
            key
            for key in (*self._steps, *self.io.histories, *self.io.latest, *self._faulted_envs)
            if key[0] == current_eval and (env_idx is None or key[1] == env_idx)
        }
        for key in keys:
            self.io.reset(evaluation_id=key[0], env_idx=key[1])
            self._steps.pop(key, None)
        if env_idx is None:
            self._active.pop(current_eval, None)
            self._poisoned.discard(current_eval)
        else:
            self._active[current_eval] = [
                i for i in self._active.get(current_eval, []) if i != env_idx
            ]
        self._trials[current_eval] = trial_id

    def on_trial_end(self, result=None):
        self.reset()

    def update_obs(self, obs):
        if not isinstance(obs, dict):
            raise TypeError("update_obs expects one observation dict")
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        evaluation_id, trial_id = self._scope()
        if not isinstance(obs_list, (list, tuple)):
            raise TypeError("update_obs_batch expects a list of observations")
        indices = []
        for obs in obs_list:
            if not isinstance(obs, dict):
                raise TypeError("every observation must be a dict")
            if "env_idx" not in obs and len(obs_list) != 1:
                raise ValueError("batched observations require env_idx")
            index = _env_index(obs.get("env_idx", 0))
            if index in indices:
                raise ValueError("duplicate env_idx in observation batch")
            if obs.get("evaluation_id", evaluation_id) != evaluation_id:
                raise ValueError("observation evaluation_id differs from request envelope")
            expected_step = self._steps.get((evaluation_id, index), -1) + 1
            if "control_step" in obs and (
                type(obs["control_step"]) is not int or obs["control_step"] != expected_step
            ):
                raise ValueError(
                    "control_step must advance once per observation; reset for a new episode"
                )
            indices.append(index)
        try:
            for index, obs in zip(indices, obs_list, strict=True):
                step = self._steps.get((evaluation_id, index), -1) + 1
                self.io.observe(obs, evaluation_id=evaluation_id, env_idx=index, step=step)
                self._steps[evaluation_id, index] = step
        except Exception:
            self._poisoned.add(evaluation_id)
            raise
        self._trials[evaluation_id] = trial_id
        self._active[evaluation_id] = indices

    def get_action(self):
        evaluation_id, _ = self._scope()
        indices = self._active.get(evaluation_id, [])
        if len(indices) != 1:
            raise ValueError("get_action requires exactly one active environment")
        return self.get_action_batch(indices)[0]

    def get_action_batch(self, env_idx_list=None):
        evaluation_id, _ = self._scope()
        active = self._active.get(evaluation_id, [])
        if env_idx_list is None:
            indices = list(active)
        elif isinstance(env_idx_list, (int, np.integer)):
            indices = [_env_index(env_idx_list)]
        else:
            indices = [_env_index(i) for i in env_idx_list]
        if len(indices) != len(set(indices)):
            raise ValueError("duplicate env_idx in requested action batch")
        if any((index not in active for index in indices)):
            raise ValueError(
                "requested environment is absent from the latest active observation batch"
            )
        if not indices:
            return []
        inputs = self.io.inputs(evaluation_id=evaluation_id, env_indices=indices)
        prediction = self.model.predict_action(
            examples=[{"inputs": item} for item in inputs],
            num_inference_timesteps=self.num_inference_timesteps,
        )
        actions = np.asarray(prediction["normalized_actions"], dtype=np.float32)
        expected = (len(indices), self.model.contract.horizon, self.model.contract.action_dim)
        if actions.shape != expected:
            raise ValueError(f"model actions must have shape {expected}")
        if (prediction["contract_sha256"], prediction["stats_sha256"]) != (
            self.io.contract.sha256, self.io.normalizer.sha256
        ):
            raise ValueError("absolute EEF prediction/checkpoint contract mismatch")
        failed = {_env_index(slot) for slot in prediction.get("failed_slots", ())}
        if any(slot >= len(indices) for slot in failed):
            raise ValueError("invalid failure slot in action batch")
        result = []
        for slot, (index, chunk) in enumerate(zip(indices, actions, strict=True)):
            key = (evaluation_id, index)
            if slot in failed or not np.isfinite(chunk).all():
                self.io.isolate(key, "no finite action prediction")
            if key not in self._faulted_envs:
                try:
                    result.append(self.io.decode_actions(
                        chunk, contract_sha256=prediction["contract_sha256"],
                        stats_sha256=prediction["stats_sha256"], execute_horizon=self.execute_horizon,
                        evaluation_id=evaluation_id, env_idx=index,
                    ))
                    continue
                except InvalidMotion as exc:
                    self.io.isolate(key, str(exc))
            result.append(self.io.safe_hold_actions(evaluation_id, index, self.execute_horizon))
        return result
