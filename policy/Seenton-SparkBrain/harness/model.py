"""XPolicyLab adapter with one active episode per server."""
from __future__ import annotations

import os
import threading
from functools import wraps

from XPolicyLab.model_template import ModelTemplate

from . import contracts
from ..client import InfrastructureFailure
from ..settings import ROOT, deployment_config, effective_runtime_summary

_WAITING = object()


def _rpc_boundary(method):
    # PolicyServer catches Exception; the sandbox must not catch infrastructure failures.
    @wraps(method)
    def invoke(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except InfrastructureFailure:
            raise RuntimeError("Model infrastructure failure") from None
    return invoke


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = deployment_config(model_cfg)
        for key, expected in (("bench_name", "RoboDojo"), ("env_cfg_type", "arx_x5"),
                              ("action_type", "joint"), ("policy_name", ROOT.name)):
            if self.model_cfg.get(key) != expected:
                raise ValueError("Unsupported deployment field: " + key)
        if self.model_cfg.get("eval_batch"):
            raise ValueError("Use one model process per environment; eval_batch=false")
        self.dims = contracts.action_dimensions(self.model_cfg["env_cfg_type"])
        self._lock = threading.RLock()
        self._task = self.model_cfg.get("task_name")
        self._backend = None
        self._debug = os.environ.get("EVAL_ENV_TYPE") == "debug"
        self._code_backend = None
        if not self._debug:
            # Load weights and warm up cuRobo before the server accepts reset RPCs.
            from ..runtime import AgentRuntime

            cfg = {k: v for k, v in self.model_cfg.items() if k not in {"task_name", "ckpt_name"}}
            self._code_backend = AgentRuntime(cfg)

        self._pending = None
        self._observation = None
        self._failed = False
        self._ready = False
        self._last_receipt = None

    def prepare_case(self, meta):
        with self._lock:
            task = meta.get("task_name")
            case = meta.get("action_case_id")
            if task is None and isinstance(case, str) and case.endswith("_case"):
                task = case[:-5]
            if task is None:
                task = self._task
            if case is not None and (not isinstance(task, str) or case != task + "_case"):
                raise ValueError("Conflicting task and action-case metadata")
            if self._ready and task != self._task:
                self.close()
            self._task = task
            return {"ok": True}

    def reset(self):
        with self._lock:
            self._ready = False
            self._failed = True
            self._pending = self._observation = None
            if self._backend is not None:
                self._backend.close()
                self._backend = None
            self._last_receipt = None
            backend = self._code_backend
            if backend is not None:
                # The runtime owns startup cleanup and retains a timed-out worker.
                backend.reset()
            self._backend = backend
            self._failed = False
            self._ready = True
            return {"ok": True}

    def _check(self):
        if self._failed or not self._ready:
            raise RuntimeError("Trial is unavailable; a confirmed reset is required")

    def _abort(self):
        self._failed = True
        if self._backend is not None:
            self._backend.cancel()

    @_rpc_boundary
    def update_obs(self, raw):
        with self._lock:
            try:
                self._check()
                if self._observation is not None and (self._pending is None or self._pending is _WAITING):
                    raise RuntimeError("Duplicate observation without an intervening action")
                clean = contracts.observation(raw, self.dims)
                self._backend.update_obs(clean)
                self._pending = None
                self._observation = clean
            except BaseException:
                self._abort()
                raise

    @_rpc_boundary
    def get_action(self):
        with self._lock:
            self._check()
            if self._observation is None or self._pending is not None:
                self._abort()
                raise RuntimeError("A fresh execution observation is required")
            # Reserve this frame while allowing reset/close to interrupt the wait.
            observation = self._observation
            read = self._backend.action_reader()
            self._pending = _WAITING
        try:
            action = read()
        except BaseException:
            with self._lock:
                if self._observation is observation:
                    self._abort()
            raise
        with self._lock:
            self._check()
            if self._observation is not observation:
                raise RuntimeError("The observation changed while waiting for an action")
            try:
                self._pending = contracts.action(action, self.dims)
                return [{key: value.copy() for key, value in self._pending.items()}]
            except BaseException:
                self._abort()
                raise

    def update_obs_batch(self, *args, **kwargs):
        raise NotImplementedError("One independent policy process per environment")

    def get_action_batch(self, *args, **kwargs):
        raise NotImplementedError("One independent policy process per environment")

    def drain_trace(self):
        return self._backend.drain_trace() if self._backend is not None else []

    def release_metadata(self):
        return {"task": self._task, "executor": "inner_agent", "selection_scope": "direct_tools",
                "effective_runtime": effective_runtime_summary(self.model_cfg)}

    def episode_receipt(self):
        with self._lock:
            base = {
                "effective_runtime": effective_runtime_summary(self.model_cfg),
            }
            if self._backend is not None and hasattr(self._backend, "episode_receipt"):
                raw = self._backend.episode_receipt()
                if isinstance(raw, dict):
                    base.update(raw)
                    self._last_receipt = dict(base)
                    return base
            if self._last_receipt is not None:
                return dict(self._last_receipt)
            return base

    def close(self):
        with self._lock:
            if self._backend is not None and hasattr(self._backend, "episode_receipt"):
                try:
                    raw = self._backend.episode_receipt()
                    if isinstance(raw, dict):
                        self._last_receipt = {
                            "effective_runtime": effective_runtime_summary(self.model_cfg),
                            **raw,
                        }
                except Exception:
                    pass
            self._ready = False
            self._pending = self._observation = None
            if self._backend is not None:
                self._backend.close()
                self._backend = None

    def on_trial_end(self, result):
        self.close()
        return {"ok": True, "session_released": True}
