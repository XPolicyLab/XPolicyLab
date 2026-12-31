"""XPolicyLab model. A new private worker begins with the first observation after reset."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import threading
import time

from XPolicyLab.model_template import ModelTemplate
from .episode_runtime import OfficialAdapter, public_folder, validate_service
from betaharness.hosts.xpolicylab_bridge import WAIT, STATUS_KEY
from betaharness.v2.flags import MODEL, EFFORT, canonical
from .deploy import public_frame, checked, _build_hold_action
from .release_check import check_policy, register_robot, policy_cli


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        cfg = dict(model_cfg or {})
        from XPolicyLab.utils.process_data import get_robot_action_dim_info
        robot = cfg.get("env_cfg_type") or "arx_x5"
        register_robot(cfg.get("bench_name") or "RoboDojo", robot, cfg.get("action_type") or "joint")
        dimensions = get_robot_action_dim_info(robot)
        if list(dimensions["arm_dim"]) != [6, 6] or list(dimensions["ee_dim"]) != [1, 1]:
            raise ValueError("unsupported action space")
        if cfg.get("model", MODEL) != MODEL or cfg.get("reasoning_effort", EFFORT) != EFFORT:
            raise ValueError("unsupported inference profile")
        if cfg.get("eval_batch") or cfg.get("runtime", "codex") != "codex":
            raise ValueError("requires the fixed single-environment profile")
        if cfg.get("protocol", "ws") != "ws" or cfg.get("budget_s", 3000) != 3000:
            raise ValueError("requires the standard WebSocket profile and 3000 s budget")
        self._demo = public_folder(cfg.get("task_name"))
        cli = policy_cli()
        print("[BetaHarness] policy sha256", check_policy("codex"), flush=True)
        # Preview v2 is included in the frozen build.
        flags = canonical(cfg.get("v2_flags") or "compliant_base")
        self._lag = int(cfg.get("capture_lag", 0))
        if self._lag != 0:
            raise ValueError("invalid public capture contract")
        self._settings = dict(runtime="codex", model=MODEL, reasoning_effort=EFFORT,
                              budget_s=3000., v2_flags=flags,
                              base_url=os.getenv("BETAHARNESS_BASE_URL"),
                              api_key_env=os.getenv("BETAHARNESS_API_KEY_ENV") or "OPENAI_API_KEY",
                              codex_bin=cli)
        validate_service(self._settings["base_url"], self._settings["api_key_env"])
        self._root = Path(os.getenv("BETAHARNESS_RESULT_DIR") or "results").resolve()
        self._guard = threading.RLock()
        self._session = None
        self._failed = False
        self.reset()

    def _open(self):
        channel = OfficialAdapter(self._settings, self._root, secrets.token_hex(32), self._demo)
        self._session = channel
        self._deadline = time.monotonic() + self._settings["budget_s"]
        channel.begin({"binding": channel.binding, "step": 0})

    def _close(self):
        if self._session is None:
            return
        worker = self._session.worker
        # A last proposal may have been executed without an observation. A reset
        # or the next episode cannot confirm it. The client logs actual returns.
        if not worker.closed:
            # reset() may also follow a failed request or cancellation. Only
            # an explicit host terminal signal can establish native termination.
            reason = "adapter_failed" if self._failed else "reset"
            if self._outstanding:
                reason = "execution_unknown"
            worker.close(None if self._outstanding else self._seen, graceful=True, reason=reason)
        retirement = worker.retirement()
        if not retirement["closed"]:
            raise RuntimeError("episode worker not retired")
        record = {"proposed": self._sent, "followed_by_observation": self._seen,
                  "holds_proposed": self._holds, "last_unobserved": self._outstanding,
                  "adapter_failed": self._failed, "retirement_reason": retirement["reason"]}
        (Path(worker.directory) / "standard.json").write_text(json.dumps(record), encoding="utf8")
        self._session = None

    def reset(self):
        with self._guard:
            self._close()
            self._seen = self._sent = self._holds = 0
            self._ready = self._outstanding = self._holding = self._failed = False
            self._frame = self._description = self._last = self._hold = None

    def update_obs_batch(self, obs_list):
        raise NotImplementedError("single environment only")

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError("single environment only")

    def on_trial_end(self, result=None):
        # Optional notification. Never access its contents.
        self.reset()

    def update_obs(self, obs):
        with self._guard:
            if self._ready or self._failed:
                self._failed = True
                raise RuntimeError("observation out of sequence")
            try:
                frame = public_frame(obs)
                desc = frame["extra_info"]["detailed_instruction"]
                if self._session is None:
                    self._description = desc
                    self._open()
                elif desc != self._description:
                    raise ValueError("description changed without reset")
                if self._outstanding:
                    self._seen += 1
                    self._outstanding = False
                self._frame = frame
                if not self._holding:
                    frame["additional_info"] = {STATUS_KEY: {"step": self._seen, "pictures_behind": self._lag}}
                    self._session.observe(dict(frame, binding=self._session.binding))
                self._ready = True
            except BaseException:
                self._failed = True
                raise

    def _next(self):
        # Service polling stays inside the one current observation. A pending
        # response never consumes an action, an observation or a joint command.
        until = time.monotonic() + 55.0 if os.getenv("BETAHARNESS_PUBLIC_POLL") == "1" else None
        if not self._holding:
            worker = self._session.worker
            while True:
                if time.monotonic() >= self._deadline:
                    raise TimeoutError("episode inference deadline reached")
                actions = self._session.poll({"binding": self._session.binding})
                if actions == WAIT:
                    if until is not None and time.monotonic() >= until:
                        return None
                    continue
                if actions:
                    if len(actions) != 1:
                        raise RuntimeError("non-atomic proposal")
                    return checked(actions[0])
                if not worker.completed or not worker.explicit_finish:
                    raise RuntimeError("no confirmed policy finish")
                worker.close(self._seen, graceful=True, reason="policy_finished")
                if worker.retirement() != {"closed": True, "reason": "policy_finished"}:
                    raise RuntimeError("unconfirmed worker retirement")
                self._holding = True
                self._hold = _build_hold_action(self._frame, self._last)
                break
        self._holds += 1
        return checked(self._hold)

    def get_action(self):
        with self._guard:
            if self._failed or not self._ready:
                self._failed = True
                raise RuntimeError("one new observation per action required")
            self._ready = False
            try:
                action = self._next()
            except BaseException:
                self._failed = True
                raise
            if action is None:
                self._ready = True
                return []
            self._last = action
            self._outstanding = True
            self._sent += 1
            return [checked(action)]
