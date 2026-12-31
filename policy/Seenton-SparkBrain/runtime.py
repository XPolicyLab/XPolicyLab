"""The XPolicyLab adapter: one agent per episode behind the evaluator's update_obs / get_action protocol."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from . import cameras, kinematics, monitor, planning, robot
from .agent import Agent
from .bridge import Bridge
from .client import ModelClient
from .control import Controller
from .segmenter import Segmenter
from .settings import effective_runtime_summary
from .tools import Tools

EPISODE_JOIN_TIMEOUT_S = 15.0


class AgentRuntime(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        if model_cfg.get("eval_batch"):
            raise ValueError("Use one environment per policy process; set eval_batch: false")
        self.cfg = {key: model_cfg[key] for key in (
            "bench_name", "env_cfg_type", "action_type", "model", "effort",
            "request_timeout_s", "keepalive_s", "segmenter_checkpoint",
        )}
        for key, expected in (("bench_name", "RoboDojo"), ("env_cfg_type", "arx_x5"), ("action_type", "joint")):
            if self.cfg.get(key) != expected:
                raise ValueError("unsupported deployment field: " + key)
        dimensions = get_robot_action_dim_info(self.cfg["env_cfg_type"])
        if list(dimensions["arm_dim"]) != [6, 6] or list(dimensions["ee_dim"]) != [1, 1]:
            raise ValueError("Expected the arx_x5 two-arm, one-gripper-channel configuration")
        checkpoint = Path(os.environ.get("SPARKBRAIN_SEGMENTER_CHECKPOINT") or self.cfg["segmenter_checkpoint"]).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = robot.WORKSPACE / checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError("Set SPARKBRAIN_SEGMENTER_CHECKPOINT to the downloaded sam3.pt file: " + str(checkpoint))
        self.cfg["segmenter_checkpoint"] = str(checkpoint)
        self.spec = robot.load_spec()
        self.arm_model = kinematics.ArmModel()
        self.shape = kinematics.RobotShape(self.arm_model)
        self.rig = cameras.Rig()
        self.planner = planning.Curobo()
        self.segmenter = Segmenter(self.cfg["segmenter_checkpoint"])
        self.trace_dir = os.environ.get("SPARKBRAIN_TRACE_DIR") or None
        self._lock = threading.RLock()
        self._episode = None
        self._last_receipt = None

    # -- episode life cycle --------------------------------------------------------------------------
    def reset(self):
        with self._lock:
            self._end()
            self.segmenter.forget()
            bridge = Bridge(monitor.Monitor(self.spec), float(self.cfg["keepalive_s"]))
            controller = Controller(self.spec, self.arm_model, self.planner, bridge, self.rig.head_stand())
            tools = Tools(controller, self.rig, self.shape, self.segmenter)
            client = ModelClient(model=self.cfg["model"], effort=self.cfg["effort"], timeout_s=float(self.cfg["request_timeout_s"]), trace_dir=self.trace_dir)
            agent = Agent(client, tools, bridge)
            thread = threading.Thread(target=agent.run, name="agent", daemon=True)
            self._episode = {"bridge": bridge, "controller": controller, "tools": tools, "client": client, "agent": agent, "thread": thread}
            try:
                thread.start()
            except BaseException:
                self._episode = None
                client.close()
                raise
            return {"ok": True}

    def update_obs(self, obs):
        self._episode["bridge"].update_obs(obs)
        self._write_metrics()

    def action_reader(self):
        """Bind the wait to this episode, even if reset runs before the wait starts."""
        return self._episode["bridge"].get_action

    def get_action(self):
        action = self._episode["bridge"].get_action()
        return [{key: value.copy() for key, value in action.items()}]

    def cancel(self):
        with self._lock:
            if self._episode is not None:
                self._episode["bridge"].close()
                self._episode["client"].ended.set()

    def update_obs_batch(self, *args, **kwargs):
        raise NotImplementedError("one policy process per environment")

    def get_action_batch(self, *args, **kwargs):
        raise NotImplementedError("one policy process per environment")

    def on_trial_end(self, result):
        self.close()
        return {"ok": True}

    def drain_trace(self):
        episode = self._episode
        return episode['agent'].drain_trace() if episode is not None else []

    def close(self):
        with self._lock:
            self._end()

    def _build_receipt(self, episode):
        agent, bridge, tools = episode["agent"], episode["bridge"], episode["tools"]
        observation = bridge.observation
        return {
            "steps": int(observation.step) if observation is not None else 0,
            "decisions": int(agent.decisions),
            "cells": int(agent.cells),
            "locate_calls": int(tools.counters.get("locate_calls", 0)),
            "goal_failures": int(tools.counters.get("goal_failures", 0)),
            "picks": int(tools.counters.get("picks", 0)),
            "picks_held": int(tools.counters.get("picks_held", 0)),
            "places": int(tools.counters.get("places", 0)),
            "places_ok": int(tools.counters.get("places_ok", 0)),
            "contact_stops": int(bridge.contact_stops),
            "interruptions": int(bridge.interruptions),
            "keepalive_holds": int(bridge.keepalive_holds),
            "refusals": int(episode["controller"].counters.get("refusals", 0)),
            "max_consecutive_failures": int(getattr(tools, "max_consecutive_failures", 0)),
            "failure_events": list(getattr(tools, "episode_failures", ())),
            "diagnostic_events": list(getattr(tools, "diagnostic_events", ())),
            "idle_cost_warnings": getattr(agent, "idle_cost_warnings", 0),
            "effective_runtime": effective_runtime_summary(self.cfg),
        }

    def episode_receipt(self):
        with self._lock:
            if self._episode is not None:
                return self._build_receipt(self._episode)
            if self._last_receipt is not None:
                return dict(self._last_receipt)
            return {
                "effective_runtime": effective_runtime_summary(self.cfg),
            }

    def _end(self):
        episode = self._episode
        if episode is None:
            return
        self.cancel()
        episode["thread"].join(timeout=EPISODE_JOIN_TIMEOUT_S)
        if episode["thread"].is_alive():
            # Keep the reference so a later reset must wait for the same owner.
            raise RuntimeError("Previous agent thread is still active; cannot reuse planner or segmenter")
        self._episode = None
        try:
            self._last_receipt = self._build_receipt(episode)
            self._write_metrics(episode)
        finally:
            episode["client"].close()

    # -- diagnostics ---------------------------------------------------------------------------------
    def _write_metrics(self, episode=None):
        episode = episode or self._episode
        if episode is None or self.trace_dir is None:
            return
        agent, bridge = episode["agent"], episode["bridge"]
        observation = bridge.observation
        if observation is None or (episode is self._episode and observation.step % 25):
            return
        tools = episode["tools"]
        row = {
            "steps": observation.step, "decisions": agent.decisions, "cells": agent.cells,
            "keepalive_holds": bridge.keepalive_holds,
            "interruptions": bridge.interruptions, "contact_stops": bridge.contact_stops,
            **episode["controller"].counters, **tools.counters,
            "effective_runtime": effective_runtime_summary(self.cfg),
        }
        path = Path(self.trace_dir) / ("metrics-" + episode["client"].session_id + ".json")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(row), encoding="utf8")
        temporary.replace(path)
