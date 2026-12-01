# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/model.py.
# Changes: the planner process is started by the policy itself (innerloop.planner.agent, codex over MCP) instead
# of a separate supervisor; get_action answers "wait" while no action is ready so that the official client's
# 120 s request timeout holds; the control-step limit comes from the evaluator (deploy.py); camera matrices
# missing from the observation are computed on the policy side; episodes are recorded in the InnerLoop format.
"""Standard remote joint policy (arx_x5 / joint / 25 Hz); no simulator imports or environment handles."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import numpy as np
import yaml

POLICY_DIR = Path(__file__).resolve().parent
#: Where the package ``innerloop`` is: beside this file in the XPolicyLab layout (policy/InnerLoop/innerloop), two
#: levels up in the InnerLoop repository (robodojo/policy).
TREE = POLICY_DIR if (POLICY_DIR / "innerloop" / "__init__.py").is_file() else POLICY_DIR.parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

from innerloop.base.controller.backend import Backend  # noqa: E402
from innerloop.base.episode import Episode  # noqa: E402
from innerloop.base.observation import clean_observation  # noqa: E402
from innerloop.planner.codex import DEFAULT_API_KEY_ENV  # noqa: E402

try:  # XPolicyLab is on the policy server's path; tests run without it.
    from XPolicyLab.model_template import ModelTemplate
    from XPolicyLab.utils.process_data import get_batch_size, get_robot_action_dim_info
except ImportError:  # pragma: no cover - offline tests
    ModelTemplate = object

    def get_robot_action_dim_info(_cfg):
        return {"arm_dim": [6, 6], "ee_dim": [1, 1]}

    def get_batch_size(_cfg):
        return 1

#: The answer that tells deploy.py to ask again: no action is ready yet (no simulator step is taken).
WAIT = {"innerloop": "wait"}
#: How long one get_action waits for the planner before answering WAIT.
ACTION_WAIT_S = 5.0
DEFAULT_STEP_LIMIT = 1050
#: What of the policy server's environment the planner process keeps.
PLANNER_ENV = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ", "TMPDIR", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
               "http_proxy", "https_proxy", "all_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "CODEX_CA_CERTIFICATE")


#: Settings that name a file or a folder. A relative value is relative to the folder of the deploy.yml it is
#: written in (so the shipped defaults name what install.sh puts under ``runtime/``), or else to this shell's folder.
PATH_KEYS = ("codex_bin", "agent_python", "sandbox_python", "run_root", "api_key_file")
#: Of those, the ones that name a program: a bare name without a slash is left to be found on PATH.
PROGRAM_KEYS = ("codex_bin", "agent_python", "sandbox_python")


def resolve_path(value, base: Path, program: bool = False) -> str:
    """A setting that names a file or folder, as an absolute path (a bare ``program`` name is left for PATH)."""
    text = str(value)
    if text.startswith("~"):
        return str(Path(text).expanduser())
    if os.path.isabs(text) or (program and "/" not in text):
        return text
    local = Path(base) / text
    if not local.exists() and (POLICY_DIR / text).exists():
        return str(POLICY_DIR / text)
    return str(local)


def load_config(overrides: dict, path=None) -> dict:
    """deploy.yml (this shell's, or ``path``), then the given overrides, then the INNERLOOP_* environment variables."""
    path = Path(path or POLICY_DIR / "deploy.yml")
    cfg = yaml.safe_load(path.read_text()) or {}
    cfg.update({k: v for k, v in dict(overrides).items() if v is not None})
    for key, env in (("codex_home", "INNERLOOP_CODEX_HOME"), ("agent_python", "INNERLOOP_AGENT_PYTHON"),
                     ("run_root", "INNERLOOP_RUN_ROOT"), ("reasoning_effort", "INNERLOOP_REASONING_EFFORT"),
                     ("model", "INNERLOOP_MODEL"), ("checkpoint_reviewer", "INNERLOOP_CHECKPOINT_REVIEWER"),
                     ("codex_script", "INNERLOOP_CODEX_SCRIPT"), ("codex_bin", "INNERLOOP_CODEX_BIN"),
                     ("judge_url", "INNERLOOP_JUDGE_URL"), ("planner_module", "INNERLOOP_PLANNER_MODULE"),
                     ("model_access", "INNERLOOP_MODEL_ACCESS"),
                     ("api_base_url", "INNERLOOP_API_BASE_URL"), ("api_model", "INNERLOOP_API_MODEL"),
                     ("api_key_env", "INNERLOOP_API_KEY_ENV"), ("api_key_file", "INNERLOOP_API_KEY_FILE")):
        if os.environ.get(env):
            cfg[key] = os.environ[env]
    for key, env in (("max_plans", "INNERLOOP_MAX_PLANS"), ("wall_seconds", "INNERLOOP_WALL_SECONDS"),
                     ("turn_seconds", "INNERLOOP_TURN_SECONDS"), ("max_input_tokens", "INNERLOOP_MAX_INPUT_TOKENS"),
                     ("conversation_rounds", "INNERLOOP_CONVERSATION_ROUNDS")):
        if os.environ.get(env):
            cfg[key] = int(float(os.environ[env]))
    if os.environ.get("INNERLOOP_CODE_MOTION"):
        cfg["code_motion"] = os.environ["INNERLOOP_CODE_MOTION"].strip().lower() not in ("0", "false", "off", "no")
    for key in PATH_KEYS:
        if cfg.get(key):
            cfg[key] = resolve_path(cfg[key], path.parent, program=key in PROGRAM_KEYS)
    return cfg


class PlannerProcess:
    """The planner (innerloop.planner.agent) for one episode, in its own interpreter and process group."""

    def __init__(self, cfg: dict, root: Path):
        self.root = Path(root)
        python = cfg.get("agent_python") or sys.executable
        config_path = self.root / "planner_config.json"
        keys = ("model", "reasoning_effort", "checkpoint_reviewer", "judge_url", "codex_home", "codex_bin",
                "checkpoint_effort", "sandbox_python", "sandbox_memory_mib", "max_turn_retries", "max_input_tokens",
                "conversation_rounds", "conversation_context_share", "code_motion", "codex_script", "platform_assets",
                "model_access", "api_base_url", "api_model", "api_key_env", "api_key_file")
        config_path.write_text(json.dumps({k: cfg.get(k) for k in keys}, indent=1))
        env = {k: os.environ[k] for k in PLANNER_ENV if k in os.environ}
        env.update(PYTHONPATH=str(TREE), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
        # The model API key, when the planner reaches its model with one: the variable named by api_key_env is
        # passed on as it is. Its value is written to no file here; the settings file holds the name only.
        key_env = str(cfg.get("api_key_env") or DEFAULT_API_KEY_ENV)
        if str(cfg.get("model_access") or "").strip().lower() != "account" and cfg.get("api_base_url") \
                and os.environ.get(key_env):
            env[key_env] = os.environ[key_env]
        if cfg.get("codex_home"):
            env["CODEX_HOME"] = str(cfg["codex_home"])
        self.log = open(self.root / "planner.log", "ab")  # noqa: SIM115
        module = cfg.get("planner_module") or "innerloop.planner.agent"
        self.proc = subprocess.Popen([str(python), "-u", "-m", str(module), "--episode-dir", str(self.root),
                                      "--config", str(config_path)], cwd=str(TREE), env=env, stdout=self.log,
                                     stderr=subprocess.STDOUT, start_new_session=True)

    def poll(self):
        return self.proc.poll()

    def stop(self, grace_s: float = 20.0):
        (self.root / "STOP").touch()
        try:
            self.proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    self.proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    continue
        self.log.close()


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = load_config(model_cfg)
        self.dims = get_robot_action_dim_info(self.model_cfg["env_cfg_type"])
        self.batch_size = get_batch_size(self.model_cfg["env_cfg_type"])
        if self.model_cfg["env_cfg_type"] != "arx_x5" or self.model_cfg["action_type"] != "joint":
            raise ValueError("Supported interface: arx_x5 / joint")
        if len(self.dims["arm_dim"]) != 2 or self.dims["ee_dim"] != [1, 1]:
            raise ValueError("Expected dual X5 arms and scalar gripper commands")
        self.debug = os.environ.get("EVAL_ENV_TYPE") == "debug"
        if not self.debug:
            import importlib.util

            missing = [m for m in ("torch", "curobo", "transforms3d", "PIL") if importlib.util.find_spec(m) is None]
            if missing:
                raise RuntimeError(f"policy interpreter {sys.executable} lacks {missing}: the controller needs torch and "
                                   "cuRobo (the policy environment of INSTALLATION.md)")
        self.backend = self.worker = self.episode = self.obs = self.planner = None
        self.fresh = False
        self.waiting = False

    def reset(self):
        if self.backend is not None:
            self.backend.cancel()
        if self.worker is not None:
            self.worker.join(timeout=60)
            if self.worker.is_alive():
                raise RuntimeError("Previous policy worker did not stop; refusing overlapping episodes")
        if self.planner is not None:
            self.planner.stop()
        if self.backend is not None:
            self.backend.close()
        self.backend = self.worker = self.episode = self.obs = self.planner = None
        self.fresh = self.waiting = False

    def on_trial_end(self, result=None):
        # Lifecycle notification only. Never inspect or pass evaluation results to the agent.
        self.reset()

    def update_obs(self, obs):
        if self.debug:
            self.obs = {"state": {}}
            for i, a in enumerate(("left", "right")):
                for part, size in [("arm", self.dims["arm_dim"][i]), ("ee", self.dims["ee_dim"][i])]:
                    key = f"{a}_{part}_joint_state"
                    value = np.asarray(obs["state"][key], dtype=np.float32).reshape(-1)
                    if value.size != size or not np.isfinite(value).all():
                        raise ValueError("Invalid action dimension/value")
                    self.obs["state"][key] = value.copy()
        else:
            self.obs = clean_observation(obs, self.dims)
            if self.backend is None:
                limit = self.obs["additional_info"].get("step_limit")
                if limit is None:
                    limit = DEFAULT_STEP_LIMIT  # an environment that reports no limit: one value for every task
                self.backend = Backend(self.obs, int(limit))
            else:
                self.backend.update(self.obs)
        self.fresh = True
        self.waiting = False

    def _run_root(self) -> Path:
        explicit = os.environ.get("INNERLOOP_EPISODE_DIR")
        if explicit:
            path = Path(explicit)
            if path.exists():  # a client restart: a sibling folder, numbered
                n = 2
                while path.with_name(f"{path.name}_{n}").exists():
                    n += 1
                path = path.with_name(f"{path.name}_{n}")
            return path
        root = self.model_cfg.get("run_root") or POLICY_DIR / "runs"
        return Path(root) / uuid.uuid4().hex

    def get_action(self):
        if self.obs is None or not (self.fresh or self.waiting):
            raise RuntimeError("A fresh update_obs is required before each get_action")
        self.fresh = False
        if self.debug:
            return [{k: v.copy() for k, v in self.obs["state"].items()}]
        if self.worker is None:
            root = self._run_root()
            cfg = self.model_cfg

            def launch(folder):
                self.planner = PlannerProcess(cfg, folder)
                return self.planner

            self.episode = Episode(self.backend, root, cfg, planner_launcher=launch)
            self.worker = threading.Thread(target=self.episode.run, name="innerloop-episode", daemon=True)
            self.worker.start()
        action = self.backend.next_action(timeout=ACTION_WAIT_S)
        if action is None:
            self.waiting = True
            return [dict(WAIT)]
        self.waiting = False
        return [action]

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("Use one environment per policy server; launch independent servers for parallel trials")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and list(env_idx_list) != [0]:
            raise ValueError("Only environment index 0 is supported")
        return [self.get_action()]
