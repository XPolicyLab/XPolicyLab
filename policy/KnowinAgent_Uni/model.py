"""XPolicyLab policy-server implementation for KnowinAgent.

In ``EVAL_ENV_TYPE=sim`` mode, ``Model`` hosts a single zero-knowledge episode worker
per episode over ``RpcRoboDojoBackend``: observations pushed via ``update_obs(obs)``
feed the agent and single-step action chunks are served from ``get_action()`` with
locked joint-hold keepalive ticks whenever model reasoning exceeds the keepalive
threshold (default 90 s, safely under the 120 s WebSocket request timeout).

In ``EVAL_ENV_TYPE=debug`` mode, ``Model`` verifies decoded HxWx3 RGB camera frames,
runs a zero-API mock assembly check once per server, and returns single-step joint-hold
action chunks ``[hold_dict]`` to exercise the WebSocket transport end-to-end.
"""

from __future__ import annotations

import atexit
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import traceback
from typing import Any, Callable
import weakref

from XPolicyLab.model_template import ModelTemplate

if __package__:
    from ._paths import CONFIG, PACKAGE_ROOT
else:
    from _paths import CONFIG, PACKAGE_ROOT


def _ensure_package_on_path() -> None:
    root = str(PACKAGE_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def episode_config(task: str) -> dict[str, Any]:
    """Load the clean-room zero-knowledge episode configuration for ``task``."""
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["backend"]["task"] = str(task)
    cfg["brief"] = None
    switches = cfg.setdefault("switches", {})
    if os.environ.get("KNOWIN_AGENT_MODEL"):
        switches["agent.model"] = os.environ["KNOWIN_AGENT_MODEL"]
    if os.environ.get("KNOWIN_AGENT_EFFORT"):
        switches["agent.effort"] = os.environ["KNOWIN_AGENT_EFFORT"]
    agent = cfg.setdefault("agent", {})
    agent["binary"] = os.environ.get("KNOWIN_AGENT_CODEX_BIN", agent.get("binary", "codex"))
    agent["python"] = os.environ.get("KNOWIN_AGENT_PYTHON", sys.executable)
    agent["pythonpath"] = str(PACKAGE_ROOT)
    if os.environ.get("KNOWIN_AGENT_CODEX_HOME"):
        agent["codex_home_source"] = os.environ["KNOWIN_AGENT_CODEX_HOME"]
    if os.environ.get("KNOWIN_AGENT_AGENT_ISOLATION"):
        agent["isolation"] = json.loads(Path(os.environ["KNOWIN_AGENT_AGENT_ISOLATION"]).read_text(encoding="utf-8"))
    if os.environ.get("KNOWIN_AGENT_VIDEO_STRIDE"):
        cfg["video_stride"] = int(os.environ["KNOWIN_AGENT_VIDEO_STRIDE"])
    if os.environ.get("KNOWIN_AGENT_DEMO_VIDEO_ROOT"):
        cfg.setdefault("perception", {})["demo_video_root"] = os.environ["KNOWIN_AGENT_DEMO_VIDEO_ROOT"]
    return cfg


def _cleanup_model_ref(ref: "weakref.ReferenceType[Model]") -> None:
    model = ref()
    if model is not None:
        try:
            model.reset()
        except Exception:  # noqa: BLE001
            pass


class Model(ModelTemplate):
    def __init__(
        self,
        model_cfg: dict[str, Any],
        *,
        episode_runner: Callable[[dict[str, Any], Path, Any], dict[str, Any]] | None = None,
    ) -> None:
        self.model_cfg = dict(model_cfg or {})
        self.task_name = str(self.model_cfg.get("task_name") or "unknown")
        self.action_type = str(self.model_cfg.get("action_type") or "joint")
        self.debug = os.environ.get("EVAL_ENV_TYPE") == "debug"
        if not self.debug and os.environ.get("KNOWIN_AGENT_DRY_RUN", "0") == "1":
            raise RuntimeError("KNOWIN_AGENT_DRY_RUN=1 requires EVAL_ENV_TYPE=debug")

        keepalive_raw = self.model_cfg.get(
            "ws_keepalive_s",
            os.environ.get("KNOWIN_AGENT_WS_KEEPALIVE_S", "90.0"),
        )
        self.keepalive_s = max(0.01, float(keepalive_raw))
        self.reset_join_timeout_s = max(1.0, float(os.environ.get("KNOWIN_AGENT_RESET_JOIN_TIMEOUT_S", "30.0")))
        self._episode_runner = episode_runner

        self._hold: dict[str, Any] | None = None
        self._debug_checked = False
        self._debug_actions = 0

        self._episode_idx = 0
        self._backend: Any = None
        self._worker: threading.Thread | None = None
        self._run_dir: Path | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_error: str | None = None

        _ensure_package_on_path()
        atexit.register(_cleanup_model_ref, weakref.ref(self))

    def _trace_dir(self) -> Path:
        root = os.environ.get("KNOWIN_AGENT_TRACE_DIR") or os.path.join(
            tempfile.gettempdir(), "knowin_agent_traces"
        )
        Path(root).mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=f"{self.task_name}-ep{self._episode_idx:03d}-", dir=root))

    def _run_debug_assembly_check(self) -> None:
        if self._debug_checked:
            return
        from knowin_agent.assembly import assemble
        from knowin_agent.backends.mock import demo_world

        cfg = copy.deepcopy(episode_config(self.task_name))
        cfg["perception"] = {"depth": "none"}
        cfg["video_stride"] = 0
        trace_root = os.environ.get("KNOWIN_AGENT_TRACE_DIR")
        if trace_root:
            Path(trace_root).mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix=f"knowin-agent-debug-{self.task_name}-", dir=trace_root))
        mock = demo_world()
        try:
            kit = assemble(cfg, run_dir, backend=mock)
            if kit.workspace is None or kit.session is None:
                raise RuntimeError("debug assembly failed to initialize episode kit")
            receipt = {
                "mode": "debug",
                "task": self.task_name,
                "model_requests": 0,
                "perception_requests": 0,
                "scored": False,
            }
            (run_dir / "debug.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(f"[KnowinAgent][DEBUG] {self.task_name}: assembly ok; receipt={run_dir / 'debug.json'}", flush=True)
            self._debug_checked = True
        finally:
            mock.close()

    def _stop_active_episode(self) -> None:
        backend = self._backend
        worker = self._worker
        self._backend = None
        self._worker = None
        self._run_dir = None
        if backend is not None:
            backend.mark_episode_end("episode_ended")
        if worker is not None and worker.is_alive():
            worker.join(timeout=self.reset_join_timeout_s)
        if backend is not None:
            backend.close()

    def _start_episode(self, initial_obs: dict[str, Any]) -> None:
        from knowin_agent.backends.robodojo.rpc import RpcRoboDojoBackend
        from knowin_agent.bridge.host import run_hosted_episode

        self._episode_idx += 1
        run_dir = self._trace_dir()
        backend = RpcRoboDojoBackend(initial_obs, task=self.task_name)
        cfg = episode_config(self.task_name)
        runner = self._episode_runner

        def _worker() -> None:
            try:
                if runner is not None:
                    result = runner(cfg, run_dir, backend)
                else:
                    result = run_hosted_episode(cfg, run_dir, backend=backend)
                self._last_result = result
                print(
                    f"[KnowinAgent] {self.task_name}: stopped ({result.get('stop_reason')}), "
                    f"{result.get('executions')} programs",
                    flush=True,
                )
            except Exception:  # noqa: BLE001
                self._last_error = traceback.format_exc()
                print(f"[KnowinAgent] {self.task_name}: episode error\n{self._last_error}", flush=True)
            finally:
                backend.mark_agent_done()

        self._backend = backend
        self._run_dir = run_dir
        self._last_result = None
        self._last_error = None
        self._worker = threading.Thread(
            target=_worker,
            name=f"knowin-agent-{self.task_name}-ep{self._episode_idx}",
            daemon=True,
        )
        self._worker.start()

    def reset(self) -> None:
        if self.debug:
            self._hold = None
            self._debug_actions = 0
            self._run_debug_assembly_check()
            return
        self._stop_active_episode()

    def on_trial_end(self, payload: dict[str, Any] | None = None) -> None:
        del payload
        self.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.debug:
            for cam in (obs.get("vision") or {}).values():
                color = cam.get("color")
                if getattr(color, "ndim", None) != 3 or color.shape[-1] != 3:
                    raise ValueError("debug mode requires decoded HxWx3 RGB camera frames")
            state = obs["state"]
            if self.action_type == "ee":
                self._hold = {
                    k: v
                    for k, v in state.items()
                    if k.endswith("ee_pose") or k.endswith("ee_joint_state")
                }
            else:
                self._hold = {
                    k: v
                    for k, v in state.items()
                    if k.endswith("arm_joint_state") or k.endswith("ee_joint_state")
                }
            if not self._hold:
                raise ValueError("debug observation missing arm/gripper joint state")
            return

        if self._backend is None:
            self._start_episode(obs)
        else:
            self._backend.push_obs(obs)

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise RuntimeError("KnowinAgent runs one agent per environment; keep eval_batch: false in deploy.yml")
        self.update_obs(obs_list[0])

    def get_action(self) -> Any:
        if self.debug:
            if self._hold is None:
                raise RuntimeError("debug get_action called before update_obs")
            self._debug_actions += 1
            return [self._hold]

        if self._backend is None:
            raise RuntimeError("get_action called before update_obs")
        actions, kind = self._backend.next_action(timeout_s=self.keepalive_s)
        if kind == "keepalive_hold":
            print(
                f"[KnowinAgent] {self.task_name}: keepalive hold tick (thinking >{self.keepalive_s:.0f}s)",
                flush=True,
            )
        return actions

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> Any:
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise RuntimeError("KnowinAgent runs one agent per environment; keep eval_batch: false in deploy.yml")
        return [self.get_action()]
