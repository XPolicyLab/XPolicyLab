"""XPolicyLab policy-server adapter for E5prit_RUA.

In ``EVAL_ENV_TYPE=sim`` mode, ``Model`` manages one isolated episode worker thread
connected to the policy server through ``RpcEnvBridge``. Keepalive polls emit
``{"wait": True}`` so agent reasoning never consumes simulator ticks or exceeds
WebSocket timeouts, and completion emits ``{"finish": True}`` to hold the final pose.

In ``EVAL_ENV_TYPE=debug`` mode, ``Model`` checks decoded HxWx3 uint8 RGB frames
(without decoding images itself), performs a one-time zero-network wiring check across
the 8 MCP tools, 80 SDK callables, and bundled CAD silhouette asset, and returns
validated joint-hold action dictionaries derived from ``obs["state"]``.
"""

from __future__ import annotations

import atexit
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import traceback
from typing import Any, Callable
import uuid
import weakref

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.action_chunks import validate_robot_state_dict
from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_robot_state_schema


def _ensure_e5prit_on_path() -> Path:
    here = Path(__file__).resolve()
    candidates: list[Path] = []
    env_root = os.environ.get("E5PRIT_RUA_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    candidates.append(here.parent)
    if len(here.parents) > 2:
        # Locate e5prit_rua/ in the top-level dev repo layout only (not XPolicyLab or env_cfg/).
        candidates.append(here.parents[2])
    for root in candidates:
        if (root / "e5prit_rua" / "__init__.py").is_file():
            root_str = str(root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return root
    raise RuntimeError(
        "Unable to locate the e5prit_rua package; set E5PRIT_RUA_ROOT or keep e5prit_rua/ alongside model.py."
    )


_DISABLED_DEMO_VALUES = frozenset({"none", "off", "0", "false"})
_PREVIEW_BASE_SUBDIRS = ((), ("RoboDojo",), ("data",), ("data", "RoboDojo"))


def _is_regular_dir(path: Path) -> bool:
    return not path.is_symlink() and path.is_dir()


def _dir_has_mp4(directory: Path) -> bool:
    try:
        for entry in directory.iterdir():
            if entry.is_symlink():
                continue
            if entry.is_file() and entry.suffix.lower() == ".mp4":
                return True
            if entry.is_dir() and _dir_has_mp4(entry):
                return True
    except OSError:
        return False
    return False


def _has_valid_preview_root(root: Path) -> bool:
    if not _is_regular_dir(root):
        return False
    for parts in _PREVIEW_BASE_SUBDIRS:
        base = root
        valid_base = True
        for part in parts:
            base = base / part
            if not _is_regular_dir(base):
                valid_base = False
                break
        if not valid_base:
            continue
        try:
            entries = sorted(base.iterdir())
        except OSError:
            continue
        for scenario_dir in entries:
            if not _is_regular_dir(scenario_dir):
                continue
            arx_dir = scenario_dir / "arx_x5"
            if not _is_regular_dir(arx_dir):
                continue
            pv_dir = arx_dir / "preview_video"
            if _is_regular_dir(pv_dir) and _dir_has_mp4(pv_dir):
                return True
    return False


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _cleanup_model_ref(ref: "weakref.ReferenceType[Model]") -> None:
    model = ref()
    if model is not None:
        try:
            model.reset()
        except Exception:  # noqa: BLE001
            pass


def _make_debug_mock_backend() -> Any:
    from e5prit_rua.core.robot.arx_kinematics import DualArxKinematics, DualArxPlanner
    from e5prit_rua.core.robot.calibration import build_arx_spec
    from e5prit_rua.core.robot.schema import ArmState, Budget, CameraFrame, EnvInterface, Observation

    kin = DualArxKinematics()
    planner = DualArxPlanner(kin)
    spec = build_arx_spec(planner)
    q_init = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    k_mat = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ext_head = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ext_wrist = np.array(
        [
            [0.0, -1.0, 0.0, -0.15],
            [-1.0, 0.0, 0.0, 0.15],
            [0.0, 0.0, -1.0, 1.25],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    cams = {
        "head": CameraFrame(name="head", rgb=frame.copy(), intrinsics=k_mat, extrinsics=ext_head),
        "left_wrist": CameraFrame(name="left_wrist", rgb=frame.copy(), intrinsics=k_mat, extrinsics=ext_wrist),
        "right_wrist": CameraFrame(name="right_wrist", rgb=frame.copy(), intrinsics=k_mat, extrinsics=ext_wrist),
    }
    arms = {
        side: ArmState(
            ee_pose=kin.fk(side, q_init),
            joints=q_init.copy(),
            gripper_opening=0.95,
            gripper_command=1.0,
        )
        for side in ("left", "right")
    }
    obs = Observation(tick=0, arms=arms, cameras=cams, instruction="debug wiring check")

    class _MockBackend(EnvInterface):
        profile = spec
        task = "debug"

        def observe(self) -> Observation:
            return obs

        def budget(self) -> Budget:
            return Budget(0, None)

        def instruction(self) -> str:
            return "debug wiring check"

        def detailed_instruction(self) -> str:
            return "debug wiring check"

    return _MockBackend()


class _NullSegmenter:
    def segment(self, frame: Any, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Any]:
        del frame, text, min_score, max_masks
        return []


class Model(ModelTemplate):
    def __init__(
        self,
        model_cfg: dict[str, Any],
        *,
        episode_runner: Callable[[dict[str, Any], Path, Any], dict[str, Any]] | None = None,
    ) -> None:
        self._e5prit_root = _ensure_e5prit_on_path()
        self.model_cfg = dict(model_cfg or {})
        self.env_cfg_type = str(self.model_cfg.get("env_cfg_type") or "arx_x5")
        self.action_type = str(self.model_cfg.get("action_type") or "joint")
        self.task_name = str(self.model_cfg.get("task_name") or "unknown")
        self.debug = os.environ.get("EVAL_ENV_TYPE", "").strip().lower() == "debug"

        if not self.debug and self.action_type != "joint":
            raise ValueError(f"E5prit_RUA currently supports action_type='joint', got {self.action_type!r}")

        self._robot_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self._action_schema = get_robot_state_schema(self.action_type, self._robot_dim_info)

        keepalive_raw = os.environ.get("E5PRIT_RUA_WS_KEEPALIVE_S") or self.model_cfg.get("ws_keepalive_s", 15.0)
        self.keepalive_s = max(0.05, float(keepalive_raw))
        self.reset_join_timeout_s = max(1.0, float(os.environ.get("E5PRIT_RUA_RESET_JOIN_TIMEOUT_S", "30.0")))
        self._episode_runner = episode_runner

        self._debug_checked = False
        self._debug_hold: dict[str, np.ndarray] | None = None

        self._episode_idx = 0
        self._backend: Any = None
        self._worker: threading.Thread | None = None
        self._run_dir: Path | None = None
        self._last_run_dir: Path | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_error: str | None = None

        atexit.register(_cleanup_model_ref, weakref.ref(self))

    @property
    def last_run_dir(self) -> Path | None:
        return self._last_run_dir

    @property
    def last_result(self) -> dict[str, Any] | None:
        return self._last_result

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _build_episode_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "backend": {"task": self.task_name},
            "agent": deepcopy(dict(self.model_cfg.get("agent") or {})),
            "critic": deepcopy(dict(self.model_cfg.get("critic") or {})),
            "limits": deepcopy(dict(self.model_cfg.get("limits") or {})),
            "perception": deepcopy(dict(self.model_cfg.get("perception") or {})),
            "wam4d": deepcopy(dict(self.model_cfg.get("wam4d") or {})),
        }

        agent = cfg["agent"]
        agent.setdefault("model", "gpt-6.3-astra")
        agent.setdefault("binary", "codex")
        agent.setdefault("effort", "xhigh")
        agent["python"] = os.environ.get("E5PRIT_RUA_PYTHON", sys.executable)
        agent["pythonpath"] = str(self._e5prit_root)
        if os.environ.get("E5PRIT_RUA_MODEL"):
            agent["model"] = os.environ["E5PRIT_RUA_MODEL"]
        if os.environ.get("E5PRIT_RUA_EFFORT"):
            agent["effort"] = os.environ["E5PRIT_RUA_EFFORT"]
        if os.environ.get("E5PRIT_RUA_CODEX_BIN"):
            agent["binary"] = os.environ["E5PRIT_RUA_CODEX_BIN"]
        if os.environ.get("E5PRIT_RUA_CODEX_HOME"):
            agent["codex_home_source"] = os.environ["E5PRIT_RUA_CODEX_HOME"]
        if os.environ.get("E5PRIT_RUA_ISOLATION_JSON"):
            iso_path = Path(os.environ["E5PRIT_RUA_ISOLATION_JSON"])
            agent["isolation"] = json.loads(iso_path.read_text(encoding="utf-8"))
        if os.environ.get("E5PRIT_RUA_EXTRA_ARGS"):
            parsed_extra = json.loads(os.environ["E5PRIT_RUA_EXTRA_ARGS"])
            if not isinstance(parsed_extra, list):
                raise ValueError("E5PRIT_RUA_EXTRA_ARGS must be a JSON list")
            agent["extra_args"] = [str(item) for item in parsed_extra]
        if os.environ.get("E5PRIT_RUA_TOOL_TIMEOUT_S"):
            agent["tool_timeout_sec"] = int(os.environ["E5PRIT_RUA_TOOL_TIMEOUT_S"])

        limits = cfg["limits"]
        if os.environ.get("E5PRIT_RUA_WALL_SECONDS"):
            limits["wall_seconds"] = float(os.environ["E5PRIT_RUA_WALL_SECONDS"])
        if os.environ.get("E5PRIT_RUA_MAX_RESUMES"):
            limits["max_resumes"] = int(os.environ["E5PRIT_RUA_MAX_RESUMES"])

        critic = cfg["critic"]
        critic["enabled"] = _parse_bool_env("E5PRIT_RUA_CRITIC_ENABLED", bool(critic.get("enabled", True)))
        critic.setdefault("model", agent.get("model"))
        if os.environ.get("E5PRIT_RUA_CRITIC_MODEL"):
            critic["model"] = os.environ["E5PRIT_RUA_CRITIC_MODEL"]
        if os.environ.get("E5PRIT_RUA_CRITIC_EFFORT"):
            critic["effort"] = os.environ["E5PRIT_RUA_CRITIC_EFFORT"]

        perception = cfg["perception"]
        if os.environ.get("E5PRIT_RUA_SAM3_URL"):
            perception["sam3_url"] = os.environ["E5PRIT_RUA_SAM3_URL"]
        if os.environ.get("E5PRIT_RUA_DEPTH_URL"):
            perception["depth_url"] = os.environ["E5PRIT_RUA_DEPTH_URL"]
        if os.environ.get("E5PRIT_RUA_DEPTH_MODE"):
            perception["depth"] = os.environ["E5PRIT_RUA_DEPTH_MODE"]
        env_demo_root = os.environ.get("E5PRIT_RUA_DEMO_VIDEO_ROOT")
        if env_demo_root is not None and env_demo_root.strip():
            raw_demo = env_demo_root.strip()
            perception["demo_video_root"] = None if raw_demo.lower() in _DISABLED_DEMO_VALUES else raw_demo
        elif perception.get("demo_video_root"):
            raw_demo = str(perception["demo_video_root"]).strip()
            if raw_demo.lower() in _DISABLED_DEMO_VALUES:
                perception["demo_video_root"] = None
            else:
                demo_path = Path(raw_demo).expanduser()
                if not demo_path.is_absolute():
                    demo_path = Path(__file__).resolve().parent / demo_path
                perception["demo_video_root"] = str(demo_path)
        else:
            candidates = (
                Path(__file__).resolve().parent / "weights" / "preview_videos",
                self._e5prit_root / "weights" / "preview_videos",
            )
            seen_candidates: set[Path] = set()
            for cand in candidates:
                if cand in seen_candidates:
                    continue
                seen_candidates.add(cand)
                if _has_valid_preview_root(cand):
                    perception["demo_video_root"] = str(cand)
                    break

        wam4d = cfg["wam4d"]
        wam4d["enabled"] = _parse_bool_env("E5PRIT_RUA_WAM_ENABLED", bool(wam4d.get("enabled", True)))
        if os.environ.get("E5PRIT_RUA_WAM_URL"):
            wam4d["url"] = os.environ["E5PRIT_RUA_WAM_URL"]
        if os.environ.get("E5PRIT_RUA_WAM_TIMEOUT_S"):
            wam4d["timeout_s"] = float(os.environ["E5PRIT_RUA_WAM_TIMEOUT_S"])
        if os.environ.get("E5PRIT_RUA_WAM_BUDGET_S"):
            wam4d["budget_s"] = float(os.environ["E5PRIT_RUA_WAM_BUDGET_S"])
        return cfg

    def _trace_dir(self) -> Path:
        root = os.environ.get("E5PRIT_RUA_TRACE_DIR") or os.path.join(
            tempfile.gettempdir(), "e5prit_rua_traces"
        )
        Path(root).mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=f"ep-{uuid.uuid4().hex[:12]}-", dir=root))

    def _run_debug_wiring_check(self) -> None:
        if self._debug_checked:
            return
        from e5prit_rua.core.engine.bootstrap import build_session
        from e5prit_rua.core.ops.visual_servo import _locate_silhouette_archive

        tmp_root = Path(tempfile.mkdtemp(prefix=f"e5prit-rua-debug-{uuid.uuid4().hex[:8]}-"))
        backend = _make_debug_mock_backend()
        kit = None
        try:
            cfg = self._build_episode_config()
            cfg["perception"] = {"depth": "none"}
            cfg["wam4d"] = {"enabled": False}
            cfg["limits"] = {"wall_seconds": 60.0, "max_executions": 10}
            kit = build_session(cfg, tmp_root, backend=backend, segmenter=_NullSegmenter())
            tool_count = len(kit.tools.tool_schemas())
            if tool_count != 8:
                raise RuntimeError(f"Expected 8 MCP tools, found {tool_count}")
            callable_ops = [k for k, v in kit.session.api.namespace().items() if callable(v)]
            if len(callable_ops) != 80:
                raise RuntimeError(f"Expected 80 SDK callables, found {len(callable_ops)}")
            cad_path = _locate_silhouette_archive()
            if cad_path is None or not cad_path.is_file():
                raise RuntimeError("Bundled wrist_finger_silhouettes.npz CAD archive not found")
            print(
                f"[E5prit_RUA][DEBUG] wiring ok: mcp={tool_count} sdk={len(callable_ops)} cad={cad_path.name}",
                flush=True,
            )
            self._debug_checked = True
        finally:
            if kit is not None:
                kit.cleanup_episode_local()
            backend.close()
            shutil.rmtree(tmp_root, ignore_errors=True)

    def _extract_debug_hold(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        vision = obs.get("vision") or {}
        if not vision:
            raise ValueError("debug observation missing vision cameras")
        for cam_name, cam_entry in vision.items():
            color = cam_entry.get("color") if isinstance(cam_entry, dict) else cam_entry
            arr = np.asarray(color)
            if arr.ndim != 3 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
                raise ValueError(
                    f"debug camera {cam_name!r} expected decoded HxWx3 uint8 RGB, got shape={arr.shape}, dtype={arr.dtype}"
                )
        state = obs.get("state")
        if not isinstance(state, dict):
            raise ValueError("debug observation missing state dict")
        hold: dict[str, np.ndarray] = {}
        for key in self._action_schema:
            if key not in state:
                raise KeyError(f"debug observation state missing required key {key!r}")
            hold[key] = np.asarray(state[key], dtype=np.float64).reshape(-1).copy()
        validate_robot_state_dict(hold, self._robot_dim_info, self.action_type)
        return hold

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
        from e5prit_rua.core.link.env_bridge import RpcEnvBridge
        from e5prit_rua.core.link.session_host import execute_episode_session

        self._episode_idx += 1
        run_dir = self._trace_dir()
        backend = RpcEnvBridge(initial_obs, task=self.task_name)
        cfg = self._build_episode_config()
        runner = self._episode_runner

        def _worker() -> None:
            try:
                if runner is not None:
                    result = runner(cfg, run_dir, backend)
                else:
                    result = execute_episode_session(cfg, run_dir, backend=backend)
                self._last_result = result
                print(
                    f"[E5prit_RUA] {self.task_name}: stopped ({result.get('stop_reason')}), "
                    f"{result.get('executions')} executions",
                    flush=True,
                )
            except Exception:  # noqa: BLE001
                self._last_error = traceback.format_exc()
                print(f"[E5prit_RUA] {self.task_name}: episode error\n{self._last_error}", flush=True)
            finally:
                backend.mark_agent_done()

        self._backend = backend
        self._run_dir = run_dir
        self._last_run_dir = run_dir
        self._last_result = None
        self._last_error = None
        self._worker = threading.Thread(
            target=_worker,
            name=f"e5prit-rua-{self.task_name}-ep{self._episode_idx}",
            daemon=True,
        )
        self._worker.start()

    def reset(self) -> None:
        if self.debug:
            self._debug_hold = None
            self._run_debug_wiring_check()
            return
        self._stop_active_episode()

    def on_trial_end(self, payload: dict[str, Any] | None = None) -> None:
        del payload
        self.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.debug:
            self._debug_hold = self._extract_debug_hold(obs)
            return
        if self._backend is None:
            self._start_episode(obs)
        else:
            self._backend.push_obs(obs)

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise RuntimeError("E5prit_RUA runs one agent per environment; keep eval_batch: false in deploy.yml")
        self.update_obs(obs_list[0])

    def get_action(self) -> Any:
        if self.debug:
            if self._debug_hold is None:
                raise RuntimeError("debug get_action called before update_obs")
            return [deepcopy(self._debug_hold)]

        if self._last_error is not None:
            raise RuntimeError(f"E5prit_RUA episode worker failed:\n{self._last_error}")
        if self._backend is None:
            raise RuntimeError("get_action called before update_obs")
        actions, kind = self._backend.next_action(timeout_s=self.keepalive_s)
        if self._last_error is not None:
            raise RuntimeError(f"E5prit_RUA episode worker failed:\n{self._last_error}")
        if kind == "idle_wait":
            return {"wait": True}
        if kind == "session_done":
            return {"finish": True}
        for step in actions:
            validate_robot_state_dict(step, self._robot_dim_info, self.action_type)
        return actions

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> Any:
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise RuntimeError("E5prit_RUA runs one agent per environment; keep eval_batch: false in deploy.yml")
        return [self.get_action()]
