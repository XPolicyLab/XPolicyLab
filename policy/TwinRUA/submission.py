"""Run the native RoboDojo environment service and supervise the TwinRUA planner."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent
RUNTIME = str(POLICY_DIR / "runtime")
if RUNTIME not in sys.path:
    sys.path.insert(0, RUNTIME)

from twin_rua.artifacts.store import ArtifactStore
from twin_rua.integrations.robodojo.environment.adapter import Adapter
from twin_rua.integrations.robodojo.environment.native_compat import native_call
from twin_rua.integrations.robodojo.environment.server import _OwnerThreadBackend
from twin_rua.services.environment.contracts import EpisodeInfo
from twin_rua.services.environment.routes import build_router
from twin_rua.services.environment.service import EnvironmentService
from twin_rua.services.hosting import HttpServer, create_app

SWITCHES = {
    "RD_TOOL_MOVE_HELP": "1", "RD_FAST_PREVIEW": "1", "RD_TWIN_STALE_POSE": "1",
    "RD_TWIN_ROW_BUDGET": "1", "RD_GRIP_REPORT": "1", "RD_HELD_CHECK": "1",
    "RD_TWIN_HISTORY": "1", "RD_TWIN_COMPACT_BUDGET": "1", "RD_TWIN_RELOCATE": "1",
    "RD_TWIN_QUERY_CROPS": "1", "RD_TWIN_QUERY_COORDS": "1", "RD_CODEX_TRIM": "1",
    "RD_OPERATOR_CHECKPOINT": "1", "RD_TWIN_IDENTITY_GUARD": "1", "RD_CODEX_RECEIPT_GUARD": "1",
    "RD_ROBOT_VISUAL_MASK": "1", "RD_THIN_GRIP_FIX": "1", "RD_TWIN_STATIONARY_REANCHOR": "1",
    "RD_CROSS_SNAPSHOT_TRIANGULATE": "1", "RD_MAINTAINER_REASONING_EFFORT": "medium",
    "RD_EMPTY_GRASP_GUARD": "1", "RD_TWIN_TRACKING_FIX": "1", "RD_TWIN_TRANSIT_GUARD": "1",
    "RD_TWIN_CONTEXT_GUARD": "1", "RD_TWIN_BATCH9_GUARD": "1", "RD_TWIN_QUEUE_COALESCE": "1",
    "RD_INTERARM_ESCAPE": "1", "RD_BATCH11_RECOVERY": "1",
    "RD_BATCH12_INTERMEDIATE_OFFER_SKIP": "1", "RD_BATCH12_SYNC_BYPASS": "1",
    "RD_GRIPPER_EARLY_STOP": "1", "RD_SKILL_DEDUP": "1", "RD_BATCH15_IK_CACHE": "1",
    "RD_POST_RELEASE_LIFT_GUARD": "1", "RD_LIVELOCK_GUARD": "1",
}
RUNTIME_SWITCHES = {
    "TWIN_RUA_TWIN_CALIBRATED_RGB": "1", "TWIN_RUA_GUARD_LOG": "1",
    "RD_SETTLE_MODE": "all", "RD_TWIN_RECOVERY": "on", "RD_TWIN_EFFECTS": "on",
    "RD_TWIN_GEOMETRY": "on", **SWITCHES,
}
PHYSX_ERRORS = ("PhysXBrokenError", "PhysXFatalError")


class _EvalView:
    """Expose robot, camera and episode controls without evaluator scores."""

    step_lim = 10000

    def __init__(self, task_env):
        self._env = task_env

    def __getattr__(self, name):
        if name in {"dt", "robot_manager", "camera_manager", "render", "get_obs", "get_obs_batch",
                    "take_action", "take_action_cnt", "end_flag"}:
            return getattr(self._env, name)
        raise AttributeError(name)

    def call(self, operation, *, allow_released=False):
        # cuRobo and camera projection require the original EvalEnv.
        return native_call(self._env, operation, allow_released=allow_released)


class _AttachedAdapter(Adapter):
    """Native adapter with evaluator-owned finish and close semantics."""

    def outcome(self):
        complete = self.ended
        return {
            "task_success": None,
            "native_score": None,
            "complete": complete,
            "terminated": complete,
            "truncated": False,
            "steps": self.steps,
            "finish_request": self.finish_request,
            "stop_reason": self.stop_reason or ("native_terminal" if complete else None),
        }

    def finish(self, reason: str, status: str | None = None):
        if not self.sealed:
            from twin_rua.integrations.robodojo.environment.finalization import finish_policy
            reason, _ = finish_policy(self.output, reason, status)
            if self.started and self.ended and reason == "agent_stopped_early":
                reason = "native_end"
            self.sealed, self.stop_reason = True, reason
            self.finish_request = {"reason": reason, "status": status}
            outcome = self.outcome()
            self._save_native_outcome(outcome)
            return outcome
        return self.outcome()

    def close(self):
        for solver in list(self.ik_solvers.values()):
            self._native_call(self.env, lambda _: solver.release(), allow_released=True)
        self.ik_solvers.clear()
        self.closed = True


def _layout_for(task_env, env_dir: Path, task_name: str) -> tuple[Path, str, int]:
    seed = int(getattr(task_env, "eval_seed", 0) or 0)
    layout_id = int((getattr(task_env, "env_seeds", None) or [0])[0] or 0)
    candidate = None
    try:
        scene_info = task_env.seed_manager.get_seed_scene_info(layout_id)
        if isinstance(scene_info, dict):
            candidate = scene_info.get("scene_layout")
    except Exception:
        candidate = None
    if isinstance(candidate, (str, os.PathLike)) and Path(candidate).is_file():
        layout = Path(candidate).resolve()
    else:
        layout = env_dir / "layout.json"
        layout.write_text(json.dumps({"task": task_name, "seed": seed, "layout_id": layout_id}) + "\n", encoding="utf-8")
    return layout, hashlib.sha256(layout.read_bytes()).hexdigest(), seed


def _resolve_api_key() -> str:
    for name in ("TWIN_RUA_API_KEY", "DEEPSEEK_API_KEY"):
        value = str(os.environ.get(name) or "").strip()
        if value:
            return value
    file_name = str(os.environ.get("TWIN_RUA_API_KEY_FILE") or "").strip()
    if file_name:
        value = Path(file_name).expanduser().read_text(encoding="utf-8").strip()
        if value:
            return value
    raise RuntimeError("TwinRUA requires TWIN_RUA_API_KEY, DEEPSEEK_API_KEY, or TWIN_RUA_API_KEY_FILE")


def _resolve_planner_python(cfg, model_client=None):
    candidate = os.environ.get("TWIN_RUA_PLANNER_PYTHON") or cfg.get("planner_python")
    if candidate:
        path = Path(candidate).expanduser().absolute()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise RuntimeError(f"TWIN_RUA_PLANNER_PYTHON is not executable: {path}")
        return str(path)
    if model_client is not None:
        try:
            info = model_client.call(func_name="planner_runtime")
        except Exception:
            info = None
        if isinstance(info, dict) and info.get("planner_python"):
            path = Path(info["planner_python"]).expanduser().absolute()
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
    try:
        import_module("openai_codex")
    except ImportError as error:
        raise RuntimeError(
            "Set TWIN_RUA_PLANNER_PYTHON to the policy interpreter or run bash policy/TwinRUA/install.sh"
        ) from error
    return sys.executable


def _ensure_fcl(python, planner_env):
    try:
        import_module("fcl")
        return
    except ImportError:
        pass
    probe = subprocess.run(
        [python, "-B", "-c",
         "import sys, pathlib, fcl\nprint(*sys.version_info[:2], pathlib.Path(fcl.__file__).parent.parent)"],
        env=planner_env, capture_output=True, text=True,
    )
    major_minor = f"{sys.version_info.major} {sys.version_info.minor} "
    if probe.returncode == 0 and probe.stdout.startswith(major_minor):
        site = probe.stdout.removeprefix(major_minor).strip()
        if site not in sys.path:
            sys.path.append(site)
        import_module("fcl")
        return
    raise RuntimeError("Install python-fcl in the RoboDojo evaluator Python")


class _EpisodeOwner(_OwnerThreadBackend):
    """Dispatch requests on the simulator thread and retain the first PhysX failure."""

    def __init__(self, adapter, task_env):
        super().__init__(adapter)
        self.physx_error = None
        self.physx_types = tuple(
            cls for name in PHYSX_ERRORS if isinstance(cls := getattr(task_env, "_" + name, None), type)
        )

    def _call(self, operation, *args, **kwargs):
        def on_owner():
            if self.physx_error is not None and operation not in (self.backend.finish, self.backend.close):
                raise self.physx_error
            try:
                return operation(*args, **kwargs)
            except BaseException as error:
                if type(error).__name__ in PHYSX_ERRORS or isinstance(error, self.physx_types):
                    self.physx_error = self.physx_error or error
                raise

        return super()._call(on_owner)


def _planner_env(cfg, episode_dir, seed, layout_sha256, instruction_sha256):
    env = {
        name: value for name, value in os.environ.items()
        if not any(part in name.upper() for part in ("KEY", "TOKEN", "SECRET"))
        and name not in ("PYTHONHOME", "PYTHONPATH", "TWIN_RUA_DEEPSEEK_FILES_STATE_DIR",
                         "TWIN_RUA_DEEPSEEK_FILES_BROKER_URL")
    }
    agent = episode_dir / "agent"
    home = episode_dir / "home"
    env.update(
        CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=RUNTIME,
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
        HOME=str(home), XDG_CACHE_HOME=str(home / ".cache"), XDG_CONFIG_HOME=str(home / ".config"),
        XDG_DATA_HOME=str(home / ".local/share"),
        TWIN_RUA_MAINTAINER_HOME=str(episode_dir / "maintainer-home"),
        TWIN_RUA_OFFICIAL_ONLY="1", TWIN_RUA_TWIN_AUDIT="1", TWIN_RUA_METRICS_ONLY="1",
        TWIN_RUA_INSTRUCTION_SHA256=instruction_sha256, TWIN_SEED=str(seed),
        TWIN_LAYOUT_SHA256=layout_sha256, RD_TWIN_ARCHIVE=str(agent / "tracking-archive"),
    )
    for name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        Path(env[name]).mkdir(parents=True, exist_ok=True)
    broker = os.environ.get("TWIN_RUA_DEEPSEEK_FILES_BROKER_URL") or cfg.get("files_broker_url")
    port = os.environ.get("TWIN_RUA_BROKER_PORT")
    if not broker and port:
        broker = f"http://127.0.0.1:{port}"
    if broker:
        env["TWIN_RUA_DEEPSEEK_FILES_BROKER_URL"] = broker
        env["TWIN_RUA_DEEPSEEK_FILES_STATE_DIR"] = str(agent / "operator-files")
    return env


def _planner_command(python, policy_dir, cfg, episode_dir, task, instruction, url):
    sam_url = os.environ.get("TWIN_RUA_SAM_URL") or cfg.get("sam3_url") or ""
    return [
        python, "-B", str(policy_dir / "supervised_planner.py"), "run",
        "--integration", "robodojo", "--task", task, "--run-id", episode_dir.name,
        "--instruction", instruction, "--env-url", url,
        "--perception", cfg.get("perception_mode", "twin"), "--codex-native-tools", "robot",
        "--sam3-url", sam_url,
        "--tool-profile", "direct", "--tool-return-mode", "immediate",
        "--no-include-extra-task-requirements", "--no-skill-writing",
        "--agent", cfg.get("agent_backend", "codex"), "--model", cfg.get("llm_model", "deepseek-flash"),
        "--reasoning-effort", cfg.get("reasoning_effort", "max"),
        "--provider-profile", cfg.get("provider_profile", "deepseek.chat_completions"),
        "--provider-url", cfg.get("provider_url", "https://api.deepseek.com"),
        "--context-policy", "identity", "--codex-web-search", "disabled",
        "--episode-timeout-s", str(cfg.get("episode_timeout_s", 10800)),
        "--agent-python", python, "--output-dir", str(episode_dir / "agent"),
        "--save-exchanges" if cfg.get("save_exchanges") else "--no-save-exchanges",
    ]


def _pump_episode(planner, owner, cfg):
    adapter = owner.backend
    last_progress = time.monotonic()
    wall_deadline = last_progress + float(cfg.get("episode_timeout_s", 10800))
    stall_limit = float(cfg.get("stall_limit_s", 1500))
    grace = float(cfg.get("trial_end_grace_s", 20))
    last_steps, end_deadline = adapter.steps, None
    while planner.poll() is None:
        owner.pump(timeout=0.1)
        if owner.physx_error is not None:
            break
        now = time.monotonic()
        steps = adapter.steps
        if steps > last_steps:
            last_steps, last_progress = steps, now
        if end_deadline is None and (adapter.sealed or adapter.ended):
            end_deadline = now + grace
        if end_deadline is not None and now >= end_deadline:
            break
        if now >= wall_deadline or (end_deadline is None and now - last_progress >= stall_limit):
            break


def _stop_planner(planner, owner):
    # Tool processes can outlive the planner.
    for signum, seconds in ((signal.SIGINT, 20), (signal.SIGTERM, 2), (signal.SIGKILL, 0)):
        if signum == signal.SIGINT and (planner.poll() is not None or owner.physx_error is not None):
            continue
        try:
            os.killpg(planner.pid, signum)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + seconds
        while planner.poll() is None and time.monotonic() < deadline:
            owner.pump(timeout=0.1)
            if owner.physx_error is not None:
                break
    planner.wait()


def _close_service(server, service, owner):
    def close():
        try:
            if server is not None:
                server.stop(timeout_s=None)
        finally:
            service.close()

    # Shutdown may wait for work on the Isaac thread.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-shutdown") as closer:
        closed = closer.submit(close)
        while not closed.done():
            owner.pump(timeout=0.05)
        closed.result()


def _prune_episode_scratch(episode_dir):
    for name in ("home", "maintainer-home", "work", "operator-files", "maintainer-files",
                 "agent/operator-files", "agent/maintainer-files", "env/images", "env/artifacts"):
        shutil.rmtree(episode_dir / name, ignore_errors=True)
    for session in (episode_dir / "agent").iterdir():
        if session.is_dir() and not session.is_symlink():
            for name in ("codex_responses", "exchanges", "images", "artifacts", "tool-receipts", "scratch"):
                shutil.rmtree(session / name, ignore_errors=True)


def _exit_on_setup_failure(task_env, error):
    if callable(getattr(task_env, "persist_resume_manifest", None)):
        print(f"[TwinRUA] Setup failure: {type(error).__name__}: {error}", file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def eval_one_episode(task_env, model_client=None, *, policy_dir=POLICY_DIR, deploy_cfg):
    """Serve one already-reset layout, retaining EvalEnv for the next layout."""
    os.environ.update(RUNTIME_SWITCHES)
    try:
        python = _resolve_planner_python(deploy_cfg, model_client)
        key = _resolve_api_key()
    except Exception as error:
        _exit_on_setup_failure(task_env, error)
        raise
    task = str(getattr(task_env, "task_name", "") or deploy_cfg.get("task_name") or "robodojo_episode")
    root = Path(deploy_cfg.get("output_root") or "runs/TwinRUA").expanduser()
    if not root.is_absolute():
        root = policy_dir.parents[1] / root
    episode_dir = root / ("twin-rua-" + secrets.token_hex(12))
    episode_dir.mkdir(mode=0o700, parents=True)
    env_dir = episode_dir / "env"
    for directory in (env_dir, episode_dir / "agent", episode_dir / "work"):
        directory.mkdir()
    layout, layout_sha256, seed = _layout_for(task_env, env_dir, task)
    obs = task_env.obs_manager
    short, detailed = str(obs.instruction[0]), str(obs.detailed_instruction[0])
    combined = f"{short}\n\n{detailed}"
    digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    (env_dir / "native-instruction.json").write_text(
        json.dumps({"short": short, "detailed": detailed, "sha256": digest}, ensure_ascii=False), encoding="utf-8"
    )
    planner_env = _planner_env(deploy_cfg, episode_dir, seed, layout_sha256, digest)
    try:
        _ensure_fcl(python, planner_env)
    except Exception as error:
        shutil.rmtree(episode_dir, ignore_errors=True)
        _exit_on_setup_failure(task_env, error)
        raise
    adapter = _AttachedAdapter(
        _EvalView(task_env), env_dir, layout, layout_sha256, episode_id=episode_dir.name, native_call=_EvalView.call,
        depth_enabled=False, calibration_enabled=True, ik_joint_delta_guard=True,
    )
    owner = _EpisodeOwner(adapter, task_env)
    service = server = None
    try:
        initial = adapter.start(reset=False)
        info = EpisodeInfo(
            episode_id=episode_dir.name, task=task, environment=owner.description,
            integration="robodojo", capabilities=["motion", "capture", "joint_prefix", "preview"],
            metadata={"task_id": task, "seed": seed, "layout": str(layout), "layout_sha256": layout_sha256,
                      "instruction_sha256": digest, "instruction": initial.metadata["instruction"],
                      "skill_namespace": "robodojo"},
        )
        service = EnvironmentService(owner, info, ArtifactStore(env_dir))
        service.initialize()
        server = HttpServer(create_app(build_router(service)), host="127.0.0.1", port=0)
        url = server.start_background()
        planner_env["TWIN_RUA_ENV_URL"] = url
        command = _planner_command(python, policy_dir, deploy_cfg, episode_dir, task, combined, url)
        with (episode_dir / "agent.log").open("wb") as log:
            planner = subprocess.Popen(
                command, cwd=episode_dir / "work", env=planner_env, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=log, start_new_session=True,
            )
            try:
                with planner.stdin as pipe:
                    pipe.write(key.encode("utf-8"))
                _pump_episode(planner, owner, deploy_cfg)
            finally:
                _stop_planner(planner, owner)
        if planner.returncode:
            print(f"[TwinRUA] Planner exited with status {planner.returncode}. See {episode_dir / 'agent.log'}",
                  file=sys.stderr, flush=True)
    finally:
        try:
            if service is None:
                adapter.close()
            else:
                _close_service(server, service, owner)
        finally:
            if deploy_cfg.get("prune_episode_scratch", True):
                _prune_episode_scratch(episode_dir)
            if owner.physx_error is not None:
                raise owner.physx_error
    return adapter.outcome()
