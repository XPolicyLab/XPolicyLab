"""Policy-side X5 runtime and per-episode planner supervision."""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent
RUNTIME = str(POLICY_DIR / "runtime")
if RUNTIME not in sys.path:
    sys.path.insert(0, RUNTIME)

from twin_rua.artifacts.store import ArtifactStore
from twin_rua.integrations.robodojo.environment.adapter import Adapter
from twin_rua.integrations.robodojo.environment.geometry import X5Geometry
from twin_rua.integrations.robodojo.environment.ik.curobo import gpu_solver
from twin_rua.integrations.robodojo.environment.ik.worker import GPUWorker
from twin_rua.integrations.robodojo.environment.server import EpisodeBridge
from twin_rua.services.environment.contracts import EpisodeInfo
from twin_rua.services.environment.routes import build_router
from twin_rua.services.environment.service import EnvironmentService
from twin_rua.services.hosting import HttpServer, create_app

from .tools.download_assets import WORKSPACE_ROOT, resolve_assets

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
    "RD_POST_RELEASE_LIFT_GUARD": "1", "RD_LIVELOCK_GUARD": "1", "RD_THIN_GRASP_CRITIC": "1",
}
RUNTIME_SWITCHES = {
    "TWIN_RUA_GUARD_LOG": "1",
    "RD_SETTLE_MODE": "all", "RD_TWIN_RECOVERY": "on", "RD_TWIN_EFFECTS": "on",
    "RD_TWIN_GEOMETRY": "on", **SWITCHES,
}


_planner_pids = set()


@atexit.register
def _kill_planners():
    for pid in _planner_pids.copy():
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _exit_on_term(signum, frame):
    # The evaluation launcher uses SIGTERM, which normally skips atexit.
    raise SystemExit(128 + signum)


def _worker_interpreters():
    root = Path(os.environ.get("ROBODOJO_ROOT") or WORKSPACE_ROOT).expanduser()
    yield root / ".venv/bin/python"
    roots = []
    if conda := os.environ.get("CONDA_EXE"):
        roots.append(Path(conda).expanduser().parent.parent)
    roots.extend(Path.home() / name for name in ("miniconda3", "miniforge3", "mambaforge", "anaconda3"))
    roots.append(Path("/opt/conda"))
    envs = [path / "envs" for path in dict.fromkeys(roots)]
    for directory in envs:
        for name in ("RoboDojo", "robodojo"):
            yield directory / name / "bin/python"
    for directory in envs:
        for path in sorted(directory.glob("*/bin/python")):
            if path.parent.parent.name not in ("RoboDojo", "robodojo"):
                yield path


def load_runtime(cfg):
    os.environ.update(RUNTIME_SWITCHES)
    if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, _exit_on_term)
    assets = resolve_assets()
    python = os.environ.get("TWIN_RUA_CUROBO_PYTHON") or cfg.get("curobo_python")
    try:
        if python:
            solver = GPUWorker(python, assets)
        else:
            try:
                solver = gpu_solver(assets)
            except Exception:
                for path in _worker_interpreters():
                    if path.is_file() and os.access(path, os.X_OK):
                        try:
                            solver = GPUWorker(str(path), assets)
                        except Exception:
                            continue
                        break
                else:
                    raise
    except Exception as error:
        raise RuntimeError(
            "TwinRUA simulation requires GPU cuRobo v2 InverseKinematics. "
            f"Check CUDA and the policy interpreter or set TWIN_RUA_CUROBO_PYTHON. {error}"
        ) from error
    return X5Geometry(assets), solver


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


def _resolve_planner_python(cfg):
    candidate = os.environ.get("TWIN_RUA_PLANNER_PYTHON") or cfg.get("planner_python")
    if candidate:
        path = Path(candidate).expanduser().absolute()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise RuntimeError(f"TWIN_RUA_PLANNER_PYTHON is not executable: {path}")
        return str(path)
    return sys.executable


def _planner_env(cfg, episode_dir, instruction_sha256):
    env = {
        name: value for name, value in os.environ.items()
        if not any(part in name.upper() for part in ("KEY", "TOKEN", "SECRET"))
        and name not in ("PYTHONHOME", "PYTHONPATH", "TWIN_RUA_DEEPSEEK_FILES_STATE_DIR",
                         "TWIN_RUA_DEEPSEEK_FILES_BROKER_URL", "TASK_NAME", "ROBODOJO_TASK",
                         "SEED", "EVAL_SEED", "TWIN_RUA_SKILLS_DIR", "TWIN_RUA_HARNESS", "MIBOT_RUA_HARNESS")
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
        TWIN_RUA_INSTRUCTION_SHA256=instruction_sha256, RD_TWIN_ARCHIVE=str(agent / "tracking-archive"),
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


def _check_sam3(cfg):
    sam_url = str(os.environ.get("TWIN_RUA_SAM_URL") or cfg.get("sam3_url") or "").strip()
    if cfg.get("perception_mode", "twin") == "twin":
        if not sam_url:
            raise RuntimeError("TwinRUA perception_mode='twin' requires TWIN_RUA_SAM_URL or sam3_url in deploy.yml")
        try:
            with urllib.request.urlopen(sam_url, timeout=3.0):
                pass
        except urllib.error.HTTPError as response:
            # A POST-only service can reject GET even when it is listening.
            response.close()
        except (OSError, ValueError) as error:
            raise RuntimeError(f"TwinRUA cannot reach SAM3 service at {sam_url}: {error}") from error
    return sam_url


def _planner_command(python, cfg, episode_dir, instruction, url, sam_url):
    return [
        python, "-B", str(POLICY_DIR / "supervised_planner.py"), "run",
        "--integration", "robodojo", "--run-id", episode_dir.name,
        f"--instruction={instruction}", "--env-url", url,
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


def _wait_for_planner(planner, bridge, cfg):
    progress = time.monotonic()
    deadline = progress + float(cfg.get("episode_timeout_s", 10800))
    stall_limit = float(cfg.get("stall_limit_s", 1500))
    grace = float(cfg.get("trial_end_grace_s", 20))
    last_steps, finish_deadline = 0, None
    while planner.poll() is None:
        with bridge.condition:
            now = time.monotonic()
            if bridge.steps != last_steps:
                last_steps, progress = bridge.steps, now
            if bridge.ended:
                finish_deadline = min(finish_deadline or deadline, now + min(grace, 0.5))
            elif (bridge.sealed or bridge.finish_requested) and finish_deadline is None:
                finish_deadline = now + grace
            if now >= deadline:
                return "episode timeout exceeded"
            if finish_deadline is not None:
                if now >= finish_deadline:
                    return None
            elif now >= progress + stall_limit:
                return "episode stalled without step progress"
            bridge.condition.wait(.1)
    return None


def _stop_planner(planner):
    for signum, seconds in ((signal.SIGINT, 2), (signal.SIGTERM, 2), (signal.SIGKILL, 0)):
        try:
            os.killpg(planner.pid, signum)
        except ProcessLookupError:
            break
        try:
            planner.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            continue
    planner.wait(timeout=5.0)
    _planner_pids.discard(planner.pid)


def _prune_episode_scratch(episode_dir):
    for name in ("home", "maintainer-home", "work", "operator-files", "maintainer-files",
                 "agent/operator-files", "agent/maintainer-files", "env/images", "env/artifacts"):
        shutil.rmtree(episode_dir / name, ignore_errors=True)
    for session in (episode_dir / "agent").iterdir():
        if session.is_dir() and not session.is_symlink():
            for name in ("codex_responses", "exchanges", "images", "artifacts", "tool-receipts", "scratch"):
                shutil.rmtree(session / name, ignore_errors=True)


def supervise(bridge, cfg, robot, solver):
    try:
        _run_episode(bridge, cfg, robot, solver)
    except Exception as error:
        bridge.seal(error)


def _run_episode(bridge, cfg, robot, solver):
    sam_url = _check_sam3(cfg)
    python = _resolve_planner_python(cfg)
    key = _resolve_api_key()
    root = Path(cfg.get("output_root") or "runs/TwinRUA").expanduser()
    if not root.is_absolute():
        root = POLICY_DIR.parents[1] / root
    episode_dir = root / ("twin-rua-" + secrets.token_hex(12))
    episode_dir.mkdir(mode=0o700, parents=True)
    env_dir = episode_dir / "env"
    for directory in (env_dir, episode_dir / "agent", episode_dir / "work"):
        directory.mkdir()
    short, detailed = bridge.obs["instruction"], bridge.obs["detailed_instruction"]
    combined = f"{short}\n\n{detailed}" if detailed and detailed != short else short
    digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    service = server = None
    try:
        (env_dir / "native-instruction.json").write_text(
            json.dumps({"short": short, "detailed": detailed, "sha256": digest}, ensure_ascii=False),
            encoding="utf-8",
        )
        planner_env = _planner_env(cfg, episode_dir, digest)
        adapter = Adapter(bridge, env_dir, robot, solver, episode_id=episode_dir.name)
        adapter.start()
        info = EpisodeInfo(
            episode_id=episode_dir.name, task="robodojo_episode", environment=adapter.description,
            integration="robodojo", capabilities=["motion", "capture", "joint_prefix", "preview"],
            metadata={"instruction_sha256": digest, "instruction": short, "skill_namespace": "robodojo"},
        )
        service = EnvironmentService(adapter, info, ArtifactStore(env_dir))
        service.initialize()
        if bridge.ended:
            bridge.seal()
            return
        server = HttpServer(create_app(build_router(service)), host="127.0.0.1", port=0)
        url = server.start_background()
        planner_env["TWIN_RUA_ENV_URL"] = url
        command = _planner_command(python, cfg, episode_dir, combined, url, sam_url)
        with (episode_dir / "agent.log").open("wb") as log:
            planner = subprocess.Popen(
                command, cwd=episode_dir / "work", env=planner_env, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=log, start_new_session=True,
            )
            _planner_pids.add(planner.pid)
            try:
                with planner.stdin as pipe:
                    pipe.write(key.encode("utf-8"))
                wait_error = _wait_for_planner(planner, bridge, cfg)
            finally:
                _stop_planner(planner)
        if not bridge.ended and getattr(service, "_lifecycle", None) != "finished":
            reason = wait_error or f"planner exited with status {planner.returncode} without finish"
            raise RuntimeError(f"TwinRUA {reason}. See {episode_dir / 'agent.log'}")
    except Exception as error:
        # Unblock in-flight motion before service.close() takes the motion lock and calls finish.
        bridge.seal(error)
    else:
        bridge.seal()
    finally:
        try:
            if server is not None:
                server.stop(timeout_s=5.0)
        finally:
            if service is not None:
                service.close()
            if cfg.get("prune_episode_scratch", True):
                _prune_episode_scratch(episode_dir)
