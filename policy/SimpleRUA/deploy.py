"""Official RoboDojo XPolicyLab client-side adapter for SimpleRUA (HITSZ PHANES Lab).

Drop this directory into `RoboDojo/XPolicyLab/policy/SimpleRUA/` (or symlink it)
and run via RoboDojo's native XPolicyLab evaluation pipeline.

Exposes the two official RoboDojo XPolicyLab entrypoints:
  - `eval_one_episode(TASK_ENV, model_client)`
  - `eval_one_episode_batch(TASK_ENV, model_client)`

Architecture inside `eval_one_episode`:
  1. Loads frozen configuration from `deploy.yml` (zero cross-episode state).
  2. Wraps the RoboDojo-provided `TASK_ENV` directly with GT-free `EpisodeAPI`
     and ARI v2 guardrails (strictly preserving simulator main-thread affinity).
  3. Starts an ephemeral localhost MCP server (`create_server`) on a free port
     and runs `run_pure_api_episode` in a worker thread while the main thread
     services `inbox`/`outbox` commands on `TASK_ENV`.
  4. Persists complete `api-raw-qa.jsonl` (`raw_api_qa.v1`, no secrets),
     `messages.json`, `actions.jsonl`, and `commands.jsonl`.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable

import yaml

import ari
from ari.adapters.robodojo.ari_guardrails import (
    enable_ari_guard,
    ensure_robot_joint_limits,
    execute_ari_delta,
    execute_ari_joint_hold,
    measure_gripper_proprioception,
)
from ari.adapters.robodojo.ari_primitives import (
    check_ari_reach,
    execute_ari_pick,
    execute_ari_place,
    sync_guard_to_arms,
)
from ari.adapters.robodojo.episode_api import EpisodeAPI, write_json
from ari.adapters.robodojo.rag_execution import execute_chunk
from ari.adapters.robodojo.rag_tasks import (
    GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT,
    get_official_detail_description,
    public_task_instruction,
)
from ari.runner.pure_api_runner import run_pure_api_episode

DEPLOY_YML_PATH = Path(__file__).resolve().parent / "deploy.yml"


def load_deploy_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or DEPLOY_YML_PATH
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {cfg_path}")
    return data


def _pick_free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_kit_injected_pythonpath(entry: str) -> bool:
    """Detect IsaacSim / Omniverse Kit extension paths that can shadow MCP/ASGI packages."""
    norm = entry.replace("\\", "/").lower()
    return any(
        marker in norm
        for marker in ("/extscache/", "/isaacsim/exts/", "/kit/exts/", "/omni/kit/", "isaacsim_extscache")
    )


def _build_mcp_subprocess_env(api_key_env: str | None = None) -> dict[str, str]:
    """Build a clean subprocess environment for the MCP server isolated from Kit & API secrets."""
    env = dict(os.environ)
    for secret_key in ("OPENAI_API_KEY", "SPACETIMEAI_API_KEY", "SPACETIME_API_KEY"):
        env.pop(secret_key, None)
    if api_key_env:
        env.pop(str(api_key_env), None)

    ari_root = str(Path(ari.__file__).resolve().parent.parent)
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and not _is_kit_injected_pythonpath(p)]
    if ari_root not in existing:
        existing.insert(0, ari_root)
    env["PYTHONPATH"] = os.pathsep.join(existing)
    return env


def _start_mcp_server(
    *,
    ws_dir: Path,
    ep_dir: Path,
    task_name: str,
    port: int,
    guardrails: str,
    obs_reuse: str,
    require_plan: str,
    api_key_env: str | None = None,
) -> tuple[Callable[[], bool], Callable[[], None]]:
    """Start the local MCP server, defaulting to an isolated subprocess immune to IsaacSim Kit imports."""
    mode = str(os.environ.get("RUI_MCP_MODE", "subprocess")).strip().lower()
    if mode == "inprocess":
        import uvicorn
        from ari.adapters.robodojo.ari_mcp import RoboDojoARIConfig
        from ari.adapters.robodojo.mcp.server import build_streamable_http_app, create_server
        from ari.adapters.robodojo.mcp.session import EpisodeMemory

        ari_cfg = RoboDojoARIConfig.from_flags(
            ari_mode="ari_v2",
            require_plan=require_plan,
            guardrails=guardrails,
            obs_reuse=obs_reuse,
            no_rag=True,
        )
        memory = EpisodeMemory(
            bank=None,
            data=None,
            workspace=ws_dir,
            output=ep_dir,
            task=task_name,
            no_rag=True,
            controller="delta",
        )
        mcp_server = create_server(memory, ari_config=ari_cfg)
        uv_config = uvicorn.Config(
            build_streamable_http_app(mcp_server, json_response=True),
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
        uv_server = uvicorn.Server(uv_config)
        mcp_thread = threading.Thread(target=uv_server.run, daemon=True)
        mcp_thread.start()

        def _stop_inprocess() -> None:
            uv_server.should_exit = True
            mcp_thread.join(timeout=5.0)

        return mcp_thread.is_alive, _stop_inprocess

    mcp_python = os.environ.get("RUI_MCP_PYTHON", "").strip() or sys.executable
    cmd = [
        mcp_python,
        "-u",
        "-m",
        "ari.adapters.robodojo.mcp.server",
        "--workspace",
        str(ws_dir),
        "--output",
        str(ep_dir),
        "--port",
        str(port),
        "--controller",
        "delta",
        "--task",
        task_name,
        "--ari-mode",
        "ari_v2",
        "--guardrails",
        guardrails,
        "--obs-reuse",
        obs_reuse,
        "--require-plan",
        require_plan,
    ]
    log_path = ep_dir / "mcp-server.log"
    log_handle = log_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            env=_build_mcp_subprocess_env(api_key_env),
            cwd=str(ws_dir),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    except BaseException:
        log_handle.close()
        raise

    def _stop_subprocess() -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
        finally:
            log_handle.close()

    return (lambda: proc.poll() is None), _stop_subprocess


def _resolve_task_name(task_env: Any) -> str:
    for attr in ("task_name", "name"):
        val = getattr(task_env, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    cfg = getattr(task_env, "config", None)
    if cfg is not None:
        ev = getattr(cfg, "eval_cfg", None)
        if ev is not None and getattr(ev, "task_name", None):
            return str(ev.task_name)
    return "unknown_task"


def _extract_live_detailed_description(task_env: Any, raw_obs: Any) -> str | None:
    """Extract ONLY verbatim official detailed_instruction (never short/supplementary text)."""
    if isinstance(raw_obs, dict):
        extra = raw_obs.get("extra_info")
        if isinstance(extra, dict):
            for key in ("detailed_instruction", "detail_description"):
                val = extra.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    fn = getattr(task_env, "get_detailed_instruction", None)
    if callable(fn):
        try:
            val = fn()
        except Exception:
            val = None
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _resolve_official_prompt(task_env: Any, raw_obs: Any, task_name: str) -> str:
    """Resolve strictly RoboDojo's verbatim official Detail Description (Agent Track §1).

    Prefer live `obs["extra_info"]["detailed_instruction"]` from RoboDojo (`fbfbbcb+`),
    falling back to the verbatim cached official description in `official_descriptions.json`.
    Never prepend or mix supplementary task text outside the official Detail Description.
    """
    detailed = _extract_live_detailed_description(task_env, raw_obs)
    if detailed:
        return detailed
    variant = "random" if task_name.endswith("_random") else "standard"
    base_task = task_name.removesuffix("_random")
    return get_official_detail_description(base_task, variant)


class _XPolicyLabAPI(EpisodeAPI):
    """Live EpisodeAPI wrapper aligned with ari_sim.py (public obs instruction + action_state + gripper)."""

    def observe(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = super().observe(*args, **kwargs)
        if isinstance(result, dict) and "task_instruction" not in result:
            try:
                result["task_instruction"] = public_task_instruction(self._env.get_obs())
            except ValueError:
                pass
        return result

    def state(self) -> dict[str, Any]:
        value = super().state()
        obs = self.observe()
        if "task_instruction" in obs:
            value["task_instruction"] = obs["task_instruction"]
        value["action_state"] = {}
        for side, arm in self.arms.items():
            value["action_state"][f"{side}_ee_pose"] = self.geometry.matrix_to_pose(arm.ee())
            value["action_state"][f"{side}_ee_joint_state"] = [arm.gripper_target]
        grip_info, grip_warnings = measure_gripper_proprioception(self)
        if grip_info:
            value["gripper_proprioception"] = grip_info
            for side, info in grip_info.items():
                if side in value and isinstance(value[side], dict):
                    value[side]["measured_gripper_width_m"] = info.get("measured_width_m")
                    value[side]["gripper_opening_norm"] = info.get("opening_norm")
                    value[side]["gripper_status"] = info.get("status")
                    value[side]["closed_empty"] = info.get("closed_empty")
                    value[side]["holding_proxy"] = info.get("holding_proxy")
        if grip_warnings:
            value["gripper_warnings"] = grip_warnings
        return value


def _dispatch_request(api: Any, request: dict[str, Any], guardrails: str) -> tuple[dict[str, Any], int]:
    if request.get("abort"):
        raise RuntimeError("Policy runner aborted; episode incomplete")
    if request.get("finish") == "agent_exit":
        api.stop("agent_exit")
        return dict(episode_over=True, step=api.step, reason="agent_exit"), 0
    if "check_reach" in request:
        return check_ari_reach(api, request["check_reach"]), 0
    if "pick_and_verify" in request:
        return execute_ari_pick(api, request["pick_and_verify"]), 0
    if "place_and_release" in request:
        return execute_ari_place(api, request["place_and_release"]), 0
    if "joint_hold" in request:
        return execute_ari_joint_hold(api, request["joint_hold"], max_steps=48), 0
    if "actions" in request:
        req_guard = str(request.get("guardrails", guardrails))
        return execute_ari_delta(api, request["actions"], guardrails=req_guard, max_rows=48), 0
    if "chunk" in request:
        res = execute_chunk(api, request["chunk"])
        sync_guard_to_arms(api)
        return res, 0
    raise ValueError(f"Unsupported inbox request keys: {sorted(request.keys())}")


def _as_on_off(value: Any, default: str) -> str:
    if value is None:
        return default
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value).strip().lower()


def _is_native_physx_recovery_error(exc: BaseException) -> bool:
    """Native RoboDojo PhysX exceptions must propagate unmodified to eval_client/main.py."""
    return type(exc).__name__ in {"PhysXBrokenError", "PhysXFatalError"}


def _fail_unfinished_environment(task_env: Any) -> None:
    """Fail closed even if construction or the native termination query failed."""
    try:
        if task_env.is_episode_end():
            return  # Preserve an outcome already finalized by the native evaluator.
    except Exception:
        pass
    task_env.success[0] = False
    try:
        task_env.is_episode_end()
    except Exception:
        pass
    finally:
        task_env.end_flag[0] = True


def _append_command(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _validate_debug_action(action: Any, obs: Any) -> None:
    """Validate debug smoke action is a non-empty dict of finite numeric vectors matching state dims."""
    if not isinstance(action, dict) or len(action) == 0:
        raise RuntimeError(f"Debug smoke action must be a non-empty dict, got {action!r}")
    state = obs.get("state") if isinstance(obs, dict) else None
    for key, val in action.items():
        if not isinstance(key, str) or not key:
            raise RuntimeError(f"Debug smoke action key must be a non-empty str, got {key!r}")
        seq = val.tolist() if hasattr(val, "tolist") else val
        if not isinstance(seq, (list, tuple)) or len(seq) == 0:
            raise RuntimeError(f"Debug smoke action[{key!r}] must be a non-empty numeric sequence, got {val!r}")
        for elem in seq:
            if isinstance(elem, bool) or not isinstance(elem, (int, float)) or not math.isfinite(float(elem)):
                raise RuntimeError(f"Debug smoke action[{key!r}] contains non-finite/non-numeric value: {elem!r}")
        if isinstance(state, dict) and key in state:
            ref = state[key].tolist() if hasattr(state[key], "tolist") else state[key]
            if isinstance(ref, (list, tuple)) and len(seq) != len(ref):
                raise RuntimeError(
                    f"Debug smoke action[{key!r}] dimension mismatch: got {len(seq)}, expected {len(ref)}"
                )


def _run_debug_smoke_episode(TASK_ENV: Any, model_client: Any) -> dict[str, Any]:
    """Fail-closed XPolicyLab WebSocket smoke path for EVAL_ENV_TYPE=debug (TestEnv)."""
    if model_client is None:
        raise RuntimeError("Debug smoke mode requires a connected XPolicyLab model_client")
    model_client.call(func_name="reset")
    max_steps = int(getattr(TASK_ENV, "episode_step_limit", 1000) or 1000) + 10
    steps = 0
    while not TASK_ENV.is_episode_end():
        if steps >= max_steps:
            raise RuntimeError(f"Debug smoke episode exceeded max_steps={max_steps} without ending")
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        if not isinstance(actions, (list, tuple)) or len(actions) == 0:
            raise RuntimeError(f"Debug smoke policy server returned empty or invalid action chunk: {actions!r}")
        for action in actions:
            _validate_debug_action(action, obs)
            TASK_ENV.take_action(action)
            steps += 1
            if TASK_ENV.is_episode_end():
                break
            if steps >= max_steps:
                raise RuntimeError(f"Debug smoke episode exceeded max_steps={max_steps} without ending")
    if not TASK_ENV.is_episode_end():
        raise RuntimeError("Debug smoke loop exited before TASK_ENV.is_episode_end() became True")
    return {"mode": "debug", "steps": steps, "error": None}


def eval_one_episode(TASK_ENV: Any, model_client: Any, *, deploy_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run an episode; configuration and filesystem failures also fail closed."""
    if str(os.environ.get("EVAL_ENV_TYPE") or "").strip().lower() == "debug" and not hasattr(TASK_ENV, "robot_manager"):
        return _run_debug_smoke_episode(TASK_ENV, model_client)
    try:
        return _eval_one_episode(TASK_ENV, model_client, deploy_cfg=deploy_cfg)
    except BaseException as exc:
        if not _is_native_physx_recovery_error(exc):
            _fail_unfinished_environment(TASK_ENV)
        raise


def _eval_one_episode(TASK_ENV: Any, model_client: Any, *, deploy_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    del model_client  # Client-side pure-API VLM agent; no VLA server calls.
    cfg = load_deploy_config() if deploy_cfg is None else dict(deploy_cfg)
    task_name = _resolve_task_name(TASK_ENV)
    guardrails = str(cfg.get("guardrails", "v2"))
    obs_reuse = _as_on_off(cfg.get("obs_reuse"), "on")
    require_plan = _as_on_off(cfg.get("require_plan"), "off")
    model = str(os.environ.get("RUI_MODEL") or cfg.get("model", "gpt-6.3-astra"))
    effort = str(os.environ.get("RUI_EFFORT") or cfg.get("reasoning_effort", "xhigh"))
    max_turns = int(cfg.get("max_turns", 200))
    max_wall_seconds = float(cfg.get("max_wall_seconds", 7200.0))
    request_timeout = float(os.environ.get("RUI_REQUEST_TIMEOUT") or cfg.get("request_timeout", 300.0))
    max_retries = int(os.environ.get("RUI_MAX_RETRIES") or cfg.get("max_retries", 8))
    max_images = int(cfg.get("max_images_in_context", 6))
    prune_trigger = int(cfg.get("image_prune_trigger", 18))
    api_key_env = cfg.get("api_key_env")
    api_base_url_env = cfg.get("api_base_url_env")
    base_url = os.environ.get(str(api_base_url_env), "").strip() if api_base_url_env else None
    if not base_url:
        base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None

    res_root = Path(os.environ.get("RUI_RESULT_DIR") or cfg.get("result_dir", "./results/simplerua")).resolve()
    ep_dir = res_root / f"{task_name}_{time.time_ns()}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = Path(tempfile.mkdtemp(prefix="rui_xpl_ws_"))
    (ws_dir / "obs").mkdir(parents=True, exist_ok=True)
    (ws_dir / "inbox").mkdir(parents=True, exist_ok=True)
    (ws_dir / "outbox").mkdir(parents=True, exist_ok=True)

    api: Any = None
    detail_source = "unresolved"
    commands_log_path = ep_dir / "commands.jsonl"
    stop_mcp: Callable[[], None] | None = None
    agent_thread: threading.Thread | None = None
    agent_holder: dict[str, Any] = {}
    agent_done = threading.Event()
    timed_out = False
    init_failed = False
    physx_recovery_exc = False

    try:
        ensure_robot_joint_limits(TASK_ENV)
        api = _XPolicyLabAPI(TASK_ENV, ep_dir)
        commands_log_path.touch(exist_ok=True)
        if guardrails != "off":
            enable_ari_guard(api, ep_dir, guardrails=guardrails)

        raw_obs = TASK_ENV.get_obs()
        detail_desc = _resolve_official_prompt(TASK_ENV, raw_obs, task_name)
        # Record which text the model actually received: the evaluator's live
        # `detailed_instruction`, or the cached documentation page used only when the
        # installed RoboDojo predates that field. The two differ in wording.
        detail_source = (
            "live_detailed_instruction"
            if _extract_live_detailed_description(TASK_ENV, raw_obs)
            else "cached_official_descriptions_json"
        )
        if detail_source != "live_detailed_instruction":
            if bool(cfg.get("require_live_detail_description", True)):
                # Agent Track: the only task-conditioned text is the Detail Description the
                # evaluator supplies. The cached documentation page carries extra sections,
                # so a scored run must not silently fall back to it.
                raise RuntimeError(
                    "RoboDojo supplied no live detailed_instruction for this episode; refusing "
                    "to fall back to the cached documentation page. Update RoboDojo, or set "
                    "require_live_detail_description: false for non-official debugging."
                )
            print(
                "[RUI][WARN] RoboDojo supplied no live detailed_instruction; using cached "
                "official_descriptions.json (non-official debugging only).",
                file=sys.stderr, flush=True,
            )
        (ep_dir / "prompt_system.txt").write_text(GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT + "\n", encoding="utf-8")
        (ep_dir / "prompt_detail_description.txt").write_text(detail_desc + "\n", encoding="utf-8")

        # Publish initial observation snapshot before MCP server / agent start
        api.save_observation(ep_dir / "obs")
        api.save_observation(ws_dir / "obs")
        api.save_observation(ep_dir / "observations/000_initial")

        port = _pick_free_port()
        mcp_alive, stop_mcp = _start_mcp_server(
            ws_dir=ws_dir,
            ep_dir=ep_dir,
            task_name=task_name,
            port=port,
            guardrails=guardrails,
            obs_reuse=obs_reuse,
            require_plan=require_plan,
            api_key_env=str(api_key_env) if api_key_env else None,
        )

        # Wait for localhost MCP listener (fail fast if subprocess exited)
        t_wait = time.monotonic()
        while time.monotonic() - t_wait < 30.0:
            if not mcp_alive():
                log_tail = ""
                log_file = ep_dir / "mcp-server.log"
                if log_file.is_file():
                    log_tail = log_file.read_text(encoding="utf-8", errors="replace")[-1000:].strip()
                raise RuntimeError(f"Local MCP server exited before ready. {log_tail}".strip())
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError("Local MCP listener did not become ready")

        def _run_agent() -> None:
            try:
                agent_holder["summary"] = run_pure_api_episode(
                    mcp_url=f"http://127.0.0.1:{port}/mcp",
                    prompt=f"## Official Task Description\n{detail_desc}\n",
                    system_prompt=GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT,
                    output_dir=ep_dir,
                    model=model,
                    reasoning_effort=effort,
                    max_turns=max_turns,
                    max_wall_seconds=max_wall_seconds,
                    request_timeout=request_timeout,
                    max_retries=max_retries,
                    max_images_in_context=max_images,
                    image_prune_trigger=prune_trigger,
                    base_url=base_url,
                    api_key_env=str(api_key_env) if api_key_env else None,
                )
            except Exception as exc:
                agent_holder["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            finally:
                agent_done.set()

        agent_thread = threading.Thread(target=_run_agent, daemon=True)
        agent_thread.start()

        # Main thread services simulator commands (preserving GPU/EGL thread affinity)
        ep_start = time.monotonic()
        cmd_counter = 0
        while not api.over and not agent_done.is_set():
            if time.monotonic() - ep_start > max_wall_seconds + 60.0:
                timed_out = True
                agent_holder.setdefault("error", "TimeoutError: Episode wall-clock budget exceeded")
                break
            requests = sorted((ws_dir / "inbox").glob("*.json"))
            if not requests:
                time.sleep(0.02)
                continue
            path = requests[0]
            try:
                request = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                time.sleep(0.02)
                continue
            if not isinstance(request, dict):
                raise ValueError("Inbox request must be a JSON object")
            cmd_counter += 1
            step_before = api.step
            t_cmd = time.monotonic()
            # Write ahead of deletion and physics: a crash can leave an unfinished
            # request event, but cannot silently erase an executed command.
            _append_command(commands_log_path, {
                "event": "request", "cmd": cmd_counter,
                "request": request, "step_before": step_before,
            })
            path.unlink()
            obs_error: str | None = None
            snapshot = ep_dir / "obs"
            try:
                result, code = _dispatch_request(api, request, guardrails)
            except Exception as exc:
                if _is_native_physx_recovery_error(exc):
                    physx_recovery_exc = True
                    raise
                result, code = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 1
            is_zero_step_query = "check_reach" in request
            if not is_zero_step_query:
                try:
                    api.save_observation(ep_dir / "obs")
                    api.save_observation(ws_dir / "obs")
                    snapshot = ep_dir / f"observations/{cmd_counter:03d}_step{api.step:03d}"
                    api.save_observation(snapshot)
                except Exception as exc:
                    if _is_native_physx_recovery_error(exc):
                        physx_recovery_exc = True
                        raise
                    obs_error = f"{type(exc).__name__}: {exc}"
                    if code == 0:
                        code = 1
                    if isinstance(result, dict):
                        result = {**result, "obs_error": obs_error}
            record = {
                "exit_code": code,
                "result": result,
                "step_before": step_before,
                "step_after": api.step,
                "wall_seconds": time.monotonic() - t_cmd,
                "observation": None if obs_error else str(snapshot),
            }
            if obs_error is not None:
                record["obs_error"] = obs_error
            _append_command(commands_log_path, {
                "event": "result", "cmd": cmd_counter, "request": request, **record,
            })
            write_json(ws_dir / "outbox" / path.name, record)
            if obs_error is not None:
                agent_holder.setdefault("error", f"ObservationError: {obs_error}")
                break
    except BaseException as exc:
        if _is_native_physx_recovery_error(exc):
            physx_recovery_exc = True
        else:
            init_failed = True
        raise
    finally:
        # Native RoboDojo EvalEnv initializes `success=[True], end_flag=[False]`.
        # Any early exit before native simulator termination (init exception,
        # assistant stop, API error, or timeout) MUST finalize through
        # `api.stop(reason)` so unsolved episodes cannot be scored as false successes.
        # Native PhysX recovery errors propagate unmodified to eval_client/main.py.
        try:
            if api is not None:
                try:
                    if not physx_recovery_exc and not api.over:
                        stop_reason = ("init_error" if init_failed else "timeout" if timed_out
                                       else "error" if agent_holder.get("error") else "agent_exit")
                        api.stop(stop_reason)
                finally:
                    api.close()
        finally:
            try:
                if stop_mcp is not None:
                    stop_mcp()
            finally:
                try:
                    if agent_thread is not None:
                        agent_thread.join(timeout=30.0)
                finally:
                    shutil.rmtree(ws_dir, ignore_errors=True)

    native_eval_cfg = getattr(TASK_ENV, "deploy_cfg", None)
    evaluation_id = native_eval_cfg.get("evaluation_id") if isinstance(native_eval_cfg, dict) else None
    summary = {
        "task": task_name,
        "evaluation_id": evaluation_id,
        "agent_track_compliant": True,
        "protocol_version": "robodojo-agent-track-2026-12",
        "episode_dir": str(ep_dir),
        "detail_description_source": detail_source,
        "effective_config": {
            "model": model,
            "reasoning_effort": effort,
            "max_turns": max_turns,
            "max_wall_seconds": max_wall_seconds,
            "request_timeout": request_timeout,
            "max_retries": max_retries,
            "max_images_in_context": max_images,
            "image_prune_trigger": prune_trigger,
            "guardrails": guardrails,
            "obs_reuse": obs_reuse,
            "require_plan": require_plan,
            "api_key_env": str(api_key_env) if api_key_env else None,
            "api_base_url_env": str(api_base_url_env) if api_base_url_env else None,
        },
        "agent": agent_holder.get("summary"),
        "error": agent_holder.get("error"),
    }
    write_json(ep_dir / "xpolicylab_episode_summary.json", summary)
    return summary


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> dict[str, Any]:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise RuntimeError(
            f"RoboDojo started {num_envs} parallel environments; SimpleRUA runs one "
            "conversation per environment. Set eval_batch: false in deploy.yml."
        )
    return eval_one_episode(TASK_ENV, model_client)
