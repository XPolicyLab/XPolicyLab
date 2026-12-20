"""Official RoboDojo episode runner for FlashRUA's Programmable Action-Queue (`hybrid_queue`) harness.

Strictly pure-RGB + robot proprioception: zero simulator object-pose queries,
zero simulator ground-truth depth, zero task-name branching, zero API secrets in code.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np

PHYSX_ERRORS = ("PhysXBrokenError", "PhysXFatalError")
RESTART_EXIT_CODE = 99
SETUP_EXIT_CODE = 1


def _decode_obs_rgb(val: Any) -> np.ndarray | None:
    """Decode an XPolicyLab camera color payload (HWC array, bytes, or 1-D uint8 buffer)."""
    if isinstance(val, np.ndarray) and val.ndim >= 3:
        return np.ascontiguousarray(val[:, :, :3], dtype=np.uint8)
    if isinstance(val, (bytes, bytearray, memoryview)) or (
        isinstance(val, np.ndarray) and val.ndim == 1 and val.dtype == np.uint8
    ):
        from XPolicyLab.utils.process_data import decode_image_bit

        raw = val if isinstance(val, np.ndarray) else bytes(val)
        arr = decode_image_bit(raw)
        if isinstance(arr, np.ndarray) and arr.ndim >= 3:
            return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    return None


class FlashRUAInfraFailure(RuntimeError):
    """Unrecoverable external infrastructure failure (e.g. API outage) that should trigger shell restart."""

    def __init__(self, message: str, *, restart: bool = True) -> None:
        super().__init__(message)
        self.restart = restart


def _bypass_proxy_for_url(url: str) -> None:
    """Append the API host and loopback addresses to NO_PROXY so direct calls bypass ambient proxies."""
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").strip()
    except ValueError:
        host = ""
    hosts = [h for h in ("127.0.0.1", "localhost", host) if h]
    for key in ("NO_PROXY", "no_proxy"):
        existing = [x.strip() for x in os.environ.get(key, "").split(",") if x.strip()]
        for h in hosts:
            if h not in existing:
                existing.append(h)
        os.environ[key] = ",".join(existing)


def _exit_for_infra_failure(task_env: Any, exc: BaseException, *, restart: bool) -> None:
    """Persist RoboDojo resume manifest and exit with rc 99 (restart) or 1 (setup), matching Mibot_RUA."""
    code = RESTART_EXIT_CODE if restart else SETUP_EXIT_CODE
    print(f"[FlashRUA] infrastructure failure (rc {code}): {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    persist = getattr(task_env, "persist_resume_manifest", None)
    if callable(persist):
        try:
            persist(restart_count=int(os.environ.get("ROBODOJO_FATAL_RESTART_COUNT", "0") or 0))
        except Exception as persist_exc:
            print(f"[FlashRUA] persist_resume_manifest failed: {persist_exc}", file=sys.stderr, flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _classify_brain_error(error_text: str) -> FlashRUAInfraFailure | None:
    """Classify unrecoverable HybridCodingBrain errors into restartable (rc 99) vs setup (rc 1) infra failures."""
    msg = str(error_text or "").strip()
    if not msg:
        return None
    low = msg.lower()
    # Non-retryable authentication / configuration errors -> fail fast (rc 1)
    if any(tok in low for tok in ("http 401:", "invalid_api_key", "incorrect api key")):
        return FlashRUAInfraFailure(msg, restart=False)
    # Transient network / SSL / gateway / SSE outages that exhausted all in-episode retries -> replay layout (rc 99)
    restart_tokens = (
        "urlerror",
        "ssl",
        "unexpected_eof",
        "readerror",
        "connecterror",
        "connecttimeout",
        "readtimeout",
        "timeout",
        "remoteprotocolerror",
        "transporterror",
        "incompleteread",
        "connectionreset",
        "connectionerror",
        "responses sse",
        "http 408:",
        "http 429:",
        "http 500:",
        "http 502:",
        "http 503:",
        "http 504:",
        "http 520:",
        "http 522:",
        "http 524:",
    )
    if any(tok in low for tok in restart_tokens):
        return FlashRUAInfraFailure(msg, restart=True)
    return None


def _env_first(*names: str, default: str = "") -> str:
    for n in names:
        v = os.environ.get(n)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return default


def _is_debug_env(task_env: Any) -> bool:
    if os.environ.get("EVAL_ENV_TYPE", "").strip().lower() == "debug":
        return True
    return type(task_env).__name__ == "TestEnv"


def _run_debug_handshake(task_env: Any) -> None:
    """Exercise XPolicyLab debug client loop (including DEBUG_OBS_ENCODED=1 decode_image_bit path)."""
    steps = 0
    encoded_seen = False
    while not task_env.is_episode_end():
        obs = task_env.get_obs()
        vision = (obs or {}).get("vision", {}) if isinstance(obs, dict) else {}
        missing = [c for c in ("cam_head", "cam_left_wrist", "cam_right_wrist") if c not in vision]
        if missing or "instruction" not in (obs or {}):
            raise RuntimeError("Debug observation missing required fields: " + ", ".join(missing or ["instruction"]))
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            raw_color = vision[cam].get("color")
            if isinstance(raw_color, (bytes, bytearray, memoryview)) or (
                isinstance(raw_color, np.ndarray) and raw_color.ndim == 1
            ):
                encoded_seen = True
            rgb = _decode_obs_rgb(raw_color)
            if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise RuntimeError(f"Failed to decode debug observation color for {cam}")
        st = (obs or {}).get("state", {}) if isinstance(obs, dict) else {}
        action: dict[str, np.ndarray] = {}
        for arm in ("left", "right"):
            q_arm = np.asarray(st.get(f"{arm}_arm_joint_state", np.zeros(6, dtype=np.float32)), dtype=np.float32).reshape(-1)
            q_ee = np.asarray(st.get(f"{arm}_ee_joint_state", np.ones(1, dtype=np.float32)), dtype=np.float32).reshape(-1)
            action[f"{arm}_arm_joint_state"] = q_arm
            action[f"{arm}_ee_joint_state"] = np.ones_like(q_ee, dtype=np.float32)
        task_env.take_action(action)
        steps += 1
    print(f"[FlashRUA] debug wiring check passed: {steps} hold steps (encoded={encoded_seen})", flush=True)


def eval_one_episode_hybrid(TASK_ENV: Any, model_client: Any = None) -> None:
    """Run one official RoboDojo episode using FlashRUA's Programmable Action-Queue harness."""
    del model_client
    if _is_debug_env(TASK_ENV):
        _run_debug_handshake(TASK_ENV)
        return

    api_url = _env_first("FLASHRUA_API_URL", "OPENAI_BASE_URL", "STREAMRUA_API_URL")
    api_key = _env_first("FLASHRUA_API_KEY", "OPENAI_API_KEY", "STREAMRUA_API_KEY")
    if not api_url or not api_key:
        err = FlashRUAInfraFailure(
            "FLASHRUA_API_URL (or OPENAI_BASE_URL) and FLASHRUA_API_KEY (or OPENAI_API_KEY) must be set",
            restart=False,
        )
        if hasattr(TASK_ENV, "persist_resume_manifest"):
            _exit_for_infra_failure(TASK_ENV, err, restart=False)
        raise err
    _bypass_proxy_for_url(api_url)

    model = _env_first("FLASHRUA_MODEL", "FLASHRUA_API_MODEL", "STREAMRUA_MODEL", default="gpt-6.3-astra-max")
    thinking_policy = _env_first("FLASHRUA_THINKING_POLICY", "STREAMRUA_THINKING_POLICY", default="max")
    thinking_high = _env_first("FLASHRUA_THINKING_HIGH_LEVEL", "STREAMRUA_THINKING_HIGH_LEVEL", default="max")
    base_effort = _env_first("FLASHRUA_HYBRID_BASE_EFFORT", "STREAMRUA_HYBRID_BASE_EFFORT", default="high")
    thinking_max_tokens = int(_env_first("FLASHRUA_THINKING_MAX_TOKENS", "STREAMRUA_THINKING_MAX_TOKENS", default="16384"))
    history_image_horizon = int(_env_first("FLASHRUA_HISTORY_IMAGE_HORIZON", "STREAMRUA_HISTORY_IMAGE_HORIZON", default="2"))
    enable_finish_audit = _env_first("FLASHRUA_ENABLE_FINISH_AUDIT", "STREAMRUA_ENABLE_FINISH_AUDIT", default="1") == "1"
    finish_audit_max_calls = int(_env_first("FLASHRUA_FINISH_AUDIT_MAX_CALLS", "STREAMRUA_FINISH_AUDIT_MAX_CALLS", default="2"))
    finish_audit_thinking = _env_first("FLASHRUA_FINISH_AUDIT_THINKING", "STREAMRUA_FINISH_AUDIT_THINKING", default="high")
    demo_dir = _env_first("FLASHRUA_DEMO_DIR", "STREAMRUA_DEMO_DIR", default="")
    max_turns = int(_env_first("FLASHRUA_MAX_TURNS", "STREAMRUA_MAX_TURNS", default="150"))
    max_seconds = float(_env_first("FLASHRUA_MAX_SECONDS", "STREAMRUA_MAX_SECONDS", default="5400.0"))
    sam3_url = _env_first("FLASHRUA_SAM3_URL", "STREAMRUA_SAM3_URL", default="")
    metric3d_url = _env_first("FLASHRUA_METRIC3D_URL", "STREAMRUA_METRIC3D_URL", default="")
    max_uncached_input_tokens = int(
        _env_first("FLASHRUA_MAX_UNCACHED_INPUT_TOKENS", "STREAMRUA_MAX_UNCACHED_INPUT_TOKENS", default="0")
    )
    kv_cache_mode = _env_first("FLASHRUA_KV_CACHE_MODE", "STREAMRUA_KV_CACHE_MODE", default="on").lower()
    max_total_images = int(_env_first("FLASHRUA_MAX_TOTAL_IMAGES", "STREAMRUA_MAX_TOTAL_IMAGES", default="0"))

    task_name = str(getattr(TASK_ENV, "task_name", None) or os.environ.get("ROBODOJO_TASK_NAME", "unknown_task"))
    env_seeds = getattr(TASK_ENV, "env_seeds", [0])
    layout_id = int(env_seeds[0]) if env_seeds else 0

    trace_root = Path(
        _env_first("FLASHRUA_TRACE_DIR", default=str(Path(tempfile.gettempdir()) / "flashrua_hybrid_traces"))
    )
    ep_dir = trace_root / f"{task_name}_layout{layout_id}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    from .clock import SessionClock
    from .envs.robodojo_rt import MainThreadSimBridge, RoboDojoRealtimeExecutor
    from .envs.robodojo_sdk import RoboDojoRobotSDK
    from .perception.ring import ObservationRing
    from .perception.scene_table import SceneTableManager
    from .runtime.hybrid_brain import HybridBrainConfig, HybridCodingBrain
    from .telemetry import Telemetry

    clock = SessionClock()
    ring = ObservationRing()
    scene_mgr = SceneTableManager()
    sim_bridge = MainThreadSimBridge()
    telemetry = Telemetry(ep_dir / "events.jsonl", clock)

    executor = RoboDojoRealtimeExecutor(
        env=TASK_ENV,
        task_name=task_name,
        layout_id=layout_id,
        sam3_url=sam3_url,
        metric3d_url=metric3d_url,
        clock=clock,
        ring=ring,
        scene_mgr=scene_mgr,
        use_curobo=True,
        enable_stereo_rebind=True,
        live_preempt=True,
        sim_bridge=sim_bridge,
    )

    done_ev = threading.Event()
    err_box: list[BaseException] = []
    try:
        # Official eval_env.py has already reset the episode before calling eval_one_episode()
        snap = executor.reset(skip_env_reset=True)
        telemetry.event(
            "scene_init",
            task=executor.task_language,
            task_name=task_name,
            layout_id=layout_id,
            requires_home=executor.requires_home,
            n_elements=len(snap.elements),
            elements=snap.lines(),
        )
        sdk = RoboDojoRobotSDK(executor)
        h_cfg = HybridBrainConfig(
            api_url=api_url,
            api_key=api_key,
            model=model,
            reasoning_effort=base_effort,
            reasoning_escalation_effort=thinking_high if thinking_policy == "adaptive" else thinking_policy,
            max_output_tokens=thinking_max_tokens,
            max_turns=max_turns,
            max_seconds=max_seconds,
            image_horizon=max(2, history_image_horizon),
            enable_finish_audit=enable_finish_audit,
            finish_audit_max_calls=finish_audit_max_calls,
            finish_audit_thinking=finish_audit_thinking,
            demo_dir=demo_dir,
            max_uncached_input_tokens=max_uncached_input_tokens,
            kv_cache_mode=kv_cache_mode,
            max_total_images=max_total_images,
        )
        h_brain = HybridCodingBrain(
            executor=executor,
            robot_sdk=sdk,
            config=h_cfg,
            telemetry=telemetry,
        )

        def _worker() -> None:
            try:
                r = h_brain.run_sync(executor.task_language)
                if r.status == "error" and not executor.is_episode_end():
                    infra_exc = _classify_brain_error(r.error or "")
                    if infra_exc is not None:
                        err_box.append(infra_exc)
                        return
                if not executor.is_episode_end():
                    if executor.requires_home and r.status in ("done", "max_turns", "timeout", "stuck"):
                        asyncio.run(executor.return_arms_home(safe_empty_only=False))
                    elif (
                        executor.allow_safe_home_on_empty_done
                        and r.status == "done"
                        and not executor.has_held_object()
                    ):
                        asyncio.run(executor.return_arms_home(safe_empty_only=True))
            except BaseException as exc:
                err_box.append(exc)
            finally:
                done_ev.set()
                sim_bridge.stop()

        prev_sigterm = None
        installed_sigterm = False
        if threading.current_thread() is threading.main_thread():
            def _handle_sigterm(signum: int, _frame: Any) -> None:
                done_ev.set()
                sim_bridge.stop()
                raise SystemExit(128 + int(signum))

            try:
                prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
                installed_sigterm = True
            except Exception:
                installed_sigterm = False

        t = threading.Thread(target=_worker, name="flashrua-hybrid-queue", daemon=True)
        t.start()
        try:
            sim_bridge.serve_until_done(done_ev)
            t.join(timeout=30.0)
        finally:
            done_ev.set()
            sim_bridge.stop()
            if installed_sigterm and prev_sigterm is not None:
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except Exception:
                    pass
    finally:
        telemetry.close()

    if err_box:
        exc = err_box[0]
        if type(exc).__name__ in PHYSX_ERRORS or isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise exc
        if hasattr(TASK_ENV, "persist_resume_manifest") and isinstance(
            exc, (FlashRUAInfraFailure, ConnectionError, TimeoutError)
        ):
            _exit_for_infra_failure(TASK_ENV, exc, restart=getattr(exc, "restart", True))
        raise exc
