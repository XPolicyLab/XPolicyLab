"""Episode supervisor handling Docker isolation, UNIX IPC, and dead-thread recovery."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import queue
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import Future
from typing import Any, Callable, Mapping, Optional, Sequence

from e5prit_rua.core.engine.bootstrap import SessionBundle, build_session
from e5prit_rua.core.link import artifacts as _art
from e5prit_rua.core.link import net_relay as _relay
from e5prit_rua.core.orchestrator.critic import VisualAuditAgent
from e5prit_rua.core.orchestrator.prompt_ctx import assemble_system_prompt, render_telemetry_block
from e5prit_rua.core.robot.schema import EnvInterface

SESSION_CONFIG_HEADER = "\n".join(('cli_auth_credentials_store = "file"', 'web_search = "disabled"', ""))
DEAD_THREAD_MARKERS = tuple(
    (
        "no rollout found for thread id|thread/resume|rollout not found|"
        "session not found|exceeded maximum number of images|maximum number of images|"
        "too many images|context_length_exceeded|context window"
    ).split("|")
)
FATAL_AGENT_ERROR_MARKERS = tuple(
    (
        "you've hit your usage limit|hit your usage limit|insufficient_quota|"
        "billing_hard_limit_reached|invalid_api_key|incorrect api key|not logged in"
    ).split("|")
)
DISABLED_AGENT_TOOL_FEATURES = (
    "shell_tool",
    "unified_exec",
    "unified_exec_tty",
    "view_image",
    "shell_snapshot",
)
DISABLED_CODEX_FEATURES = (
    *tuple(
        (
            "apps,browser_use,browser_use_external,browser_use_full_cdp_access,"
            "computer_use,image_generation,in_app_browser,multi_agent,plugins,"
            "remote_plugin,plugin_sharing,skill_mcp_dependency_install,"
            "workspace_dependencies"
        ).split(",")
    ),
    *DISABLED_AGENT_TOOL_FEATURES,
)
ALLOWED_TOP_KEYS = frozenset(
    ("model", "model_provider", "model_reasoning_effort", "openai_base_url", "model_catalog_json")
)
ALLOWED_PROVIDER_KEYS = frozenset(
    ("name", "base_url", "wire_api", "env_key", "query_params", "http_headers", "requires_openai_auth", "supports_websockets")
)
_META_ASSETS = ("models_cache.json", "model_catalog.json")
_GUEST_PATH_ENV = "/opt/codex/bin:/opt/codex/codex-path:/usr/local/bin:/usr/bin:/bin"


def _set_perm(target: pathlib.Path | str, perm: int) -> None:
    os.chmod(target, perm)


def is_dead_thread_error(text: str) -> bool:
    """Detect stderr or event text indicating a stale or capped thread."""
    lowered = str(text).lower()
    return any(sig in lowered for sig in DEAD_THREAD_MARKERS)


def is_fatal_agent_error(text: str) -> bool:
    """Detect stderr or event text indicating non-retryable quota/auth errors."""
    lowered = str(text).lower()
    return any(sig in lowered for sig in FATAL_AGENT_ERROR_MARKERS)


def _decode_json_dict(raw_line: str) -> Optional[dict[str, Any]]:
    with contextlib.suppress(ValueError):
        candidate = json.loads(raw_line)
        return candidate if isinstance(candidate, dict) else None
    return None


def parse_incremental_codex_log(log_path: pathlib.Path, offset: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Decode only bytes appended to codex.jsonl starting at offset."""
    target = pathlib.Path(log_path)
    if not target.is_file():
        return [], []
    with target.open("rb") as fh:
        if offset > 0:
            fh.seek(offset)
        blob = fh.read().decode("utf-8", errors="replace")
    structured: list[dict[str, Any]] = []
    unstructured: list[str] = []
    for raw in blob.splitlines():
        trimmed = raw.strip()
        if not trimmed:
            continue
        parsed = _decode_json_dict(trimmed)
        (structured if parsed is not None else unstructured).append(parsed if parsed is not None else trimmed)
    return structured, unstructured


def _summarize_events(events: Sequence[dict[str, Any]], text_rows: Sequence[str]) -> tuple[Optional[str], bool, bool, Optional[str], dict[str, Any]]:
    tid: Optional[str] = None
    dead = any(is_dead_thread_error(row) for row in text_rows)
    fatal = any(is_fatal_agent_error(row) for row in text_rows)
    meta: dict[str, Any] = {}
    err_msg: Optional[str] = None
    for event in events:
        ev_type = event.get("type")
        if ev_type == "thread.started" and event.get("thread_id"):
            tid = str(event["thread_id"])
        model_val = event.get("model")
        if model_val:
            meta["model"] = model_val
        if ev_type in ("error", "turn.failed"):
            err_msg = str(event.get("message") or event.get("error") or event)
            dead = dead or is_dead_thread_error(err_msg)
            fatal = fatal or is_fatal_agent_error(err_msg)
    return (None if dead else tid), dead, fatal, err_msg, meta


def _extract_four_bucket(raw: dict[str, Any]) -> tuple[int, int, int, int]:
    ti = int(raw.get("input_tokens") or 0)
    ci = int(raw.get("cached_input_tokens") or raw.get("cache_read_tokens") or 0)
    to = int(raw.get("output_tokens") or 0)
    th = int(raw.get("reasoning_output_tokens") or raw.get("thinking_tokens") or 0)
    return max(0, ti - ci), ci, max(0, to - th), th


def collect_codex_session_usage(
    codex_home: Optional[pathlib.Path],
    codex_jsonl: Optional[pathlib.Path] = None,
) -> dict[str, Any]:
    """Collect 4-bucket Codex token usage from session rollout logs and codex.jsonl.

    Session rollout files emit cumulative ``token_count`` events on every API call,
    so reading them before ``CODEX_HOME`` cleanup recovers exact usage even when an
    episode ends mid-turn without a ``turn.completed`` event in ``codex.jsonl``.
    """
    r_in = r_cache = r_out = r_think = api_calls = 0
    if codex_home is not None:
        sessions_dir = pathlib.Path(codex_home) / "sessions"
        if sessions_dir.is_dir():
            for fp in sorted(sessions_dir.rglob("rollout-*.jsonl")):
                last_total: Optional[dict[str, Any]] = None
                try:
                    for raw in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                        raw = raw.strip()
                        if not raw or not raw.startswith("{"):
                            continue
                        ev = _decode_json_dict(raw)
                        if ev is None or ev.get("type") != "event_msg":
                            continue
                        payload = ev.get("payload")
                        if not isinstance(payload, dict) or payload.get("type") != "token_count":
                            continue
                        api_calls += 1
                        info = payload.get("info")
                        if isinstance(info, dict) and isinstance(info.get("total_token_usage"), dict):
                            last_total = info["total_token_usage"]
                except OSError:
                    continue
                if last_total is not None:
                    din, dca, dout, dth = _extract_four_bucket(last_total)
                    r_in += din
                    r_cache += dca
                    r_out += dout
                    r_think += dth

    j_in = j_cache = j_out = j_think = turns_completed = 0
    if codex_jsonl is not None:
        jpath = pathlib.Path(codex_jsonl)
        if jpath.is_file():
            try:
                for raw in jpath.read_text(encoding="utf-8", errors="ignore").splitlines():
                    raw = raw.strip()
                    if not raw or not raw.startswith("{"):
                        continue
                    ev = _decode_json_dict(raw)
                    if ev is None or ev.get("type") != "turn.completed":
                        continue
                    turns_completed += 1
                    u = ev.get("usage")
                    if isinstance(u, dict):
                        din, dca, dout, dth = _extract_four_bucket(u)
                        j_in += din
                        j_cache += dca
                        j_out += dout
                        j_think += dth
            except OSError:
                pass

    r_total = r_in + r_cache + r_out + r_think
    j_total = j_in + j_cache + j_out + j_think
    if r_total > 0 and r_total >= j_total:
        in_net, cache_read, out_net, thinking, total, source = (
            r_in, r_cache, r_out, r_think, r_total, "codex_session_rollout",
        )
    elif j_total > 0:
        in_net, cache_read, out_net, thinking, total, source = (
            j_in, j_cache, j_out, j_think, j_total, "codex_jsonl_turn_completed",
        )
    else:
        in_net = cache_read = out_net = thinking = total = 0
        source = "none"

    return {
        "input_tokens": in_net,
        "cache_read_tokens": cache_read,
        "output_tokens": out_net,
        "thinking_tokens": thinking,
        "total_tokens": total,
        "turns_completed": turns_completed,
        "api_calls": api_calls,
        "source": source,
        "halted_mid_turn": bool(turns_completed == 0 and api_calls > 0),
        "token_accounting_incomplete": bool(total == 0),
    }


def _aggregate_episode_token_usage(run_path: pathlib.Path) -> dict[str, Any]:
    snap_files = sorted(run_path.glob("agent-*/codex_usage.json")) + sorted(run_path.glob("private/critic_*_usage.json"))
    in_net = cache_read = out_net = thinking = turns_completed = api_calls = 0
    sources: set[str] = set()
    halted_mid_turn = False
    incomplete = False
    for fp in snap_files:
        try:
            snap = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, ValueError):
            incomplete = True
            continue
        if not isinstance(snap, dict):
            continue
        in_net += int(snap.get("input_tokens") or 0)
        cache_read += int(snap.get("cache_read_tokens") or 0)
        out_net += int(snap.get("output_tokens") or 0)
        thinking += int(snap.get("thinking_tokens") or 0)
        turns_completed += int(snap.get("turns_completed") or 0)
        api_calls += int(snap.get("api_calls") or 0)
        src = str(snap.get("source") or "none")
        if src != "none":
            sources.add(src)
        if snap.get("halted_mid_turn"):
            halted_mid_turn = True
        if snap.get("token_accounting_incomplete") and (int(snap.get("api_calls") or 0) > 0 or int(snap.get("turns_completed") or 0) > 0 or not snap_files):
            incomplete = True
    total = in_net + cache_read + out_net + thinking
    if total == 0:
        incomplete = True
    return {
        "input_tokens": in_net,
        "cache_read_tokens": cache_read,
        "output_tokens": out_net,
        "thinking_tokens": thinking,
        "total_tokens": total,
        "turns_completed": turns_completed,
        "api_calls": api_calls,
        "sources": sorted(sources),
        "halted_mid_turn": halted_mid_turn,
        "token_accounting_incomplete": incomplete,
        "components": len(snap_files),
    }


def extract_session_outcome(log_path: pathlib.Path, offset: int) -> dict[str, Any]:
    """Summarize thread identifier, model info, and dead-thread state from new log rows."""
    events, text_rows = parse_incremental_codex_log(log_path, offset)
    tid, dead, fatal, err_msg, meta = _summarize_events(events, text_rows)
    return dict(
        thread_id=tid, dead_thread=dead, fatal_error=fatal,
        error=err_msg if err_msg is not None else (text_rows[-1] if text_rows else None),
        model_meta=meta,
    )


def _select_toml_lines(raw_toml: str) -> tuple[list[str], list[str]]:
    top_kept: list[str] = []
    prov_kept: list[str] = []
    active_sec = ""
    for cfg_line in raw_toml.splitlines():
        trimmed = cfg_line.strip()
        if not trimmed or trimmed[0] == "#":
            continue
        if trimmed[0] == "[" and trimmed[-1] == "]":
            active_sec = trimmed[1:-1].strip()
            if active_sec.startswith("model_providers."):
                prov_kept.append(f"[{active_sec}]")
            continue
        if "=" not in trimmed:
            continue
        entry_key = trimmed.split("=", 1)[0].strip()
        if not active_sec and entry_key in ALLOWED_TOP_KEYS:
            top_kept.append(cfg_line)
        elif active_sec.startswith("model_providers.") and entry_key in ALLOWED_PROVIDER_KEYS:
            prov_kept.append(cfg_line)
    return top_kept, prov_kept


def sanitize_codex_config(raw_toml: str) -> str:
    """Keep allowed provider routing entries and disable optional client features."""
    top_kept, prov_kept = _select_toml_lines(raw_toml)
    merged = "\n".join([*top_kept, *prov_kept]).strip()
    disabled_block = "[features]\n" + "".join(f"{feat} = false\n" for feat in DISABLED_CODEX_FEATURES)
    spacer = f"{merged}\n\n" if merged else "\n"
    return f"{SESSION_CONFIG_HEADER}{spacer}{disabled_block}"


def _install_file(origin: pathlib.Path, dest: pathlib.Path, mode: int) -> None:
    if not origin.is_file():
        return
    shutil.copy2(origin, dest)
    _set_perm(dest, mode)


def resolve_codex_home_source(agent_cfg: Mapping[str, Any]) -> pathlib.Path:
    """Resolve credential source dir: codex_home_source > E5PRIT_RUA_CODEX_HOME > CODEX_HOME > ~/.codex."""
    raw_home = (
        agent_cfg.get("codex_home_source")
        or os.environ.get("E5PRIT_RUA_CODEX_HOME")
        or os.environ.get("CODEX_HOME")
        or str(pathlib.Path.home() / ".codex")
    )
    return pathlib.Path(str(raw_home)).expanduser()


def prepare_session_home(source: pathlib.Path, target: pathlib.Path, *, contained: bool = False) -> pathlib.Path:
    """Populate a clean CODEX_HOME directory with credentials and filtered TOML."""
    src_dir, dst_dir = pathlib.Path(source), pathlib.Path(target)
    dir_perm, file_perm = (0o777, 0o644) if contained else (0o700, 0o600)
    dst_dir.mkdir(mode=dir_perm, parents=True, exist_ok=True)
    _set_perm(dst_dir, dir_perm)
    for asset in ("auth.json", *_META_ASSETS):
        _install_file(src_dir / asset, dst_dir / asset, file_perm)
    cfg_in = src_dir / "config.toml"
    cfg_raw = cfg_in.read_text(encoding="utf-8") if cfg_in.is_file() else ""
    cfg_out = dst_dir / "config.toml"
    cfg_out.write_text(sanitize_codex_config(cfg_raw), encoding="utf-8")
    _set_perm(cfg_out, file_perm)
    return dst_dir


def stage_gateway_bundle(stage_dir: pathlib.Path) -> pathlib.Path:
    """Copy the stdlib-only MCP gateway package tree for read-only container mounts."""
    base_stage = pathlib.Path(stage_dir)
    pkg_dir = pathlib.Path(__file__).resolve().parents[1]
    outer = base_stage / "e5prit_rua"
    core = outer / "core"
    link = core / "link"
    link.mkdir(mode=0o755, parents=True, exist_ok=True)
    for folder in (base_stage, outer, core, link):
        _set_perm(folder, 0o755)
    marker = outer / "__init__.py"
    marker.write_text("", encoding="utf-8")
    _set_perm(marker, 0o644)
    copies = (
        (pkg_dir / "__init__.py", core / "__init__.py"),
        (pkg_dir / "link" / "__init__.py", link / "__init__.py"),
        (pkg_dir / "link" / "mcp_gateway.py", link / "mcp_gateway.py"),
    )
    for src, dst in copies:
        _install_file(src, dst, 0o644)
    return base_stage


def _host_ipv4() -> str:
    ip_out = subprocess.check_output(["hostname", "-I"], text=True, timeout=5)
    return ip_out.split()[0]


def ensure_docker_network(network: str, *, internal: bool = False) -> None:
    """Create or verify a Docker bridge network matches the required isolation mode."""
    net_check = subprocess.run(
        ("docker", "network", "inspect", "-f", "{{.Internal}}", network),
        capture_output=True, text=True, timeout=15,
    )
    if net_check.returncode == 0:
        if internal and net_check.stdout.strip().lower() != "true":
            raise RuntimeError(f"network {network!r} lacks --internal isolation")
        return
    flags = ["docker", "network", "create", "--driver", "bridge"] + (["--internal"] if internal else []) + [network]
    created = subprocess.run(flags, capture_output=True, text=True, timeout=15)
    if created.returncode != 0:
        raise RuntimeError(f"failed creating network {network!r}: {created.stderr.strip()}")


def _pair_flags(flag: str, items: Sequence[tuple[str, str]]) -> list[str]:
    return [tok for k, v in items for tok in (flag, f"{k}={v}")]


def _mount_spec(src: pathlib.Path | str, dst: str, ro: bool = False) -> str:
    return f"type=bind,src={src},dst={dst}" + (",readonly" if ro else "")


def _collect_mounts(
    iso: dict[str, Any], workspace: Optional[pathlib.Path], home: pathlib.Path,
    socket_dir: str, mcp_bundle_dir: pathlib.Path,
) -> list[str]:
    specs: list[str] = []
    if workspace is not None:
        ws_real = pathlib.Path(workspace).resolve()
        specs.append(_mount_spec(ws_real, "/workspace", ro=True))
        scratch_dir = ws_real / "scratch"
        if scratch_dir.is_dir():
            with contextlib.suppress(OSError):
                _set_perm(scratch_dir, 0o777)
            specs.append(_mount_spec(scratch_dir.resolve(), "/workspace/scratch"))
    specs.extend([
        _mount_spec(pathlib.Path(home).resolve(), "/home/agent/.codex"),
        _mount_spec(socket_dir, "/run/e5prit_rua", ro=True),
        _mount_spec(pathlib.Path(mcp_bundle_dir).resolve(), "/opt/e5prit_rua/src", ro=True),
    ])
    vendor = iso.get("codex_vendor") or os.environ.get("E5PRIT_RUA_CODEX_VENDOR")
    if vendor and pathlib.Path(vendor).is_dir():
        specs.append(_mount_spec(pathlib.Path(vendor).resolve(), "/opt/codex", ro=True))
    return [tok for spec in specs for tok in ("--mount", spec)]


def _container_env(proxy_url: str) -> tuple[tuple[str, str], ...]:
    return (
        ("HOME", "/home/agent"), ("CODEX_HOME", "/home/agent/.codex"), ("CODEX_CI", "1"),
        ("LANG", "C.UTF-8"), ("LC_ALL", "C.UTF-8"), ("TERM", "xterm-256color"),
        ("PATH", _GUEST_PATH_ENV), ("HTTPS_PROXY", proxy_url),
        ("HTTP_PROXY", proxy_url), ("NO_PROXY", "localhost,127.0.0.1,::1"),
    )


def build_docker_command(
    iso: dict[str, Any], inner: list[str], *, name: str, run_name: str,
    workspace: Optional[pathlib.Path], home: pathlib.Path, socket_dir: str,
    mcp_bundle_dir: pathlib.Path, proxy_url: str,
) -> list[str]:
    """Construct the hardened docker run argv for a single isolated agent process."""
    mounts = _collect_mounts(iso, workspace, home, socket_dir, mcp_bundle_dir)
    envs = _pair_flags("--env", _container_env(proxy_url))
    net = str(iso.get("internal_network") or iso.get("network", "e5prit_rua-internal"))
    return [
        "docker", "run", "--rm", "-i", "--init", "--read-only", "--tmpfs", "/tmp:mode=1777",
        "--user", "0:0", "--workdir", "/workspace" if workspace is not None else "/tmp",
        *envs, "--network", net, "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", str(int(iso.get("pids", 512))), "--memory", f"{int(iso.get('memory_mb', 8192))}m",
        "--cpus", str(iso.get("cpus", 4)), "--label", f"e5prit_rua.core.run={run_name}",
        "--name", name, *mounts, str(iso["image"]), *inner,
    ]


def _copy_pipe_to_file(pipe: Any, sink: Any) -> None:
    try:
        with contextlib.suppress(OSError):
            if pipe is not None:
                for data in pipe:
                    sink.write(data)
                    sink.flush()
    finally:
        with contextlib.suppress(OSError):
            if pipe is not None:
                pipe.close()
        with contextlib.suppress(OSError):
            sink.close()


class _BridgeRpcHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        # Leave idle sockets open; the orchestrator enforces episode deadlines.
        self.request.settimeout(None)
        bridge_srv: Any = self.server
        for wire in self.rfile:
            if not wire.strip():
                continue
            try:
                reply = bridge_srv.host.submit_from_thread(json.loads(wire.decode("utf-8")))
            except Exception as err:  # noqa: BLE001
                reply = dict(error=f"{type(err).__name__}: {err}")
            self.wfile.write(json.dumps(reply, default=str).encode("utf-8") + b"\n")
            self.wfile.flush()


class UdsBridgeServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Threaded UNIX stream listener routing JSON requests to the orchestrator."""

    daemon_threads = True

    def __init__(self, path: str, host: "EpisodeOrchestrator", mode: int = 0o600) -> None:
        if os.path.exists(path):
            os.unlink(path)
        super().__init__(path, _BridgeRpcHandler)
        _set_perm(path, mode)
        self.host = host

    def start(self) -> threading.Thread:
        worker = threading.Thread(target=self.serve_forever, daemon=True)
        worker.start()
        return worker


def _read_recent_history(run_dir: pathlib.Path, count: int = 12) -> list[dict[str, Any]]:
    tc_file = run_dir / "tool_calls.jsonl"
    if not tc_file.is_file():
        return []
    try:
        rows = [ln for ln in tc_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    except OSError:
        return []
    slice_rows = rows[-count:]
    base_idx = max(1, len(rows) - len(slice_rows) + 1)
    out: list[dict[str, Any]] = []
    for delta, row in enumerate(slice_rows):
        rec = _decode_json_dict(row)
        if rec is None:
            continue
        payload = rec.get("result")
        brief = ""
        if isinstance(payload, dict):
            snippet = payload.get("stdout") or payload.get("error") or payload.get("status") or ""
            brief = str(snippet).strip().replace("\n", " ")[:120]
        out.append(dict(
            n=base_idx + delta, tool=rec.get("tool", "?"), ok=rec.get("ok", True),
            ticks=f"{rec.get('tick_before', 0)}->{rec.get('tick_after', 0)}", brief=brief,
        ))
    return out


def _render_history(items: Sequence[dict[str, Any]]) -> str:
    if not items:
        return "  (none)"
    return "\n".join(
        f"  #{x['n']} {x['tool']} ok={x['ok']} ticks={x['ticks']}" + (f" | {x['brief']}" if x.get("brief") else "")
        for x in items
    )


def _terminate_child(child: subprocess.Popen[bytes]) -> None:
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        child.kill()


def _wait_child_exit(child: subprocess.Popen[bytes], on_timeout: Callable[[], None]) -> int:
    polled = child.poll()
    if polled is not None:
        return int(polled)
    try:
        return int(child.wait(timeout=5.0))
    except subprocess.TimeoutExpired:
        on_timeout()
        return 0


class EpisodeOrchestrator:
    """Supervises main-thread tool dispatch and dead-thread recovery across attempts."""

    def __init__(
        self, kit: SessionBundle, *, wall_seconds: float = 10800.0,
        max_decisions: int = 400, max_resumes: int = 8,
    ) -> None:
        self.kit = kit
        self.wall_seconds, self.max_decisions, self.max_resumes = float(wall_seconds), int(max_decisions), int(max_resumes)
        self._work: queue.Queue[tuple[dict[str, Any], Future[dict[str, Any]]]] = queue.Queue()
        self._cutoff = time.monotonic() + self.wall_seconds
        self.resumes: list[dict[str, Any]] = []

    def initial_prompt(self) -> str:
        return assemble_system_prompt(self.kit.engine)

    def breakpoint_prompt(self) -> str:
        """Assemble a concise handoff prompt when switching onto a fresh thread."""
        runtime = self.kit.engine
        hist = list(getattr(self.kit.tools, "history", [])[-12:])
        if not hist and getattr(runtime, "run_dir", None):
            hist = _read_recent_history(pathlib.Path(runtime.run_dir))
        notes = json.dumps(_art.to_json_value(runtime.memory.summary()), ensure_ascii=False)
        sections = (
            assemble_system_prompt(runtime),
            "## Continuation Summary",
            "The prior thread rolled over after session expiry or an image/context cap.",
            "Robot pose, held objects, active routines, and 3D notes remain live on the host.",
            render_telemetry_block(runtime),
            f"Active routines: {self.kit.session.compiler.names()}",
            f"Stored 3D notes: {notes}",
            f"Already completed tool calls (avoid repeating finished steps):\n{_render_history(hist)}",
            "Start with verify_goal_visual() or a zero-tick run_code check, finish remaining work, verify via verify_goal_visual(), and call complete_episode(status=..., report=...).",
        )
        return "\n".join(sections) + "\n"

    def submit_from_thread(self, req: dict[str, Any]) -> dict[str, Any]:
        slot: Future[dict[str, Any]] = Future()
        self._work.put((req, slot))
        return slot.result(timeout=max(5.0, self._cutoff - time.monotonic()))

    def _run_tool_op(self, req: dict[str, Any]) -> dict[str, Any]:
        action_op = req.get("op")
        if action_op == "tools":
            return dict(tools=self.kit.tools.tool_schemas())
        if action_op != "call":
            return dict(error=f"unknown host op {action_op!r}")
        tools_hub = self.kit.tools
        if tools_hub.decisions >= self.max_decisions:
            payload = json.dumps(dict(status="decision_limit_reached", max_decisions=self.max_decisions))
            return dict(ok=False, result=payload, context=render_telemetry_block(self.kit.engine), images=[], episode_done=True)
        return tools_hub.dispatch(
            str(req.get("name") or ""), dict(req.get("arguments") or {}), role=str(req.get("role") or "task"),
        )

    def _episode_done(self) -> bool:
        exec_over = bool(self.kit.engine.executor.episode_over)
        bridge_over = bool(getattr(self.kit.backend, "_episode_over", False))
        return exec_over or bridge_over

    def _drain_pending_failures(self) -> None:
        while True:
            try:
                _req, slot = self._work.get_nowait()
            except queue.Empty:
                return
            if not slot.done():
                slot.set_exception(RuntimeError("agent session ended before request dispatch"))

    def _answer(self, req: dict[str, Any], slot: Future[dict[str, Any]]) -> None:
        try:
            slot.set_result(self._run_tool_op(req))
        except BaseException as err:  # noqa: BLE001
            slot.set_exception(err)

    def _answer_closed(self, _req: dict[str, Any], slot: Future[dict[str, Any]]) -> None:
        if not slot.done():
            slot.set_result(dict(
                ok=False,
                result=json.dumps(dict(status="session_closed", error="episode already finished")),
                context=render_telemetry_block(self.kit.engine),
                images=[],
                episode_done=True,
            ))

    def _pump_until_exit(self, child: subprocess.Popen[bytes]) -> int:
        while True:
            if time.monotonic() >= self._cutoff:
                self._halt_worker(child)
                return -9
            if self.kit.tools.finished or self._episode_done():
                with contextlib.suppress(queue.Empty):
                    self._answer_closed(*self._work.get(timeout=0.05))
                while True:
                    try:
                        self._answer_closed(*self._work.get_nowait())
                    except queue.Empty:
                        break
                return _wait_child_exit(child, lambda: self._halt_worker(child))
            try:
                queued = self._work.get(timeout=0.1)
            except queue.Empty:
                polled = child.poll()
                if polled is not None:
                    return int(polled)
                continue
            self._answer(*queued)

    def _halt_worker(self, child: subprocess.Popen[bytes]) -> None:
        cid = getattr(child, "_e5prit_container", None)
        if cid:
            _relay.remove_relay_container(cid)
        _terminate_child(child)
        home_dir = getattr(child, "_e5prit_codex_home", None)
        if home_dir is not None:
            cred = pathlib.Path(home_dir) / "auth.json"
            if cred.is_file():
                with contextlib.suppress(OSError):
                    cred.unlink()

    def _terminal_reason(
        self, attempt_idx: int, rc: int, exit_info: Optional[Mapping[str, Any]] = None,
    ) -> Optional[str]:
        checks = (
            (self._episode_done(), "episode_over:episode_ended"),
            (bool(self.kit.tools.finished), "finished"),
            (time.monotonic() >= self._cutoff, "wall_timeout"),
            (self.kit.tools.decisions >= self.max_decisions, "decision_limit"),
            (bool((exit_info or {}).get("fatal_error")), f"agent_fatal_error:{rc}"),
            (attempt_idx >= self.max_resumes, f"agent_exited:{rc}"),
        )
        return next((label for cond, label in checks if cond), None)

    def _plan_next_attempt(
        self, attempt_idx: int, rc: int, exit_info: dict[str, Any], wdir: Any,
    ) -> tuple[Optional[str], Optional[pathlib.Path], str]:
        if exit_info["dead_thread"] or not exit_info["thread_id"]:
            self.resumes.append(dict(attempt=attempt_idx + 1, mode="fresh_breakpoint", rc=rc, reason=exit_info.get("error")))
            return None, None, self.breakpoint_prompt()
        tid = exit_info["thread_id"]
        self.resumes.append(dict(attempt=attempt_idx + 1, mode="resume", thread_id=tid, rc=rc))
        next_dir = pathlib.Path(wdir) if wdir is not None else None
        return tid, next_dir, "Resume from live scene state, inspect with verify_goal_visual(), and call complete_episode(status=..., report=...)."

    def run(
        self, launch_fn: Callable[[str, Optional[str], Optional[pathlib.Path]], subprocess.Popen[bytes]],
    ) -> dict[str, Any]:
        """Execute one supervised episode loop with thread failover on expiry."""
        t_start = time.monotonic()
        self._cutoff = t_start + self.wall_seconds
        tid: Optional[str] = None
        prior_dir: Optional[pathlib.Path] = None
        cur_prompt = self.initial_prompt()
        stop_tag = "completed"
        try:
            for attempt_idx in range(self.max_resumes + 1):
                if self._episode_done():
                    stop_tag = "episode_over:episode_ended"
                    break
                self._drain_pending_failures()
                child = launch_fn(cur_prompt, tid, prior_dir)
                rc = self._pump_until_exit(child)
                log_thr = getattr(child, "_e5prit_log_thread", None)
                if log_thr is not None:
                    log_thr.join(timeout=5.0)
                self._halt_worker(child)

                wdir = getattr(child, "_e5prit_workdir", None)
                sess_home = getattr(child, "_e5prit_codex_home", None)
                if wdir is not None:
                    with contextlib.suppress(OSError):
                        usage_snap = collect_codex_session_usage(
                            pathlib.Path(sess_home) if sess_home is not None else None,
                            pathlib.Path(wdir) / "codex.jsonl",
                        )
                        (pathlib.Path(wdir) / "codex_usage.json").write_text(
                            json.dumps(usage_snap, indent=2) + "\n", encoding="utf-8",
                        )
                byte_off = int(getattr(child, "_e5prit_log_offset", 0) or 0)
                exit_info = (
                    extract_session_outcome(pathlib.Path(wdir) / "codex.jsonl", byte_off)
                    if wdir is not None
                    else dict(thread_id=None, dead_thread=False, fatal_error=False, error=None, model_meta={})
                )
                model_meta = exit_info.get("model_meta")
                if model_meta:
                    self.kit.recorder.record_private_audit("agent_model_metadata", attempt=attempt_idx, **model_meta)
                term = self._terminal_reason(attempt_idx, rc, exit_info)
                if term is not None:
                    stop_tag = term
                    break
                tid, prior_dir, cur_prompt = self._plan_next_attempt(attempt_idx, rc, exit_info, wdir)
        finally:
            self._drain_pending_failures()

        return dict(
            stop_reason=stop_tag, finish_report=self.kit.tools.finish_report,
            agent_resumes=list(self.resumes),
            decisions=dict(task=self.kit.tools.decisions, cap=self.max_decisions),
            budget=self.kit.backend.budget().as_dict(),
            wall_seconds=round(time.monotonic() - t_start, 2),
            executions=self.kit.session.executions,
        )


@dataclasses.dataclass
class _SessionDirs:
    sock_dir: str
    socket_path: str
    stage_root: pathlib.Path
    home_tmp: tempfile.TemporaryDirectory[str]
    agent_cwd_tmp: tempfile.TemporaryDirectory[str]


def _make_runtime_dirs() -> _SessionDirs:
    shm = pathlib.Path("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir())
    uid, pid = os.getuid(), os.getpid()
    sock_base = shm / f"e5prit_rua-sock-{uid}"
    sock_base.mkdir(mode=0o711, exist_ok=True)
    _set_perm(sock_base, 0o711)
    sock_dir = tempfile.mkdtemp(prefix=f"{pid}-", dir=sock_base)
    _set_perm(sock_dir, 0o711)

    stage_root = shm / f"e5prit_rua-stage-{uid}"
    stage_root.mkdir(mode=0o711, exist_ok=True)
    _set_perm(stage_root, 0o711)
    home_tmp = tempfile.TemporaryDirectory(dir=stage_root, prefix=f"home-{pid}-")
    _set_perm(home_tmp.name, 0o711)
    agent_cwd_tmp = tempfile.TemporaryDirectory(dir=stage_root, prefix=f"ws-{uuid.uuid4().hex[:12]}-")
    _set_perm(agent_cwd_tmp.name, 0o700)
    return _SessionDirs(sock_dir, os.path.join(sock_dir, "e5prit_rua.sock"), stage_root, home_tmp, agent_cwd_tmp)


def _open_traversal(path: pathlib.Path) -> None:
    root_anchor = pathlib.Path(path.anchor)
    for node in (path, *path.parents):
        if node == root_anchor:
            break
        with contextlib.suppress(OSError):
            _set_perm(node, os.stat(node).st_mode | 0o111)


def _start_proxy_and_relay(
    iso_cfg: dict[str, Any], config: dict[str, Any], run_label: str,
) -> tuple[_relay.AllowlistRelay, Optional[str], str]:
    upstream = _relay.parse_upstream_proxy(iso_cfg.get("upstream_proxy"))
    host_ip = _host_ipv4()
    spec_hosts = (config.get("model_spec") or {}).get("allowed_hosts")
    allowed = iso_cfg.get("allowed_hosts") or spec_hosts or _relay.ALLOWED_HOSTS
    proxy = _relay.AllowlistRelay(bind_host=host_ip, upstream_proxy=upstream, allowed_hosts=allowed)
    inner_net = iso_cfg.get("internal_network")
    if not inner_net:
        ensure_docker_network(str(iso_cfg.get("network", "e5prit_rua-agent")), internal=False)
        return proxy, None, proxy.url
    outbound = str(iso_cfg.get("network", "e5prit_rua-outbound"))
    ensure_docker_network(outbound, internal=False)
    ensure_docker_network(str(inner_net), internal=True)
    relay_cid = f"e5prit_rua-relay-{os.getpid()}"
    addr = _relay.launch_relay_container(
        relay_cid, image=str(iso_cfg["image"]), internal_net=str(inner_net), outbound_net=outbound,
        target=(host_ip, proxy.server_port), labels={"e5prit_rua.core.run": run_label},
    )
    return proxy, relay_cid, f"http://{proxy.credentials}@{addr}"


def _build_codex_cmd(
    *, is_docker: bool, codex_bin: str, ws_root: pathlib.Path, mcp_py: str, mcp_pp: str,
    mcp_sock: str, tool_timeout: int, cfg_model: Any, cfg_effort: Any,
    extra_args: Sequence[str], resume_tid: Optional[str],
) -> list[str]:
    base = (
        ["codex", "exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "--json", "-C", "/workspace"]
        if is_docker
        else [codex_bin, "exec", "--skip-git-repo-check", "--json", "-C", str(ws_root), "--sandbox", "read-only"]
    )
    gw_args = json.dumps(["-m", "e5prit_rua.core.link.mcp_gateway", "--socket", mcp_sock, "--role", "task", "--timeout", str(tool_timeout + 60)])
    toml_opts = (
        f'mcp_servers.e5prit_rua.command="{mcp_py}"',
        f"mcp_servers.e5prit_rua.args={gw_args}",
        f'mcp_servers.e5prit_rua.env={{PYTHONPATH="{mcp_pp}"}}',
        f"mcp_servers.e5prit_rua.tool_timeout_sec={tool_timeout}",
        "mcp_servers.e5prit_rua.startup_timeout_sec=180",
        'mcp_servers.e5prit_rua.default_tools_approval_mode="approve"',
        "mcp_servers.e5prit_rua.supports_parallel_tool_calls=false",
        *(f"features.{flag}=false" for flag in DISABLED_AGENT_TOOL_FEATURES),
    )
    cmd = base + [tok for opt in toml_opts for tok in ("-c", opt)]
    if cfg_model:
        cmd.extend(["-m", str(cfg_model)])
    if cfg_effort:
        cmd.extend(["-c", f'model_reasoning_effort="{cfg_effort}"'])
    cmd.extend(extra_args)
    cmd.extend(["resume", resume_tid, "-"] if resume_tid else ["-"])
    return cmd


def _spawn_process(
    cmd: list[str], *, prompt: str, workdir: pathlib.Path, sess_home: pathlib.Path,
    is_docker: bool, cid: Optional[str], is_resume: bool,
    proc_cwd: Optional[pathlib.Path] = None,
) -> subprocess.Popen[bytes]:
    log_file = workdir / "codex.jsonl"
    offset = log_file.stat().st_size if (is_resume and log_file.is_file()) else 0
    fh = log_file.open("ab" if is_resume else "wb")
    (workdir / "prompt.md").write_text(prompt, encoding="utf-8")
    proc_env = os.environ.copy()
    if not is_docker:
        proc_env["CODEX_HOME"] = str(sess_home)
    try:
        child = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, env=proc_env, cwd=proc_cwd or workdir,
        )
    except BaseException:
        fh.close()
        raise
    child._e5prit_log_offset = offset  # type: ignore[attr-defined]
    child._e5prit_workdir = workdir  # type: ignore[attr-defined]
    child._e5prit_codex_home = sess_home  # type: ignore[attr-defined]
    child._e5prit_container = cid  # type: ignore[attr-defined]
    pump = threading.Thread(target=_copy_pipe_to_file, args=(child.stdout, fh), daemon=True)
    pump.start()
    child._e5prit_log_thread = pump  # type: ignore[attr-defined]
    pipe_in = child.stdin
    if pipe_in is not None:
        pipe_in.write(prompt.encode("utf-8"))
        pipe_in.close()
    return child


def _maybe_wire_critic(
    kit: SessionBundle, config: dict[str, Any], switches: dict[str, Any],
    run_path: pathlib.Path, home_src: pathlib.Path, stage_root: pathlib.Path,
    is_docker: bool, iso_cfg: dict[str, Any], proxy_url: str,
    cfg_model: Any, codex_bin: str, recorder: _art.TelemetryLogger,
    *, critic_executor_fn: Any = None,
) -> None:
    c_cfg = dict(config.get("critic") or {})
    if not (bool(c_cfg.get("enabled", True)) and not bool(switches.get("critic.disabled", False))):
        return
    if kit.engine.visual_critic is not None:
        return
    kit.engine.visual_critic = VisualAuditAgent(
        run_dir=run_path, home_source=home_src, stage_root=stage_root, contained=is_docker,
        iso=iso_cfg, proxy_url=proxy_url, model_name=c_cfg.get("model") or cfg_model,
        effort=str(c_cfg.get("effort") or "high"), binary=codex_bin,
        timeout_sec=float(c_cfg.get("timeout_sec", 300.0)), prepare_home_fn=prepare_session_home,
        recorder=recorder, harness_dir=kit.engine.harness_dir, exec_fn=critic_executor_fn,
    )


def _finalize_hold_ticks(
    task_env: Any, backend: EnvInterface, kit: SessionBundle, outcome: Optional[dict[str, Any]],
) -> None:
    ready = task_env is not None and hasattr(backend, "hold_until_end") and not kit.engine.executor.episode_over
    if not ready:
        return
    held = 0
    with contextlib.suppress(Exception):
        held = backend.hold_until_end()
    if isinstance(outcome, dict):
        outcome["held_ticks_at_end"] = held


def _cleanup_resources(
    kit: SessionBundle, dirs: _SessionDirs, mcp_tmp: Optional[tempfile.TemporaryDirectory[str]],
    relay_cid: Optional[str], proxy: Optional[_relay.AllowlistRelay],
    owns_backend: bool, backend: EnvInterface,
) -> None:
    kit.cleanup_episode_local()
    dirs.home_tmp.cleanup()
    dirs.agent_cwd_tmp.cleanup()
    if mcp_tmp is not None:
        mcp_tmp.cleanup()
    if relay_cid is not None:
        _relay.remove_relay_container(relay_cid)
    if proxy is not None:
        proxy.shutdown()
        proxy.server_close()
    shutil.rmtree(dirs.sock_dir, ignore_errors=True)
    if owns_backend:
        backend.close()


def _resolve_backend(backend: Optional[EnvInterface], task_env: Any) -> tuple[EnvInterface, bool]:
    if backend is not None:
        return backend, False
    raise ValueError("an explicit backend is required")


def _run_with_ipc(
    bridge_srv: UdsBridgeServer, orch: EpisodeOrchestrator,
    launch_fn: Callable[[str, Optional[str], Optional[pathlib.Path]], subprocess.Popen[bytes]],
    task_env: Any, backend: EnvInterface, kit: SessionBundle,
) -> dict[str, Any]:
    bridge_srv.start()
    outcome: Optional[dict[str, Any]] = None
    try:
        outcome = orch.run(launch_fn)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        bridge_srv.shutdown()
        bridge_srv.server_close()
        _finalize_hold_ticks(task_env, backend, kit, outcome)
    return outcome


def execute_episode_session(
    config: dict[str, Any], run_dir: pathlib.Path, task_env: Any = None, *,
    backend: Optional[EnvInterface] = None, segmenter: Any = None, depth_source: Any = None,
    wam_provider: Any = None, critic_executor_fn: Any = None,
) -> dict[str, Any]:
    """Run one hosted episode backed by a live simulator handle or EnvInterface."""
    active_backend, owns_backend = _resolve_backend(backend, task_env)
    run_path = pathlib.Path(run_dir)
    recorder = _art.TelemetryLogger(run_path)
    recorder.write_json("config.json", config)
    kit = build_session(
        config, run_path, backend=active_backend, segmenter=segmenter,
        depth_source=depth_source, recorder=recorder, wam_provider=wam_provider,
    )

    agent_cfg, switches, limits = dict(config.get("agent") or {}), dict(config.get("switches") or {}), dict(config.get("limits") or {})
    cfg_model = agent_cfg.get("model") or switches.get("agent.model")
    cfg_effort = agent_cfg.get("effort") or switches.get("agent.effort")
    iso_cfg = dict(agent_cfg.get("isolation") or {})
    is_docker = iso_cfg.get("kind") == "docker"
    dirs = _make_runtime_dirs()
    mcp_tmp: Optional[tempfile.TemporaryDirectory[str]] = None
    proxy: Optional[_relay.AllowlistRelay] = None
    relay_cid: Optional[str] = None
    try:
        proxy_url = ""
        if is_docker:
            mcp_tmp = tempfile.TemporaryDirectory(dir=dirs.stage_root, prefix=f"mcp-{os.getpid()}-")
            stage_gateway_bundle(pathlib.Path(mcp_tmp.name))
            # Permit container bind mounts to traverse ancestor directories.
            _open_traversal(kit.workspace.root)
            proxy, relay_cid, proxy_url = _start_proxy_and_relay(iso_cfg, config, run_path.name)

        home_src = resolve_codex_home_source(agent_cfg)
        tool_timeout = int(agent_cfg.get("tool_timeout_sec", limits.get("wall_seconds", 10800)))
        codex_bin = str(agent_cfg.get("binary", "codex"))
        py_bin = str(agent_cfg.get("python", os.environ.get("E5PRIT_RUA_PYTHON", "python3")))
        py_path = str(agent_cfg.get("pythonpath", pathlib.Path(__file__).resolve().parents[3]))
        extra_args = list(agent_cfg.get("extra_args") or [])
        seq_box = {"n": 0}

        _maybe_wire_critic(
            kit, config, switches, run_path, home_src, pathlib.Path(dirs.home_tmp.name),
            is_docker, iso_cfg, proxy_url, cfg_model, codex_bin, recorder,
            critic_executor_fn=critic_executor_fn,
        )

        def launch(prompt: str, resume_tid: Optional[str], prev_dir: Optional[pathlib.Path]) -> subprocess.Popen[bytes]:
            seq_box["n"] += 1
            wdir = prev_dir if (resume_tid and prev_dir) else (run_path / f"agent-{seq_box['n']:02d}-task")
            wdir.mkdir(parents=True, exist_ok=True)
            sess_home = prepare_session_home(home_src, pathlib.Path(dirs.home_tmp.name) / wdir.name, contained=is_docker)
            mcp_sock, mcp_py, mcp_pp = (
                (f"/run/e5prit_rua/{os.path.basename(dirs.socket_path)}", "python3", "/opt/e5prit_rua/src")
                if is_docker
                else (dirs.socket_path, py_bin, py_path)
            )
            agent_cwd = pathlib.Path(dirs.agent_cwd_tmp.name)
            argv = _build_codex_cmd(
                is_docker=is_docker, codex_bin=codex_bin,
                ws_root=kit.workspace.root if is_docker else agent_cwd,
                mcp_py=mcp_py, mcp_pp=mcp_pp,
                mcp_sock=mcp_sock, tool_timeout=tool_timeout, cfg_model=cfg_model, cfg_effort=cfg_effort,
                extra_args=extra_args, resume_tid=resume_tid,
            )
            cid: Optional[str] = None
            if is_docker:
                assert mcp_tmp is not None
                cid = f"e5prit_rua-codex-{os.getpid()}-{seq_box['n']}"
                argv = build_docker_command(
                    iso_cfg, argv, name=cid, run_name=run_path.name, workspace=kit.workspace.root,
                    home=sess_home, socket_dir=dirs.sock_dir, mcp_bundle_dir=pathlib.Path(mcp_tmp.name), proxy_url=proxy_url,
                )
            return _spawn_process(
                argv, prompt=prompt, workdir=wdir, sess_home=sess_home,
                is_docker=is_docker, cid=cid, is_resume=bool(resume_tid),
                proc_cwd=wdir if is_docker else agent_cwd,
            )

        orch = EpisodeOrchestrator(
            kit, wall_seconds=float(limits.get("wall_seconds", 10800.0)),
            max_decisions=int(limits.get("max_task_decisions", 400)), max_resumes=int(limits.get("max_resumes", 8)),
        )
        bridge_srv = UdsBridgeServer(dirs.socket_path, orch, mode=0o666 if is_docker else 0o600)
        summary = _run_with_ipc(bridge_srv, orch, launch, task_env, active_backend, kit)
        episode_usage = _aggregate_episode_token_usage(run_path)
        with contextlib.suppress(OSError):
            (run_path / "token_usage.json").write_text(json.dumps(episode_usage, indent=2) + "\n", encoding="utf-8")
        if isinstance(summary, dict):
            summary["token_usage"] = episode_usage
        kit.cleanup_episode_local()
        summary["episode_local_cleaned"] = True
        recorder.write_json("result.json", summary)
        return summary
    finally:
        with contextlib.suppress(Exception):
            if not (run_path / "token_usage.json").is_file():
                ep_usage = _aggregate_episode_token_usage(run_path)
                (run_path / "token_usage.json").write_text(json.dumps(ep_usage, indent=2) + "\n", encoding="utf-8")
        _cleanup_resources(kit, dirs, mcp_tmp, relay_cid, proxy, owns_backend, active_backend)
