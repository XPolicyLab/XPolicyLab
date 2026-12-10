"""Isolated episode host managing main-thread simulation dispatch, Docker containment,
allowlisted Codex sessions, and instant byte-offset dead-thread failover."""

from __future__ import annotations

from concurrent.futures import Future
import json
import os
from pathlib import Path
import queue
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Optional

from knowin_agent.agents.context import build_system_prompt, format_live_context
from knowin_agent.agents.visual_critic import CodexVisualCritic
from knowin_agent.assembly import EpisodeKit, assemble
from knowin_agent.backends.base import RobotBackend
from knowin_agent.bridge.model_proxy import ALLOWED_HOSTS, ModelProxy, resolve_upstream_proxy, start_relay, stop_relay
from knowin_agent.core.recorder import RunRecorder, json_safe

DEAD_THREAD_MARKERS = (
    "no rollout found for thread id",
    "thread/resume",
    "rollout not found",
    "session not found",
    "exceeded maximum number of images",
    "maximum number of images",
    "too many images",
    "context_length_exceeded",
    "context window",
)
SESSION_CONFIG_HEADER = 'cli_auth_credentials_store = "file"\nweb_search = "disabled"\n'
DISABLED_CODEX_FEATURES = (
    "apps",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "computer_use",
    "image_generation",
    "in_app_browser",
    "plugins",
    "remote_plugin",
    "plugin_sharing",
    "skill_mcp_dependency_install",
    "workspace_dependencies",
)
ALLOWED_TOP_KEYS = frozenset({"model", "model_provider", "model_reasoning_effort", "openai_base_url", "model_catalog_json"})
ALLOWED_PROVIDER_KEYS = frozenset({"name", "base_url", "wire_api", "env_key", "query_params", "http_headers", "requires_openai_auth", "supports_websockets"})


def is_dead_thread_error(text: str) -> bool:
    low = str(text).lower()
    return any(marker in low for marker in DEAD_THREAD_MARKERS)


def sanitize_codex_config(raw_toml: str) -> str:
    """Strict allowlist TOML filter preserving only provider routing and disabling external tools."""
    top_lines: list[str] = []
    sec_lines: list[str] = []
    section = ""
    for line in raw_toml.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1].strip()
            if section.startswith("model_providers."):
                sec_lines.append(f"[{section}]")
            continue
        if "=" not in s:
            continue
        key = s.split("=", 1)[0].strip()
        if not section and key in ALLOWED_TOP_KEYS:
            top_lines.append(line)
        elif section.startswith("model_providers.") and key in ALLOWED_PROVIDER_KEYS:
            sec_lines.append(line)
    features = "[features]\n" + "".join(f"{feat} = false\n" for feat in DISABLED_CODEX_FEATURES)
    body = "\n".join([*top_lines, *sec_lines]).strip()
    return SESSION_CONFIG_HEADER + ((body + "\n\n") if body else "\n") + features


def prepare_session_home(source: Path, target: Path, *, contained: bool = False) -> Path:
    """Allowlisted private CODEX_HOME containing ONLY auth.json and sanitized config.toml."""
    dir_mode = 0o777 if contained else 0o700
    file_mode = 0o644 if contained else 0o600
    target.mkdir(mode=dir_mode, parents=True, exist_ok=True)
    os.chmod(target, dir_mode)
    auth_src = source / "auth.json"
    if auth_src.is_file():
        shutil.copy2(auth_src, target / "auth.json")
        os.chmod(target / "auth.json", file_mode)
    for meta_fn in ("models_cache.json", "model_catalog.json"):
        meta_src = source / meta_fn
        if meta_src.is_file():
            shutil.copy2(meta_src, target / meta_fn)
            os.chmod(target / meta_fn, file_mode)
    cfg_src = source / "config.toml"
    raw_cfg = cfg_src.read_text(encoding="utf-8") if cfg_src.is_file() else ""
    (target / "config.toml").write_text(sanitize_codex_config(raw_cfg), encoding="utf-8")
    os.chmod(target / "config.toml", file_mode)
    return target


def stage_mcp_client_bundle(stage_dir: Path) -> Path:
    """Stage ONLY the 3 stdlib MCP bridge files so containers NEVER mount the repository root."""
    pkg_root = Path(__file__).resolve().parents[1]
    dst_pkg = stage_dir / "knowin_agent"
    dst_bridge = dst_pkg / "bridge"
    dst_bridge.mkdir(mode=0o755, parents=True, exist_ok=True)
    os.chmod(stage_dir, 0o755)
    os.chmod(dst_pkg, 0o755)
    os.chmod(dst_bridge, 0o755)
    for src, dst in (
        (pkg_root / "__init__.py", dst_pkg / "__init__.py"),
        (pkg_root / "bridge" / "__init__.py", dst_bridge / "__init__.py"),
        (pkg_root / "bridge" / "mcp.py", dst_bridge / "mcp.py"),
    ):
        shutil.copy2(src, dst)
        os.chmod(dst, 0o644)
    return stage_dir


def _host_ip() -> str:
    return subprocess.check_output(["hostname", "-I"], text=True, timeout=5).split()[0]


def ensure_docker_network(network: str, *, internal: bool = False) -> None:
    insp = subprocess.run(
        ["docker", "network", "inspect", "-f", "{{.Internal}}", network],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if insp.returncode == 0:
        is_int = insp.stdout.strip().lower() == "true"
        if internal and not is_int:
            raise RuntimeError(f"Docker network {network!r} exists without --internal isolation")
        return
    cmd = ["docker", "network", "create", "--driver", "bridge"]
    if internal:
        cmd.append("--internal")
    cmd.append(network)
    created = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if created.returncode != 0:
        raise RuntimeError(f"cannot create Docker network {network!r}: {created.stderr.strip()}")


def build_docker_command(
    iso: dict[str, Any],
    inner: list[str],
    *,
    name: str,
    run_name: str,
    workspace: Optional[Path],
    home: Path,
    socket_dir: str,
    mcp_bundle_dir: Path,
    proxy_url: str,
) -> list[str]:
    mounts: list[str] = []
    if workspace is not None:
        ws = Path(workspace).resolve()
        mounts += ["--mount", f"type=bind,src={ws},dst=/workspace,readonly"]
        scratch = ws / "scratch"
        if scratch.is_dir():
            try:
                os.chmod(scratch, 0o777)
            except OSError:
                pass
            mounts += ["--mount", f"type=bind,src={scratch.resolve()},dst=/workspace/scratch"]
    mounts += [
        "--mount", f"type=bind,src={Path(home).resolve()},dst=/home/agent/.codex",
        "--mount", f"type=bind,src={socket_dir},dst=/run/knowin_agent,readonly",
        "--mount", f"type=bind,src={Path(mcp_bundle_dir).resolve()},dst=/opt/knowin_agent/src,readonly",
    ]
    vendor = iso.get("codex_vendor") or os.environ.get("KNOWIN_AGENT_CODEX_VENDOR")
    if vendor and Path(vendor).is_dir():
        mounts += ["--mount", f"type=bind,src={Path(vendor).resolve()},dst=/opt/codex,readonly"]
    env = {
        "HOME": "/home/agent",
        "CODEX_HOME": "/home/agent/.codex",
        "CODEX_CI": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TERM": "xterm-256color",
        "PATH": "/opt/codex/bin:/opt/codex/codex-path:/usr/local/bin:/usr/bin:/bin",
        "HTTPS_PROXY": proxy_url,
        "HTTP_PROXY": proxy_url,
        "NO_PROXY": "localhost,127.0.0.1,::1",
    }
    net = iso.get("internal_network") or iso.get("network", "knowin_agent-internal")
    return [
        "docker", "run", "--rm", "-i", "--init", "--read-only",
        "--tmpfs", "/tmp:mode=1777", "--user", "0:0",
        "--workdir", "/workspace" if workspace is not None else "/tmp",
        *[tok for k, v in env.items() for tok in ("--env", f"{k}={v}")],
        "--network", str(net),
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", str(int(iso.get("pids", 512))),
        "--memory", f"{int(iso.get('memory_mb', 8192))}m",
        "--cpus", str(iso.get("cpus", 4)),
        "--label", f"knowin_agent.run={run_name}",
        "--name", name,
        *mounts,
        str(iso["image"]),
        *inner,
    ]


def parse_incremental_codex_log(log_path: Path, offset: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Read ONLY bytes written since ``offset`` so stale events from prior runs are ignored."""
    if not log_path.is_file():
        return [], []
    with log_path.open("rb") as fh:
        if offset > 0:
            fh.seek(offset)
        text = fh.read().decode("utf-8", errors="replace")
    events: list[dict[str, Any]] = []
    plain: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                events.append(obj)
                continue
        except ValueError:
            pass
        plain.append(s)
    return events, plain


def extract_session_outcome(log_path: Path, offset: int) -> dict[str, Any]:
    """Inspect incremental Codex log slice for thread_id, model metadata, and dead-thread errors."""
    events, plain = parse_incremental_codex_log(log_path, offset)
    thread_id: Optional[str] = None
    dead_thread = any(is_dead_thread_error(line) for line in plain)
    model_meta: dict[str, Any] = {}
    error_text: Optional[str] = None
    for ev in events:
        etype = ev.get("type")
        if etype == "thread.started" and ev.get("thread_id"):
            thread_id = str(ev["thread_id"])
        if ev.get("model"):
            model_meta["model"] = ev["model"]
        if etype in ("error", "turn.failed"):
            msg = str(ev.get("message") or ev.get("error") or ev)
            error_text = msg
            if is_dead_thread_error(msg):
                dead_thread = True
    if dead_thread:
        thread_id = None
    return {
        "thread_id": thread_id,
        "dead_thread": dead_thread,
        "error": error_text or (plain[-1] if plain else None),
        "model_meta": model_meta,
    }


def _pump_stdout_to_file(stream, log_file) -> None:
    try:
        for raw in stream:
            log_file.write(raw)
            log_file.flush()
    except OSError:
        pass
    finally:
        try:
            log_file.close()
        except OSError:
            pass


class _SocketHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        # Never drop an active persistent MCP bridge socket during long model reasoning turns;
        # episode wall-clock deadline is enforced by EpisodeHost._drain_main_queue_until_exit.
        self.request.settimeout(None)
        for line in self.rfile:
            if not line.strip():
                continue
            try:
                req = json.loads(line.decode("utf-8"))
                resp = self.server.host.submit_from_thread(req)  # type: ignore[attr-defined]
            except Exception as exc:  # noqa: BLE001
                resp = {"error": f"{type(exc).__name__}: {exc}"}
            self.wfile.write(json.dumps(resp, default=str).encode("utf-8") + b"\n")
            self.wfile.flush()


class HostServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str, host: "EpisodeHost", mode: int = 0o600) -> None:
        if os.path.exists(path):
            os.unlink(path)
        super().__init__(path, _SocketHandler)
        os.chmod(path, mode)
        self.host = host

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.serve_forever, daemon=True)
        t.start()
        return t


class EpisodeHost:
    """Main-thread tool dispatcher + bounded-deadline Codex process supervisor."""

    def __init__(
        self,
        kit: EpisodeKit,
        *,
        wall_seconds: float = 10800.0,
        max_decisions: int = 400,
        max_resumes: int = 8,
    ) -> None:
        self.kit = kit
        self.wall_seconds = float(wall_seconds)
        self.max_decisions = int(max_decisions)
        self.max_resumes = int(max_resumes)
        self._work_q: queue.Queue[tuple[dict[str, Any], Future]] = queue.Queue()
        self._deadline: float = time.monotonic() + self.wall_seconds
        self.resumes: list[dict[str, Any]] = []

    def initial_prompt(self) -> str:
        return build_system_prompt(self.kit.runtime)

    def breakpoint_prompt(self) -> str:
        """Compact fresh-thread continuation prompt used immediately after dead-thread/image-cap failover."""
        rt = self.kit.runtime
        skills = self.kit.session.compiler.names()
        mem = rt.memory.summary()
        recent = list(getattr(self.kit.tools, "history", [])[-12:])
        if not recent and getattr(rt, "run_dir", None):
            tc_path = Path(rt.run_dir) / "tool_calls.jsonl"
            if tc_path.is_file():
                try:
                    raw_lines = [ln for ln in tc_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                    start_idx = max(1, len(raw_lines) - 11)
                    for offset_i, ln in enumerate(raw_lines[-12:]):
                        ev = json.loads(ln)
                        res = ev.get("result")
                        brief = ""
                        if isinstance(res, dict):
                            brief = str(res.get("stdout") or res.get("error") or res.get("status") or "").strip().replace("\n", " ")[:120]
                        recent.append(
                            {
                                "n": start_idx + offset_i,
                                "tool": ev.get("tool", "?"),
                                "ok": ev.get("ok", True),
                                "ticks": f"{ev.get('tick_before', 0)}->{ev.get('tick_after', 0)}",
                                "brief": brief,
                            }
                        )
                except (OSError, ValueError):
                    pass
        hist_lines = [
            f"  #{h['n']} {h['tool']} ok={h['ok']} ticks={h['ticks']}" + (f" | {h['brief']}" if h.get("brief") else "")
            for h in recent
        ]
        history_text = "\n".join(hist_lines) if hist_lines else "  (none)"
        return (
            f"{build_system_prompt(rt)}\n"
            "## Continuation Breakpoint\n"
            "The previous agent thread rotated (session expired or per-request image/context limit reached).\n"
            "All live robot state, held objects, registered skills, and 3D memory are intact on the host.\n"
            f"{format_live_context(rt)}\n"
            f"Registered episode skills: {skills}\n"
            f"Remembered 3D references: {json.dumps(json_safe(mem), ensure_ascii=False)}\n"
            f"Recent tool history (already executed — do NOT redo completed subtasks):\n{history_text}\n"
            "First inspect the current live scene via compare_with_demo_goal() or a 0-tick exec, then complete "
            "any remaining requirements, visually verify with compare_with_demo_goal(), and call finish.\n"
        )

    def _handle_on_main_thread(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        if op == "tools":
            return {"tools": self.kit.tools.tool_schemas()}
        if op == "call":
            if self.kit.tools.decisions >= self.max_decisions:
                return {
                    "ok": False,
                    "result": json.dumps({"status": "decision_limit_reached", "max_decisions": self.max_decisions}),
                    "context": format_live_context(self.kit.runtime),
                    "images": [],
                    "episode_done": True,
                }
            return self.kit.tools.dispatch(
                str(req.get("name") or ""),
                dict(req.get("arguments") or {}),
                role=str(req.get("role") or "task"),
            )
        return {"error": f"unknown host op {op!r}"}

    def submit_from_thread(self, req: dict[str, Any]) -> dict[str, Any]:
        fut: Future = Future()
        self._work_q.put((req, fut))
        rem = max(5.0, self._deadline - time.monotonic())
        return fut.result(timeout=rem)

    def _reject_stale_requests(self) -> None:
        """Fail requests left by an exited session so they never execute inside the next one."""
        while True:
            try:
                _req, fut = self._work_q.get_nowait()
            except queue.Empty:
                return
            if not fut.done():
                fut.set_exception(RuntimeError("agent session ended before this request was handled"))

    def _is_episode_over(self) -> bool:
        return bool(self.kit.runtime.executor.episode_over or getattr(self.kit.backend, "_episode_over", False))

    def _drain_main_queue_until_exit(self, proc: subprocess.Popen) -> int:
        while True:
            rem = self._deadline - time.monotonic()
            if rem <= 0:
                self._stop_process(proc)
                return -9
            if self.kit.tools.finished or self._is_episode_over():
                # Drain any immediate final response then wait briefly for clean exit.
                try:
                    req, fut = self._work_q.get(timeout=0.05)
                except queue.Empty:
                    pass
                else:
                    try:
                        fut.set_result(self._handle_on_main_thread(req))
                    except BaseException as exc:  # noqa: BLE001
                        fut.set_exception(exc)
                if proc.poll() is not None:
                    return int(proc.returncode)
                try:
                    return int(proc.wait(timeout=5.0))
                except subprocess.TimeoutExpired:
                    self._stop_process(proc)
                    return 0
            try:
                req, fut = self._work_q.get(timeout=0.1)
            except queue.Empty:
                if proc.poll() is not None:
                    return int(proc.returncode)
                continue
            try:
                res = self._handle_on_main_thread(req)
                fut.set_result(res)
            except BaseException as exc:  # noqa: BLE001
                fut.set_exception(exc)

    def _stop_process(self, proc: subprocess.Popen) -> None:
        container = getattr(proc, "knowin_agent_container", None)
        if container:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=15)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        # Scrub private auth copy immediately on session end.
        home = getattr(proc, "knowin_agent_codex_home", None)
        if home is not None:
            auth = Path(home) / "auth.json"
            if auth.is_file():
                try:
                    auth.unlink()
                except OSError:
                    pass

    def run(
        self,
        launch_fn: Callable[[str, Optional[str], Optional[Path]], subprocess.Popen],
    ) -> dict[str, Any]:
        """Supervise Codex session on main thread with instant dead-thread breakpoint recovery."""
        self._deadline = time.monotonic() + self.wall_seconds
        started = time.monotonic()
        active_thread: Optional[str] = None
        active_workdir: Optional[Path] = None
        prompt = self.initial_prompt()
        stop_reason = "completed"

        try:
            for attempt in range(self.max_resumes + 1):
                if self._is_episode_over():
                    stop_reason = "episode_over:episode_ended"
                    break
                self._reject_stale_requests()
                proc = launch_fn(prompt, active_thread, active_workdir)
                rc = self._drain_main_queue_until_exit(proc)
                log_thread = getattr(proc, "knowin_agent_log_thread", None)
                if log_thread is not None:
                    log_thread.join(timeout=5.0)
                self._stop_process(proc)

                workdir = getattr(proc, "knowin_agent_workdir", None)
                offset = int(getattr(proc, "knowin_agent_log_offset", 0) or 0)
                outcome = (
                    extract_session_outcome(Path(workdir) / "codex.jsonl", offset)
                    if workdir is not None
                    else {"thread_id": None, "dead_thread": False, "error": None, "model_meta": {}}
                )
                if outcome.get("model_meta"):
                    self.kit.recorder.record_private_audit("agent_model_metadata", attempt=attempt, **outcome["model_meta"])

                if self._is_episode_over():
                    stop_reason = "episode_over:episode_ended"
                    break
                if self.kit.tools.finished:
                    stop_reason = "finished"
                    break
                if time.monotonic() >= self._deadline:
                    stop_reason = "wall_timeout"
                    break
                if self.kit.tools.decisions >= self.max_decisions:
                    stop_reason = "decision_limit"
                    break
                if attempt >= self.max_resumes:
                    stop_reason = f"agent_exited:{rc}"
                    break

                # Instant dead-thread detection: discard stale thread_id and start fresh breakpoint thread immediately!
                if outcome["dead_thread"] or not outcome["thread_id"]:
                    self.resumes.append(
                        {"attempt": attempt + 1, "mode": "fresh_breakpoint", "rc": rc, "reason": outcome.get("error")}
                    )
                    active_thread = None
                    active_workdir = None
                    prompt = self.breakpoint_prompt()
                else:
                    self.resumes.append(
                        {"attempt": attempt + 1, "mode": "resume", "thread_id": outcome["thread_id"], "rc": rc}
                    )
                    active_thread = outcome["thread_id"]
                    active_workdir = Path(workdir) if workdir is not None else None
                    prompt = "Continue the episode from the current state, verify visually with compare_with_demo_goal(), and call finish."
        finally:
            self._reject_stale_requests()

        return {
            "stop_reason": stop_reason,
            "finish_report": self.kit.tools.finish_report,
            "agent_resumes": list(self.resumes),
            "decisions": {"task": self.kit.tools.decisions, "cap": self.max_decisions},
            "budget": self.kit.backend.budget().as_dict(),
            "wall_seconds": round(time.monotonic() - started, 2),
            "executions": self.kit.session.executions,
        }


def run_hosted_episode(
    config: dict[str, Any],
    run_dir: Path,
    task_env: Any = None,
    *,
    backend: Optional[RobotBackend] = None,
) -> dict[str, Any]:
    """Run one complete zero-knowledge hosted episode (compatible with both deploy.py & cleanroom_runner.py)."""
    owned_backend = backend is None
    if backend is None:
        if task_env is None:
            raise ValueError("either task_env or backend must be supplied")
        from knowin_agent.backends.robodojo.official import OfficialRoboDojoBackend

        backend = OfficialRoboDojoBackend.attach(task_env, task=getattr(task_env, "task_name", None))

    run_path = Path(run_dir)
    recorder = RunRecorder(run_path)
    recorder.write_json("config.json", config)

    stride = int(config.get("video_stride", 0))
    frames = None
    if stride > 0:
        from knowin_agent.backends.robodojo.video import FrameRecorder

        frames = FrameRecorder(stride=stride)
        if getattr(backend, "frame_sink", None) is None:
            backend.frame_sink = frames

    kit = assemble(config, run_path, backend=backend, recorder=recorder)
    agent_cfg = dict(config.get("agent") or {})
    switches = dict(config.get("switches") or {})
    limits = dict(config.get("limits") or {})
    model_name = agent_cfg.get("model") or switches.get("agent.model")
    effort = agent_cfg.get("effort") or switches.get("agent.effort")
    iso = dict(agent_cfg.get("isolation") or {})
    contained = iso.get("kind") == "docker"

    shm_base = Path("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir())
    sock_parent = shm_base / f"knowin_agent-sock-{os.getuid()}"
    sock_parent.mkdir(mode=0o711, exist_ok=True)
    os.chmod(sock_parent, 0o711)
    sock_dir = tempfile.mkdtemp(prefix=f"{os.getpid()}-", dir=sock_parent)
    os.chmod(sock_dir, 0o711)
    socket_path = os.path.join(sock_dir, "knowin_agent.sock")

    stage_parent = shm_base / f"knowin_agent-stage-{os.getuid()}"
    stage_parent.mkdir(mode=0o711, exist_ok=True)
    os.chmod(stage_parent, 0o711)
    private_home_tmp = tempfile.TemporaryDirectory(dir=stage_parent, prefix=f"home-{os.getpid()}-")
    os.chmod(private_home_tmp.name, 0o711)
    mcp_stage_tmp: Optional[tempfile.TemporaryDirectory] = None
    proxy_server: Optional[ModelProxy] = None
    relay_name: Optional[str] = None

    try:
        proxy_url = ""
        if contained:
            mcp_stage_tmp = tempfile.TemporaryDirectory(dir=stage_parent, prefix=f"mcp-{os.getpid()}-")
            stage_mcp_client_bundle(Path(mcp_stage_tmp.name))
            # Make workspace path traversable by container bind-mount.
            for anc in (kit.workspace.root, *kit.workspace.root.parents):
                if anc == Path(anc.anchor):
                    break
                try:
                    os.chmod(anc, os.stat(anc).st_mode | 0o111)
                except OSError:
                    pass
            upstream = resolve_upstream_proxy(iso.get("upstream_proxy"))
            bind_ip = _host_ip()
            allowed = iso.get("allowed_hosts") or (config.get("model_spec") or {}).get("allowed_hosts") or ALLOWED_HOSTS
            proxy_server = ModelProxy(bind_host=bind_ip, upstream_proxy=upstream, allowed_hosts=allowed)
            internal_net = iso.get("internal_network")
            if internal_net:
                outbound_net = str(iso.get("network", "knowin_agent-outbound"))
                ensure_docker_network(outbound_net, internal=False)
                ensure_docker_network(str(internal_net), internal=True)
                relay_name = f"knowin_agent-relay-{os.getpid()}"
                relay_addr = start_relay(
                    relay_name,
                    image=str(iso["image"]),
                    internal_net=str(internal_net),
                    outbound_net=outbound_net,
                    target=(bind_ip, proxy_server.server_port),
                    labels={"knowin_agent.run": run_path.name},
                )
                proxy_url = f"http://{proxy_server.credentials}@{relay_addr}"
            else:
                ensure_docker_network(str(iso.get("network", "knowin_agent-agent")), internal=False)
                proxy_url = proxy_server.url

        home_source_str = agent_cfg.get("codex_home_source") or os.environ.get("KNOWIN_AGENT_CODEX_HOME") or str(Path.home() / ".codex")
        home_source = Path(home_source_str)
        timeout_sec = int(agent_cfg.get("tool_timeout_sec", limits.get("wall_seconds", 10800)))
        binary = str(agent_cfg.get("binary", "codex"))
        python_bin = str(agent_cfg.get("python", os.environ.get("KNOWIN_AGENT_PYTHON", "python3")))
        pythonpath = str(agent_cfg.get("pythonpath", Path(__file__).resolve().parents[2]))
        session_seq = {"n": 0}

        critic_cfg = dict(config.get("critic") or {})
        critic_enabled = bool(critic_cfg.get("enabled", True)) and not bool(switches.get("critic.disabled", False))
        if critic_enabled and kit.runtime.visual_critic is None:
            kit.runtime.visual_critic = CodexVisualCritic(
                run_dir=run_path,
                home_source=home_source,
                stage_root=Path(private_home_tmp.name),
                contained=contained,
                iso=iso,
                proxy_url=proxy_url,
                model_name=critic_cfg.get("model") or model_name,
                effort=str(critic_cfg.get("effort") or "high"),
                binary=binary,
                timeout_sec=float(critic_cfg.get("timeout_sec", 300.0)),
                prepare_home_fn=prepare_session_home,
                recorder=recorder,
            )

        def launch(prompt: str, resume_thread: Optional[str], prev_workdir: Optional[Path]) -> subprocess.Popen:
            session_seq["n"] += 1
            workdir = prev_workdir if (resume_thread and prev_workdir) else (run_path / f"agent-{session_seq['n']:02d}-task")
            workdir.mkdir(parents=True, exist_ok=True)
            sess_home = prepare_session_home(home_source, Path(private_home_tmp.name) / workdir.name, contained=contained)
            mcp_sock = f"/run/knowin_agent/{os.path.basename(socket_path)}" if contained else socket_path
            mcp_args = json.dumps(
                ["-m", "knowin_agent.bridge.mcp", "--socket", mcp_sock, "--role", "task", "--timeout", str(timeout_sec + 60)]
            )
            mcp_py, mcp_pp = ("python3", "/opt/knowin_agent/src") if contained else (python_bin, pythonpath)

            if contained:
                head = ["codex", "exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "--json", "-C", "/workspace"]
            else:
                head = [binary, "exec", "--skip-git-repo-check", "--json", "-C", str(kit.workspace.root), "--sandbox", "read-only"]

            cmd = head + [
                "-c", f'mcp_servers.knowin_agent.command="{mcp_py}"',
                "-c", f"mcp_servers.knowin_agent.args={mcp_args}",
                "-c", f'mcp_servers.knowin_agent.env={{PYTHONPATH="{mcp_pp}"}}',
                "-c", f"mcp_servers.knowin_agent.tool_timeout_sec={timeout_sec}",
                "-c", "mcp_servers.knowin_agent.startup_timeout_sec=180",
                "-c", 'mcp_servers.knowin_agent.default_tools_approval_mode="approve"',
                "-c", "mcp_servers.knowin_agent.supports_parallel_tool_calls=false",
            ]
            if model_name:
                cmd += ["-m", str(model_name)]
            if effort:
                cmd += ["-c", f'model_reasoning_effort="{effort}"']
            cmd += list(agent_cfg.get("extra_args") or [])
            cmd += (["resume", resume_thread, "-"] if resume_thread else ["-"])

            container_name = None
            if contained:
                assert mcp_stage_tmp is not None
                container_name = f"knowin_agent-codex-{os.getpid()}-{session_seq['n']}"
                cmd = build_docker_command(
                    iso,
                    cmd,
                    name=container_name,
                    run_name=run_path.name,
                    workspace=kit.workspace.root,
                    home=sess_home,
                    socket_dir=sock_dir,
                    mcp_bundle_dir=Path(mcp_stage_tmp.name),
                    proxy_url=proxy_url,
                )

            log_path = workdir / "codex.jsonl"
            log_offset = log_path.stat().st_size if (resume_thread and log_path.is_file()) else 0
            log_fh = log_path.open("ab" if resume_thread else "wb")
            (workdir / "prompt.md").write_text(prompt, encoding="utf-8")

            env = dict(os.environ)
            if not contained:
                env["CODEX_HOME"] = str(sess_home)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=workdir)
            proc.knowin_agent_log_offset = log_offset  # type: ignore[attr-defined]
            proc.knowin_agent_workdir = workdir  # type: ignore[attr-defined]
            proc.knowin_agent_codex_home = sess_home  # type: ignore[attr-defined]
            proc.knowin_agent_container = container_name  # type: ignore[attr-defined]
            t_log = threading.Thread(target=_pump_stdout_to_file, args=(proc.stdout, log_fh), daemon=True)
            t_log.start()
            proc.knowin_agent_log_thread = t_log  # type: ignore[attr-defined]
            assert proc.stdin is not None
            proc.stdin.write(prompt.encode("utf-8"))
            proc.stdin.close()
            return proc

        host = EpisodeHost(
            kit,
            wall_seconds=float(limits.get("wall_seconds", 10800.0)),
            max_decisions=int(limits.get("max_task_decisions", 400)),
            max_resumes=int(limits.get("max_resumes", 8)),
        )
        server = HostServer(socket_path, host, mode=0o666 if contained else 0o600)
        server.start()
        try:
            result = host.run(launch)
        except BaseException:
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            raise
        finally:
            server.shutdown()
            server.server_close()
            if task_env is not None and hasattr(backend, "hold_until_end") and not kit.runtime.executor.episode_over:
                try:
                    held_ticks = backend.hold_until_end()
                except Exception:  # noqa: BLE001
                    held_ticks = 0
                if "result" in locals() and isinstance(result, dict):
                    result["held_ticks_at_end"] = held_ticks

        kit.cleanup_episode_local()
        result["episode_local_cleaned"] = True
        recorder.write_json("result.json", result)
        return result
    finally:
        kit.cleanup_episode_local()
        private_home_tmp.cleanup()
        if mcp_stage_tmp is not None:
            mcp_stage_tmp.cleanup()
        if relay_name is not None:
            stop_relay(relay_name)
        if proxy_server is not None:
            proxy_server.shutdown()
            proxy_server.server_close()
        shutil.rmtree(sock_dir, ignore_errors=True)
        if frames is not None and frames.frames:
            frames.write(run_path / "video", fps=backend.profile.control_hz)
        if owned_backend:
            backend.close()
