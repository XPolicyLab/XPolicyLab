"""Run one Claude Code turn via ``claude -p --output-format stream-json`` with MCP tools.

Claude Code runs as a child process speaking newline-delimited JSON on stdout. The caller's robot
tools are exposed through an in-process Streamable HTTP MCP server on ``127.0.0.1``; every tool call
is dispatched onto the caller's main thread so simulator access stays single-threaded and simulation
time is excluded from ``time_limit_s``.

Claude Code reaches the model in one of two ways (``Settings.auth``):
- ``subscription``: uses ``auth_file`` (symlinked into the episode's private ``CLAUDE_CONFIG_DIR``
  as ``.credentials.json`` so token refreshes update the operator's file), or
  ``CLAUDE_CODE_OAUTH_TOKEN`` from ``claude setup-token`` when ``auth_file`` is null. Runs with
  ``--setting-sources ""`` in private ``HOME``/``CLAUDE_CONFIG_DIR`` so user hooks, skills,
  ``CLAUDE.md`` and settings never affect the run while OAuth and ``--mcp-config`` stay enabled.
- ``api_key``: uses ``api_key_env`` (forwarded as ``ANTHROPIC_API_KEY``) and ``api_base`` (or
  ``ANTHROPIC_BASE_URL`` / Anthropic's default endpoint). Runs with ``--bare``.

In both modes all built-in Claude Code tools are disabled (``--tools ""``). When ``Settings.shell``
is enabled, a ``run_shell`` MCP tool backed by ``bwrap`` (``shell.py``) is added after passing the
sandbox probe. Standard library only.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from . import shell
from .mcp_server import LocalMcpServer, McpToolCall, SERVER_NAME, format_tool_result
from .settings import Settings, _validate_api_base

OAUTH_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"

_PR_SET_PDEATHSIG = 1
_LIBC_PRCTL: Any = None
if sys.platform.startswith("linux"):
    with contextlib.suppress(OSError, AttributeError):
        _libc = ctypes.CDLL(None, use_errno=False)
        _prctl_fn = _libc.prctl
        _prctl_fn.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        _prctl_fn.restype = ctypes.c_int
        _LIBC_PRCTL = _prctl_fn


def _pdeathsig_preexec(parent_pid: int) -> Callable[[], None] | None:
    """Ask the Linux kernel to kill the child if the spawning parent dies abruptly (e.g. SIGKILL/OOM)."""
    if _LIBC_PRCTL is None:
        return None

    def _preexec() -> None:
        _LIBC_PRCTL(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        # Close the fork-to-prctl race when the parent already exited.
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGKILL)

    return _preexec


@dataclass(frozen=True)
class ClaudeAuth:
    """Resolved credentials for one episode. Never serialized to disk."""

    mode: str
    """``"subscription"`` or ``"api_key"``."""

    source: str
    """``"credentials_file"``, ``"oauth_token"``, or ``"api_key"`` (safe to record)."""

    api_key: str | None = None
    api_base: str | None = None
    auth_file: Path | None = None
    oauth_token: str | None = None


class Tools(Protocol):
    """What ``run_turn`` needs from the caller."""

    specs: list[dict[str, Any]]
    """MCP tool definitions: ``name``, ``description``, ``inputSchema``."""

    ended: bool
    """True once the episode is over; Claude Code is then stopped."""

    scratch: Path | None
    """The folder of the model's shell, which ``run_turn`` sets when it offers one."""

    def call(self, name: str, arguments: Any, used_s: float) -> tuple[dict[str, Any] | str, dict[str, bytes]]:
        """Run one tool call and return its data or text and its JPEG images by name.

        ``used_s`` is how much of ``time_limit_s`` the model has used.
        """


class ToolError(Exception):
    """A tool call raised. ``report`` holds the usage so far; the cause is the original error."""

    def __init__(self, report: dict[str, Any]) -> None:
        super().__init__(report.get("error"))
        self.report = report


class _ClaudeProcess:
    """One ``claude -p --output-format stream-json`` subprocess feeding ``events``."""

    def __init__(
        self,
        command: list[str],
        env: dict[str, str],
        cwd: str,
        record: Path,
        events: queue.Queue[tuple[str, Any]],
    ) -> None:
        self._events = events
        self._transcript = (record / "claude_messages.jsonl").open("a", encoding="utf-8")
        self._stderr = (record / "claude_stderr.log").open("ab")
        self._lock = threading.Lock()
        self._interrupted = False
        try:
            self._process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                text=True,
                start_new_session=True,
                preexec_fn=_pdeathsig_preexec(os.getpid()),
            )
        except BaseException:
            self._transcript.close()
            self._stderr.close()
            raise
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        try:
            assert self._process.stdout is not None
            with self._process.stdout as lines:
                for line in lines:
                    raw = line.rstrip("\n")
                    if not raw:
                        continue
                    try:
                        message = json.loads(raw)
                    except json.JSONDecodeError:
                        self._note("claude", raw=raw)
                        continue
                    self._note("claude", message=message)
                    if isinstance(message, dict):
                        self._events.put(("claude_msg", message))
        finally:
            returncode = self._process.poll()
            if returncode is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    returncode = self._process.wait(timeout=5.0)
            self._events.put(("claude_eof", returncode))

    def _note(self, sender: str, **content: Any) -> None:
        time_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        line = json.dumps({"time": time_utc, "from": sender, **content}, ensure_ascii=False)
        with self._lock:
            if not self._transcript.closed:
                self._transcript.write(line + "\n")
                self._transcript.flush()

    def interrupt(self) -> None:
        """Ask Claude Code to stop its current turn cleanly via SIGINT."""
        if not self._interrupted:
            self._interrupted = True
            _signal_group(self._process, signal.SIGINT)

    def terminate_now(self) -> None:
        """Immediately signal Claude Code's process group to terminate."""
        if self._process.poll() is None:
            _signal_group(self._process, signal.SIGTERM)

    def close(self, wait_s: float, *, terminate: bool = False) -> int | None:
        """Wait for Claude Code to exit, then SIGTERM and SIGKILL its process group.

        When ``terminate`` is True (timeout, fatal retry, signal, or tool failure), signal the
        process group immediately instead of waiting ``wait_s`` while Claude keeps sending requests.
        """
        grace = min(wait_s, 5.0)
        if self._process.poll() is None:
            if terminate:
                _signal_group(self._process, signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._process.wait(timeout=grace)
            else:
                try:
                    self._process.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    _signal_group(self._process, signal.SIGTERM)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        self._process.wait(timeout=grace)
            if self._process.poll() is None:
                _signal_group(self._process, signal.SIGKILL)
                self._process.wait()
        self._reader.join(timeout=grace)
        with self._lock:
            self._transcript.close()
        self._stderr.close()
        return self._process.returncode


def _signal_group(process: subprocess.Popen, number: int) -> None:
    """Send a signal to ``process``, which leads a group of its own, and to its children."""
    try:
        os.killpg(process.pid, number)
    except ProcessLookupError:
        pass
    except PermissionError:
        # On BSD/macOS, killpg() on an unreaped zombie returns EPERM instead of ESRCH.
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(process.pid, number)


def default_auth_file() -> Path:
    """Where ``claude auth login`` writes subscription credentials by default on Linux."""
    base = os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude"
    return Path(base).expanduser() / ".credentials.json"


def resolve_auth(settings: Settings) -> ClaudeAuth:
    """Validate and resolve credentials for ``settings.auth``.

    Secrets (API keys and OAuth tokens) stay in memory / child environment only and are never
    written to command lines, config files, or episode records.
    """
    if settings.auth == "subscription":
        if settings.auth_file is not None:
            if not settings.auth_file.is_file():
                raise ValueError(
                    f"No Claude Code login at {settings.auth_file}; run `claude auth login` "
                    f"or set {OAUTH_TOKEN_ENV} via `claude setup-token`"
                )
            return ClaudeAuth(
                mode="subscription",
                source="credentials_file",
                auth_file=settings.auth_file.resolve(),
            )
        oauth_token = os.environ.get(OAUTH_TOKEN_ENV)
        if oauth_token:
            return ClaudeAuth(
                mode="subscription",
                source="oauth_token",
                oauth_token=oauth_token,
            )
        login_file = default_auth_file()
        if not login_file.is_file():
            raise ValueError(
                f"No Claude Code login at {login_file} and {OAUTH_TOKEN_ENV} is unset; "
                f"run `claude auth login` or set {OAUTH_TOKEN_ENV} via `claude setup-token`"
            )
        return ClaudeAuth(
            mode="subscription",
            source="credentials_file",
            auth_file=login_file.resolve(),
        )

    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise ValueError(f"The environment variable {settings.api_key_env} holds no API key")
    api_base = settings.api_base
    if api_base is None:
        env_base = os.environ.get("ANTHROPIC_BASE_URL")
        if env_base:
            _validate_api_base(env_base)
            api_base = env_base
    return ClaudeAuth(
        mode="api_key",
        source="api_key",
        api_key=api_key,
        api_base=api_base,
    )


def _private_env(root: Path, settings: Settings, auth: ClaudeAuth) -> dict[str, str]:
    """Build an isolated environment for Claude Code so local user config never leaks into runs."""
    claude_dir, user_home = root / "claude", root / "home"
    claude_dir.mkdir(exist_ok=True)
    user_home.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["HOME"] = str(user_home)
    env["CLAUDE_CONFIG_DIR"] = str(claude_dir)

    # Clear every auth override first so the selected mode cannot be shadowed by ambient variables.
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", OAUTH_TOKEN_ENV, "CLAUDE_CODE_SIMPLE"):
        env.pop(key, None)

    if auth.mode == "subscription":
        if auth.auth_file is not None:
            # Symlink (not copy) so OAuth token refreshes update the operator's own login file.
            link = claude_dir / ".credentials.json"
            if not link.exists() and not link.is_symlink():
                link.symlink_to(auth.auth_file)
        elif auth.oauth_token is not None:
            env[OAUTH_TOKEN_ENV] = auth.oauth_token
    else:
        assert auth.api_key is not None
        env["ANTHROPIC_API_KEY"] = auth.api_key
        if auth.api_base is not None:
            env["ANTHROPIC_BASE_URL"] = auth.api_base

    if settings.auto_compact_tokens is None:
        env["DISABLE_AUTO_COMPACT"] = "1"
        env.pop("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", None)
    else:
        env.pop("DISABLE_AUTO_COMPACT", None)
    if settings.max_output_tokens is not None:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(settings.max_output_tokens)
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env["DISABLE_TELEMETRY"] = "1"
    env["DISABLE_ERROR_REPORTING"] = "1"
    # Local MCP traffic on 127.0.0.1 must bypass any HTTP proxy.
    direct = env.get("NO_PROXY") or env.get("no_proxy") or ""
    entries = [item for item in direct.split(",") if item]
    for host in ("127.0.0.1", "localhost"):
        if host not in entries:
            entries.append(host)
    env["NO_PROXY"] = env["no_proxy"] = ",".join(entries)
    return env


def _build_command(
    settings: Settings,
    auth: ClaudeAuth,
    mcp_config_path: Path,
    allowed_tools: list[str],
    instructions: str,
    prompt: str,
    *,
    resume_session: str | None = None,
) -> list[str]:
    command = [settings.claude_bin, "-p"]
    if auth.mode == "api_key":
        # Minimal mode: skips hooks, plugins, CLAUDE.md, auto-memory, keychain/OAuth, and system reminders.
        command.append("--bare")
    else:
        # --bare disables OAuth and --safe-mode disables --mcp-config; empty setting-sources with
        # private HOME/CLAUDE_CONFIG_DIR isolates customizations while keeping OAuth and our MCP server.
        command.extend(["--setting-sources", ""])
    command.extend(["--model", settings.model])
    if settings.effort:
        command.extend(["--effort", settings.effort])
    if settings.auto_compact_tokens is not None:
        command.extend(["--autocompact", str(settings.auto_compact_tokens)])
    if resume_session:
        command.extend(["--resume", resume_session])
    command.extend([
        "--tools", "",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--mcp-config", str(mcp_config_path),
        "--permission-mode", "dontAsk",
        "--permission-prompts", "none",
        "--allowedTools", ",".join(allowed_tools),
        "--system-prompt", instructions,
        "--output-format", "stream-json",
        "--verbose",
        prompt,
    ])
    return command


def _keep_rollouts(claude_dir: Path, record: Path) -> list[Path]:
    """Copy Claude Code's own session JSONL files into ``record`` and return their paths."""
    projects = claude_dir / "projects"
    if not projects.is_dir():
        return []
    kept: list[Path] = []
    for path in sorted(projects.rglob("*.jsonl")):
        target = record / f"rollout-{path.name}"
        shutil.copyfile(path, target)
        kept.append(target)
    return kept


def _read_rollout_usage(rollouts: Sequence[Path]) -> tuple[dict[str, int], int, float]:
    """Sum per-message token usage and cost from Claude Code's session rollout JSONL files.

    ``stream-json`` stdout ``assistant`` events carry initial ``message_start`` placeholder counts
    (often 0 on third-party relays, or ``output_tokens=1`` on Anthropic) and omit the final
    ``result`` summary when stopped at ``time_limit_s``. The session JSONL persists each completed
    assistant message's merged final usage; deduplicating by ``message.id`` avoids double-counting
    multi-block messages and resumed sessions.
    """
    by_id: dict[str, dict[str, Any]] = {}
    cost_by_session: dict[str, float] = {}
    for path in rollouts:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            entry_type = entry.get("type")
            if entry_type == "assistant":
                body = entry.get("message")
                if not isinstance(body, dict) or body.get("model") == "<synthetic>":
                    continue
                usage = body.get("usage")
                if not isinstance(usage, dict):
                    continue
                msg_id = str(body.get("id") or entry.get("uuid") or "")
                if msg_id:
                    by_id[msg_id] = usage
            elif entry_type == "cost-state":
                cost = entry.get("totalCostUSD")
                if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                    sid = str(entry.get("sessionId") or path.name)
                    cost_by_session[sid] = float(cost)
    return _sum_usage_maps(by_id), len(by_id), sum(cost_by_session.values())


def _format_api_retry(msg: Mapping[str, Any], auth_mode: str) -> tuple[str, bool]:
    """Return ``(description, is_fatal)`` for a Claude Code ``system/api_retry`` event."""
    status = msg.get("error_status")
    status_code = status if isinstance(status, int) and not isinstance(status, bool) else None
    raw_err = msg.get("error") or msg.get("message") or "API retry in progress"
    err_text = json.dumps(raw_err, ensure_ascii=False) if isinstance(raw_err, (dict, list)) else str(raw_err)
    description = f"HTTP {status_code}: {err_text}" if status_code is not None else err_text

    attempt = msg.get("attempt")
    attempt_num = attempt if isinstance(attempt, int) and not isinstance(attempt, bool) else 1
    lower = description.lower()

    is_auth = status_code == 401 or any(
        marker in lower
        for marker in (
            "authentication_failed",
            "authentication_error",
            "failed to authenticate",
            "invalid x-api-key",
            "invalid api key",
            "invalid_api_key",
            "unauthorized",
            "not logged in",
            "please run /login",
        )
    )
    if is_auth:
        # Static API keys never recover on retry. In subscription mode allow one retry so an
        # expired OAuth access token can refresh, then fail fast if attempt >= 2 still fails.
        return description, (auth_mode == "api_key" or attempt_num >= 2 or "please run /login" in lower)
    if status_code == 403 or _classify_error(description) == "fatal":
        return description, True
    return description, False


def _classify_error(text: str) -> str:
    """Classify an API/CLI error string into ``context_full``, ``refused``, ``fatal``, or ``retry``."""
    lower = text.lower()
    context_markers = (
        "prompt is too long",
        "context length exceeded",
        "context_length_exceeded",
        "maximum context length",
        "exceeds the context window",
        "input tokens exceed",
        "too many tokens",
    )
    if any(marker in lower for marker in context_markers):
        return "context_full"
    fatal_markers = (
        "not_found_error",
        "model not found",
        "model_not_found",
        "does not exist",
        "may not exist",
        "issue with the selected model",
        "authentication_failed",
        "authentication_error",
        "failed to authenticate",
        "not logged in",
        "please run /login",
        "invalid x-api-key",
        "invalid api key",
        "invalid_api_key",
        "permission_error",
        "unauthorized",
        "http 401",
        "http 403",
        "api error: 401",
        "api error: 403",
        "unsupported region",
        "isn't allowed",
        "mcp server",
    )
    if any(marker in lower for marker in fatal_markers):
        return "fatal"
    refusal_markers = (
        "invalid_request_error",
        "api error: 400",
        "badrequest",
        "bad request",
        "too many images",
        "image exceeds",
        "content_filtering",
        "content policy",
        "usage policy",
        "invalid prompt",
    )
    if any(marker in lower for marker in refusal_markers):
        return "refused"
    return "retry"


def _add_usage(dest: dict[str, int], source: dict[str, Any]) -> bool:
    """Add integer token counters from ``source`` into ``dest``; return True if any counter was found."""
    keys = (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
    changed = False
    for key in keys:
        value = source.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            dest[key] = dest.get(key, 0) + value
            changed = True
    details = source.get("output_tokens_details")
    if isinstance(details, dict):
        thinking = details.get("thinking_tokens")
        if isinstance(thinking, int) and not isinstance(thinking, bool):
            dest["thinking_tokens"] = dest.get("thinking_tokens", 0) + thinking
            changed = True
    if changed:
        dest["total_tokens"] = (
            dest.get("input_tokens", 0)
            + dest.get("cache_creation_input_tokens", 0)
            + dest.get("cache_read_input_tokens", 0)
            + dest.get("output_tokens", 0)
        )
    return changed


def _sum_usage_maps(by_id: dict[str, dict[str, Any]]) -> dict[str, int]:
    total: dict[str, int] = {}
    for entry in by_id.values():
        _add_usage(total, entry)
    return total


def run_turn(
    tools: Tools,
    task: str,
    settings: Settings,
    *,
    auth: ClaudeAuth,
    instructions: str,
    record: Path,
    said: Callable[[str, str], None] = lambda kind, text: None,
) -> dict[str, Any]:
    """Let Claude Code work on ``task`` with ``tools`` and return what it did and used.

    Robot tool calls execute on the caller's thread through a local Streamable HTTP MCP server, and
    time inside robot tool calls does not count toward ``settings.time_limit_s``, nor do the start
    of Claude Code and the waits before another try. Optional sandboxed shell commands
    (``settings.shell``) run via ``bwrap`` and count toward it. A report is returned in every case
    except a simulator failure inside a tool call, which raises ``ToolError(report)``.
    """
    started, playing = time.monotonic(), False  # both set when Claude Code starts on the task
    tool_time = waited = 0.0
    final_tokens: dict[str, int] = {}
    attempt_usage_by_msg: dict[str, dict[str, Any]] = {}
    total_cost_usd = 0.0
    usage_updates = tool_calls = commands = retries = compactions = 0
    stop_reason, error, claude_version, actual_model = "model_stopped", None, None, None
    session_id: str | None = None
    trouble: str | None = "The model has not answered yet"
    tool_failure: Exception | None = None
    not_kept: str | None = None

    def agent_time() -> float:
        """What counts toward the limit: neither the robot tools nor the waits before another try."""
        return time.monotonic() - started - tool_time - waited

    def deadline() -> float:
        return started + tool_time + waited + settings.time_limit_s

    def show_time() -> dict[str, float]:
        return settings.agent_time(agent_time())

    with tempfile.TemporaryDirectory(prefix="claude-harness-", ignore_cleanup_errors=True) as root_str:
        root = Path(root_str)
        work = root / "work"
        work.mkdir()
        shell_work = root / "shell_work"
        env = _private_env(root, settings, auth)
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        sandbox_shell: shell.SandboxedShell | None = None
        mcp_server: LocalMcpServer | None = None
        process: _ClaudeProcess | None = None
        rollouts: list[Path] = []
        prev_sigterm: Any = None
        installed_sigterm = False
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            terminating = False

            def _on_sigterm(signum: int, frame: Any) -> None:
                nonlocal terminating
                if process is not None:
                    process.terminate_now()
                if callable(prev_sigterm):
                    prev_sigterm(signum, frame)
                    return
                if prev_sigterm is signal.SIG_IGN or terminating:
                    return
                terminating = True
                raise SystemExit(128 + signum)

            signal.signal(signal.SIGTERM, _on_sigterm)
            installed_sigterm = True

        try:
            if settings.shell:
                (shell_work / shell.IMAGES).mkdir(parents=True)
                tools.scratch = shell_work
                sandbox_shell = shell.SandboxedShell.create(shell_work, settings)
                # Touch a record file so the probe verifies the sandbox cannot read episode records.
                probe_target = record / "claude_messages.jsonl"
                probe_target.touch(exist_ok=True)
                probe_files = [probe_target, work]
                if auth.auth_file is not None:
                    probe_files.append(auth.auth_file)
                shell.check(
                    lambda params: sandbox_shell.exec_argv(
                        params["command"], params["timeoutMs"] / 1000.0
                    ),
                    probe_files,
                    settings,
                )

            all_specs = [*tools.specs, *([shell.TOOL_SPEC] if settings.shell else [])]
            mcp_server = LocalMcpServer(all_specs, events)
            mcp_server.start()
            mcp_config_path = root / "mcp.json"
            mcp_config_path.write_text(json.dumps(mcp_server.mcp_config()), encoding="utf-8")

            allowed_tools = mcp_server.allowed_tools()
            initial_cmd = _build_command(
                settings, auth, mcp_config_path, allowed_tools, instructions, task
            )
            setup = {
                "command": initial_cmd[:-1],  # omit full task text; instruction is in report.json
                "auth": auth.mode,
                "auth_source": auth.source,
                "api_base": auth.api_base,
                "allowed_tools": allowed_tools,
                "shell": settings.shell,
            }
            (record / "claude_setup.json").write_text(
                json.dumps(setup, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            while True:
                prompt = "Continue." if retries > 0 and session_id else task
                command = _build_command(
                    settings,
                    auth,
                    mcp_config_path,
                    allowed_tools,
                    instructions,
                    prompt,
                    resume_session=session_id if retries > 0 else None,
                )
                attempt_usage_by_msg = {}
                seen_blocks: set[tuple[str, str, str]] = set()
                result_message: dict[str, Any] | None = None
                returncode: int | None = None
                wind_down: float | None = None
                interrupted = False
                fatal_retry: str | None = None

                process = _ClaudeProcess(command, env, str(work), record, events)
                try:
                    while True:
                        limit = deadline() if wind_down is None else min(deadline(), wind_down)
                        remaining = limit - time.monotonic()
                        if remaining <= 0:
                            if wind_down is not None and not interrupted:
                                interrupted = True
                                process.interrupt()
                                wind_down = time.monotonic() + settings.end_wait_s
                                continue
                            raise TimeoutError("The time limit was reached")
                        try:
                            kind, payload = events.get(timeout=remaining)
                        except queue.Empty:
                            if wind_down is not None and not interrupted:
                                interrupted = True
                                process.interrupt()
                                wind_down = time.monotonic() + settings.end_wait_s
                                continue
                            raise TimeoutError("Claude Code did not answer in time") from None

                        # Its first message says that it is ready, but a tool call can overtake that.
                        if not playing and kind != "claude_eof":
                            started, playing = time.monotonic(), True

                        if kind == "mcp_call":
                            call: McpToolCall = payload
                            trouble = None
                            if call.name == shell.TOOL_SPEC["name"] and sandbox_shell is not None:
                                commands += 1
                                _handle_shell_call(call, sandbox_shell, tools.ended, deadline(), said, show_time)
                                if tools.ended and wind_down is None:
                                    wind_down = time.monotonic() + settings.end_wait_s
                                continue

                            tool_calls += 1
                            late = tools.ended
                            if late:
                                data: dict[str, Any] | str = {
                                    "error": {"code": "EPISODE_ENDED", "message": "The episode has ended."}
                                }
                                images: dict[str, bytes] = {}
                            else:
                                used, call_started = agent_time(), time.monotonic()
                                try:
                                    data, images = tools.call(call.name, call.arguments, used)
                                except Exception as failure:
                                    tool_failure = failure
                                    call.result = format_tool_result(
                                        {"error": {"code": "TOOL_ERROR", "message": str(failure)}}, {}
                                    )
                                    call.done.set()
                                    break
                                finally:
                                    tool_time += time.monotonic() - call_started
                            call.result = format_tool_result(data, images)
                            call.done.set()
                            if (late or tools.ended) and wind_down is None:
                                wind_down = time.monotonic() + settings.end_wait_s

                        elif kind == "claude_msg":
                            msg: dict[str, Any] = payload
                            msg_type = msg.get("type")
                            subtype = msg.get("subtype")
                            if msg.get("session_id"):
                                session_id = str(msg["session_id"])

                            if msg_type == "system" and subtype == "init":
                                ver = msg.get("claude_code_version")
                                if ver:
                                    claude_version = f"claude-code/{ver}"
                                if msg.get("model") and msg.get("model") != "<synthetic>":
                                    actual_model = str(msg["model"])
                                robot_srv = next(
                                    (srv for srv in (msg.get("mcp_servers") or []) if srv.get("name") == SERVER_NAME),
                                    None,
                                )
                                if robot_srv is None or robot_srv.get("status") != "connected":
                                    raise RuntimeError(
                                        f"MCP server {SERVER_NAME!r} did not connect: {msg.get('mcp_servers')}"
                                    )
                            elif msg_type == "system" and subtype == "compact_boundary":
                                compactions += 1
                                said("compaction", "The conversation up to here was replaced by a summary.")
                            elif msg_type == "system" and subtype == "api_retry":
                                trouble, fatal = _format_api_retry(msg, auth.mode)
                                if fatal:
                                    fatal_retry = trouble
                                    break
                            elif msg_type == "assistant":
                                trouble = None
                                body = msg.get("message") or {}
                                if body.get("model") and body.get("model") != "<synthetic>":
                                    actual_model = str(body["model"])
                                msg_id = str(body.get("id") or msg.get("uuid") or "")
                                if isinstance(body.get("usage"), dict) and msg_id:
                                    if attempt_usage_by_msg.get(msg_id) != body["usage"]:
                                        attempt_usage_by_msg[msg_id] = dict(body["usage"])
                                        usage_updates += 1
                                for block in body.get("content") or []:
                                    if not isinstance(block, dict):
                                        continue
                                    btype = block.get("type")
                                    if btype == "thinking" and block.get("thinking"):
                                        text = str(block["thinking"])
                                        kind_name = "reasoning"
                                    elif btype == "text" and block.get("text"):
                                        text = str(block["text"])
                                        kind_name = "message"
                                    else:
                                        continue
                                    key = (msg_id, btype, text) if msg_id else None
                                    if key is not None:
                                        if key in seen_blocks:
                                            continue
                                        seen_blocks.add(key)
                                    said(kind_name, text)
                            elif msg_type == "result":
                                result_message = msg
                                if isinstance(msg.get("usage"), dict):
                                    _add_usage(final_tokens, msg["usage"])
                                    usage_updates += 1
                                if isinstance(msg.get("total_cost_usd"), (int, float)):
                                    total_cost_usd += float(msg["total_cost_usd"])
                                if not msg.get("is_error"):
                                    trouble = None

                        elif kind == "claude_eof":
                            returncode = payload
                            break
                finally:
                    left = time.monotonic()
                    exit_code = process.close(settings.end_wait_s, terminate=(returncode is None))
                    waited += time.monotonic() - left  # the time it takes to exit does not count
                    if returncode is None:
                        returncode = exit_code
                    process = None

                # If Claude Code exited without emitting a ``result`` usage summary, fold in per-message counts.
                if result_message is None or not isinstance(result_message.get("usage"), dict):
                    _add_usage(final_tokens, _sum_usage_maps(attempt_usage_by_msg))

                if tool_failure is not None or tools.ended:
                    break

                if fatal_retry is not None:
                    stop_reason, error = "claude_error", fatal_retry
                    break

                is_error = bool(result_message and result_message.get("is_error"))
                if not is_error and returncode == 0 and result_message is not None:
                    stop_reason = "model_stopped"
                    break

                err_parts: list[str] = []
                if result_message:
                    if result_message.get("errors"):
                        err_parts.extend(str(e) for e in result_message["errors"])
                    if result_message.get("result") and is_error:
                        err_parts.append(str(result_message["result"]))
                    if result_message.get("subtype") and result_message.get("subtype") != "success":
                        err_parts.append(f"subtype={result_message['subtype']}")
                if not err_parts:
                    stderr_tail = _tail(record / "claude_stderr.log", 1000)
                    err_parts.append(stderr_tail or f"Claude Code exited with status {returncode}")
                trouble = "; ".join(part for part in err_parts if part)

                category = _classify_error(trouble)
                if claude_version is None and session_id is None and result_message is None:
                    category = "fatal"
                if category == "context_full":
                    stop_reason = "context_full"
                    break
                if category == "refused":
                    stop_reason, error = "refused", trouble
                    break
                if category == "fatal" or retries == settings.retries:
                    stop_reason, error = "claude_error", trouble
                    break
                retries += 1
                failed = time.monotonic()
                time.sleep(settings.retry_wait_s)
                waited += time.monotonic() - failed

        except TimeoutError:
            if not tools.ended:
                stop_reason, error = ("claude_error", trouble) if trouble else ("time_limit", None)
                if attempt_usage_by_msg:
                    _add_usage(final_tokens, _sum_usage_maps(attempt_usage_by_msg))
        except Exception as failure:
            if not tools.ended:
                stop_reason, error = "claude_error", f"{type(failure).__name__}: {failure}"
                if attempt_usage_by_msg:
                    _add_usage(final_tokens, _sum_usage_maps(attempt_usage_by_msg))
        finally:
            if installed_sigterm:
                signal.signal(signal.SIGTERM, prev_sigterm)
            agent_time_s = agent_time() if playing else 0.0
            if mcp_server is not None:
                mcp_server.close()
            if process is not None:
                process.close(settings.end_wait_s, terminate=True)
            rollouts = _keep_rollouts(root / "claude", record)
            rollout_tokens, rollout_updates, rollout_cost = _read_rollout_usage(rollouts)
            if rollout_tokens and (
                rollout_tokens.get("total_tokens", 0) > 0 or final_tokens.get("total_tokens", 0) == 0
            ):
                final_tokens = rollout_tokens
                usage_updates = max(usage_updates, rollout_updates)
            if total_cost_usd == 0.0 and rollout_cost > 0.0:
                total_cost_usd = rollout_cost
            if shell_work.is_dir():
                try:
                    shell.archive(shell_work, record / "scratch", settings)
                except OSError as problem:  # the episode counts without these files
                    not_kept = str(problem)

    if tool_failure is not None:
        stop_reason, error = "tool_error", f"{type(tool_failure).__name__}: {tool_failure}"
    elif tools.ended:
        stop_reason = "episode_ended"

    report: dict[str, Any] = {
        "claude": claude_version,
        "model": actual_model or settings.model,
        "reasoning_effort": settings.effort,
        "stop_reason": stop_reason,
        "tokens": final_tokens,
        "total_cost_usd": round(total_cost_usd, 6),
        "usage_updates": usage_updates,
        "retries": retries,
        "compactions": compactions,
        "tool_calls": tool_calls,
        "commands": commands,
        "agent_time_s": round(agent_time_s, 1),
        "tool_time_s": round(tool_time, 1),
    }
    if error is not None:
        report["error"] = error
    if not_kept is not None:
        report["scratch_error"] = not_kept
    if tool_failure is not None:
        raise ToolError(report) from tool_failure
    return report


def _handle_shell_call(
    call: McpToolCall,
    sandbox_shell: shell.SandboxedShell,
    ended: bool,
    deadline: float,
    said: Callable[[str, str], None],
    show_time: Callable[[], dict[str, float]],
) -> None:
    if ended:
        call.result = format_tool_result(
            {"error": {"code": "EPISODE_ENDED", "message": "The episode has ended."}}, {}
        )
        call.done.set()
        return
    args = call.arguments if isinstance(call.arguments, dict) else {}
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        call.result = format_tool_result(
            {"error": {"code": "BAD_ARGUMENTS", "message": "run_shell requires a non-empty `command` string."}},
            {},
        )
        call.done.set()
        return
    timeout_s = args.get("timeout_s", shell.DEFAULT_TIMEOUT_S)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not 1 <= timeout_s <= shell.MAX_TIMEOUT_S:
        call.result = format_tool_result(
            {"error": {"code": "BAD_ARGUMENTS", "message": f"timeout_s must be between 1 and {shell.MAX_TIMEOUT_S}."}},
            {},
        )
        call.done.set()
        return
    said("command", command)
    remaining = max(deadline - time.monotonic(), 0.1)
    result = sandbox_shell.run_command(command, min(float(timeout_s), remaining))
    combined = "\n".join(part for part in (result["stdout"].rstrip(), result["stderr"].rstrip()) if part)
    said("output", f"{combined}\n[exit code {result['exitCode']}]".lstrip())
    call.result = format_tool_result(
        {
            "exit_code": result["exitCode"],
            "stdout": result["stdout"],
            "stderr": result["stderr"],
            "agent_time_s": show_time(),  # with the time of the command
        },
        {},
    )
    call.done.set()


def _tail(path: Path, limit: int) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").strip()[-limit:]
