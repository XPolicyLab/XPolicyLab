"""Run one Codex turn through ``codex app-server`` with the caller's tools.

Codex runs as a child process that speaks JSON lines on stdio. The caller's
tools are declared as dynamic tools; every call Codex makes is answered by the
caller's ``call``. Token usage is read from Codex's own usage notifications.
Codex reaches the model with a Codex login or with an API's address and key
(``Settings.auth``). It gets a private home that holds at most the login, and
the settings file (``codex_config.toml``) switches off its own tools, so the
dynamic tools are all it can use, besides the shell of ``shell.py`` if
``Settings.shell`` asks for it. The whole rollout is kept: every message exchanged
with Codex, Codex's own record of the thread, its setup and its log. Standard
library only.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from . import shell
from .settings import Settings


class Tools(Protocol):
    """What ``run_turn`` needs from the caller."""

    specs: list[dict[str, Any]]
    """Dynamic tool definitions: ``name``, ``description``, ``inputSchema``."""

    ended: bool
    """True once the episode is over; Codex is then stopped."""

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


class AppServer:
    """A ``codex app-server`` process spoken to over JSON lines on stdio.

    Every message in either direction is appended to ``codex_messages.jsonl``
    in ``record`` as it is sent or read, and Codex's log goes to
    ``codex_stderr.log`` there. A writer thread feeds Codex's input, so a
    Codex that stops reading cannot hold the caller past its deadline.

    Codex exits when its input closes, so it does not outlive the evaluation client.
    """

    def __init__(self, command: list[str], env: dict[str, str], cwd: str, record: Path) -> None:
        self._transcript = (record / "codex_messages.jsonl").open("a", encoding="utf-8")
        self._stderr = (record / "codex_stderr.log").open("ab")
        self._lock = threading.Lock()
        try:
            self._process = subprocess.Popen(
                [*command, "app-server", "--strict-config", "--listen", "stdio://"],
                cwd=cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                text=True,
                start_new_session=True,
            )
        except BaseException:
            self._transcript.close()
            self._stderr.close()
            raise
        self._incoming: queue.Queue[dict | None] = queue.Queue()
        self._outgoing: queue.Queue[str | None] = queue.Queue()
        self._set_aside: list[dict] = []
        self._next_id = 0
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self._writer = threading.Thread(target=self._write, daemon=True)
        self._writer.start()

    def _read(self) -> None:
        try:
            with self._process.stdout as lines:
                for line in lines:
                    try:
                        message = json.loads(line)
                    except json.JSONDecodeError:
                        self._note("codex", raw=line.rstrip("\n"))
                        continue
                    self._note("codex", message=message)
                    if isinstance(message, dict):
                        self._incoming.put(message)
        finally:
            self._incoming.put(None)  # tells the waiting side that Codex is gone

    def _note(self, sender: str, **content: Any) -> None:
        """Append one message to the transcript, with the time and its sender."""
        time_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        line = json.dumps({"time": time_utc, "from": sender, **content}, ensure_ascii=False)
        with self._lock:
            if not self._transcript.closed:
                self._transcript.write(line + "\n")
                self._transcript.flush()

    def _write(self) -> None:
        """Write queued lines to Codex in order, then close its input."""
        try:
            while (line := self._outgoing.get()) is not None:
                self._process.stdin.write(line)
                self._process.stdin.flush()
        except OSError:  # Codex is gone; the reader reports that it stopped
            pass
        finally:
            try:
                self._process.stdin.close()
            except OSError:
                pass

    def send(self, message: dict) -> None:
        self._note("harness", message=message)
        self._outgoing.put(json.dumps(message) + "\n")

    def _next(self, deadline: float) -> dict:
        try:
            message = self._incoming.get(timeout=max(deadline - time.monotonic(), 0.0))
        except queue.Empty:
            raise TimeoutError("Codex did not answer in time") from None
        if message is None:
            raise RuntimeError("Codex app-server stopped; see codex_stderr.log in the record")
        return message

    def tell(self, method: str, params: dict) -> int:
        """Send a request whose answer does not matter and return its id."""
        self._next_id += 1
        self.send({"id": self._next_id, "method": method, "params": params})
        return self._next_id

    def request(self, method: str, params: dict, deadline: float) -> dict:
        """Send a request and return its result, keeping other messages for ``receive``."""
        request_id = self.tell(method, params)
        while True:
            message = self._next(deadline)
            if message.get("id") == request_id and "method" not in message:
                if message.get("error") is not None:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]
            self._set_aside.append(message)

    def receive(self, deadline: float) -> dict:
        """Return the next notification or request from Codex."""
        if time.monotonic() >= deadline:
            raise TimeoutError("The time limit was reached")
        if self._set_aside:
            return self._set_aside.pop(0)
        return self._next(deadline)

    def close(self, wait_s: float) -> None:
        """Let Codex exit by closing its input. After ``wait_s`` it is terminated, then killed.

        Codex's launcher may run it as a child, so the signals go to both.
        """
        self._outgoing.put(None)  # the writer closes Codex's input after the queued lines
        try:
            self._process.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            _signal_group(self._process, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._process.wait(timeout=wait_s)
            _signal_group(self._process, signal.SIGKILL)  # what is left of the two
            self._process.wait()
        self._reader.join(timeout=wait_s)  # its last messages belong in the record
        self._writer.join(timeout=wait_s)
        with self._lock:
            self._transcript.close()
        self._stderr.close()


def _signal_group(process: subprocess.Popen, number: int) -> None:
    """Send a signal to ``process``, which leads a group of its own, and to its children."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, number)


def codex_overrides(path: Path) -> list[str]:
    """The ``key=value`` settings of a Codex settings file, one per line.

    Blank lines and lines starting with ``#`` are skipped. Each setting is passed
    to Codex with ``-c``.
    """
    overrides = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, equals, value = (part.strip() for part in line.partition("="))
        if not (key and equals and value):
            raise ValueError(f"{path}:{number}: expected one `key = value` setting per line")
        overrides.append(f"{key}={value}")
    return overrides


def codex_switches(settings: Settings, api_base: str | None) -> list[str]:
    """The ``key=value`` settings Codex runs with: the settings file's, then the model access.

    With ``auth = "subscription"`` Codex signs in with ``auth_file``. With
    ``auth = "api_key"`` its model provider is the Responses API at
    ``api_base``, the vendor's or the one that ``ChatApi`` serves. It reads the
    key from the variable ``api_key_env`` itself, so the key is in no command
    line, file or record. Raises ValueError for a malformed settings file, a
    missing login file or an empty key variable.
    """
    switches = codex_overrides(settings.codex_config)
    if settings.auth == "subscription":
        if not settings.auth_file.is_file():
            raise ValueError(f"No Codex login at {settings.auth_file}; run `codex login`")
        return switches
    if not os.environ.get(settings.api_key_env):
        raise ValueError(f"The environment variable {settings.api_key_env} holds no API key")
    provider = {
        "name": "api",
        "base_url": api_base,
        "env_key": settings.api_key_env,
        "wire_api": "responses",
    }
    return [
        *switches,
        'model_provider="api"',
        *(f"model_providers.api.{key}={json.dumps(value)}" for key, value in provider.items()),
    ]


def _private_codex(
    root: Path, settings: Settings, switches: list[str]
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Return the command, environment and model entry of a Codex that sees only its access.

    Codex reads skills, MCP servers and other settings from its home and from
    ``$HOME``; both are empty directories under ``root``. With ``auth =
    "subscription"`` the login file is linked into its home, not copied, so a
    token refresh updates the operator's own file. The model's catalog entry
    is rewritten so that Codex offers the dynamic tools directly rather than
    through its JavaScript tool, and leaves out the tools that it enables per
    model: sub-agents, patches, tool search, messages to the user and a clock.
    Without a context window in the entry Codex never replaces the conversation
    by a summary, for which it would add prompts of its own. A conversation that
    outgrows the model then ends the turn.

    The model's name is not checked. One that Codex does not list, such as
    another vendor's behind ``api_base``, gets an entry of its own, and so does
    every model that is reached through ``ChatApi``.
    """
    codex_home, user_home = root / "codex", root / "home"
    codex_home.mkdir()
    user_home.mkdir()
    if settings.auth == "subscription":
        (codex_home / "auth.json").symlink_to(settings.auth_file.resolve())
    env = {**os.environ, "CODEX_HOME": str(codex_home), "HOME": str(user_home)}
    if settings.api_format == "chat":  # a proxy cannot reach the address of ``ChatApi``
        direct = env.get("NO_PROXY") or env.get("no_proxy")
        env["NO_PROXY"] = env["no_proxy"] = f"{direct},127.0.0.1" if direct else "127.0.0.1"
    command = [settings.codex_bin, *(arg for item in switches for arg in ("-c", item))]
    listing = subprocess.Popen(
        [*command, "debug", "models"],
        cwd=root,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    with listing:
        try:
            printed, log = listing.communicate(timeout=settings.time_limit_s)
        except subprocess.TimeoutExpired as error:
            _signal_group(listing, signal.SIGKILL)
            raise RuntimeError("codex debug models did not finish in time") from error
    if listing.returncode != 0:
        raise RuntimeError(f"codex debug models exited with {listing.returncode}: {log[-2000:]}")
    try:
        models = json.loads(printed)["models"]
    except (ValueError, KeyError) as error:
        raise RuntimeError("codex debug models printed no model list") from error
    entry = next((m for m in models if m.get("slug") == settings.model), None)
    if entry is None or settings.api_format == "chat":
        entry = _plain_model(settings.model)
        models = [m for m in models if m.get("slug") != settings.model] + [entry]
    efforts = [level["effort"] for level in entry.get("supported_reasoning_levels") or []]
    if settings.effort and efforts and settings.effort not in efforts:
        raise RuntimeError(f"{settings.model} has no effort {settings.effort!r}: {', '.join(efforts)}")
    entry.update(
        tool_mode=None,
        multi_agent_version=None,
        apply_patch_tool_type=None,
        experimental_supported_tools=[],
        supports_search_tool=False,
        # Disabled, there is no shell whatever codex_config.toml says.
        shell_type="unified_exec" if settings.shell else "disabled",
        include_skills_usage_instructions=False,
        include_apps_usage_instructions=False,
        include_plugin_usage_instructions=False,
        context_window=None,
        max_context_window=None,
        # With no window known, this alone decides when Codex compacts. None never does.
        auto_compact_token_limit=settings.auto_compact_tokens,
    )
    if settings.shell:
        # Codex cannot sandbox a command while its home is in the folder for temporary files.
        env["TMPDIR"] = str(root / "tmp")
        (root / "tmp").mkdir()
        command += [arg for item in shell.switches(command, env, root / "work", settings) for arg in ("-c", item)]
        command = shell.limited(command, settings)
    catalog = root / "models.json"
    catalog.write_text(json.dumps({"models": models}), encoding="utf-8")
    return [*command, "-c", f"model_catalog_json={json.dumps(str(catalog))}"], env, entry


def _plain_model(name: str) -> dict[str, Any]:
    """A catalog entry with which Codex sends plain Responses requests for the model ``name``.

    For its own models Codex adds parameters and a tool format that other
    vendors' endpoints may not know.
    """
    return {
        "slug": name,
        "display_name": name,
        "supported_reasoning_levels": [],
        "supports_reasoning_summary_parameter": False,
        "support_verbosity": False,
        "visibility": "list",
        "supported_in_api": True,
        "priority": 0,
        "input_modalities": ["text", "image"],
        # Codex requires a text here. The thread's own instructions replace it.
        "base_instructions": "Use the tools.",
        # Of each tool result, as for Codex's own models. Ours are far shorter.
        "truncation_policy": {"mode": "tokens", "limit": 10000},
    }


def _keep_rollouts(codex_home: Path, record: Path) -> None:
    """Copy the rollout files in which Codex recorded its threads into ``record``."""
    for path in sorted(codex_home.rglob("rollout-*.jsonl")):
        shutil.copyfile(path, record / path.name)


def _content_items(data: dict[str, Any] | str, images: dict[str, bytes]) -> dict:
    """Return a tool result in the shape Codex expects, with each image after its name."""
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    items = [{"type": "inputText", "text": text}]
    for name, image in images.items():
        items.append({"type": "inputText", "text": f"Image from {name}:"})
        encoded = base64.b64encode(image).decode("ascii")
        items.append({"type": "inputImage", "imageUrl": f"data:image/jpeg;base64,{encoded}"})
    success = isinstance(data, str) or data.get("error") is None
    return {"success": success, "contentItems": items}


def _is_answer(method: str | None, params: dict[str, Any]) -> bool:
    """Whether this message shows that the model is answering."""
    if method in ("item/started", "item/completed"):
        return params["item"]["type"] in ("agentMessage", "reasoning", "commandExecution")
    return method in ("thread/tokenUsage/updated", "item/tool/call") or str(method).startswith(
        ("item/agentMessage/", "item/reasoning/")
    )


def _is_refusal(reason: dict[str, Any]) -> bool:
    """Whether the model's API refused the request itself, so that asking again cannot help."""
    info = reason.get("codexErrorInfo")
    if info == "other":
        # The message is then the body of an answer with HTTP status 400, or OpenAI's text about a
        # prompt that it does not accept.
        return str(reason.get("message")).lstrip().startswith(("{", "Invalid prompt"))
    return info in ("badRequest", "bioPolicy", "cyberPolicy", "misalignmentPolicyViolation")


def run_turn(
    tools: Tools, task: str, settings: Settings, *, switches: list[str], instructions: str, record: Path,
    said: Callable[[str, str], None] = lambda kind, text: None,
) -> dict[str, Any]:
    """Let Codex work on ``task`` with ``tools`` and return what it did and used.

    Codex runs ``settings.model`` at ``settings.effort`` with ``switches``, the
    result of ``codex_switches``. The turn ends when the episode is over
    (``tools.ended``), when Codex stops by itself, when the agent's own time
    reaches ``settings.time_limit_s``, when the conversation outgrows the
    model's context window or is refused, or when Codex fails. A message that
    does not look as expected counts as a failure of Codex, because another
    version may have changed it. The agent's time runs from the
    moment Codex gets the task. The time inside tool calls and the waits before
    another try do not count, the commands of the shell do. Once the episode
    is over, Codex has ``settings.end_wait_s`` to report the usage of its last
    request. A report with the token usage Codex reported so far, each count summed over its
    threads, is returned in every case; when a tool call raised, it comes
    inside ``ToolError``.

    Codex gives up on a model request after some attempts, and on a rate limit
    at once. It is then asked to go on with the same conversation, without a
    new text, ``settings.retries`` times and ``settings.retry_wait_s`` apart.

    ``said(kind, text)`` receives what Codex writes besides its tool calls: each
    ``message``, the model's ``reasoning`` or ``reasoning_summary``, whichever its API gives, each
    ``command`` of the shell and its ``output``, and a note at each ``compaction``.

    The existing folder ``record`` receives the rollout however the turn ends:
    ``codex_messages.jsonl`` (see ``AppServer``), Codex's own ``rollout-*.jsonl``
    files, ``codex_setup.json`` with the command and model entry Codex ran
    with, ``codex_stderr.log``, and with the shell ``scratch``, the files that
    the model left in its folder.
    """
    started, playing = time.monotonic(), False  # both set when Codex gets the task
    tool_time = waited = 0.0
    usage: dict[str, dict] = {}  # running total per Codex thread
    usage_updates = tool_calls = commands = retries = compactions = 0
    stop_reason, error, codex, actual_model = "model_stopped", None, None, None
    # Why the model is not answering, or None while it does. Time that runs out
    # meanwhile says nothing about the agent.
    trouble: str | None = "The model has not answered yet"
    tool_failure: Exception | None = None
    not_kept: str | None = None

    def agent_time() -> float:
        """What counts toward the limit: neither the robot tools nor the waits before another try."""
        return time.monotonic() - started - tool_time - waited

    def deadline() -> float:
        return started + tool_time + waited + settings.time_limit_s

    with tempfile.TemporaryDirectory(prefix="codex-harness-", ignore_cleanup_errors=True) as root:
        work = os.path.join(root, "work")
        os.mkdir(work)
        if settings.shell:
            os.mkdir(os.path.join(work, shell.IMAGES))
            tools.scratch = Path(work)
        server: AppServer | None = None
        try:
            command, env, entry = _private_codex(Path(root), settings, switches)
            setup = {"command": command, "catalog_entry": entry}
            (record / "codex_setup.json").write_text(
                json.dumps(setup, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            server = AppServer(command, env, work, record)
            codex = server.request(
                "initialize",
                {
                    "clientInfo": {"name": "xpolicylab_codex", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
                deadline(),
            ).get("userAgent")
            server.send({"method": "initialized", "params": {}})
            if settings.shell:
                shell.check(
                    lambda params: server.request("command/exec", params, deadline()),
                    [record / "codex_messages.jsonl", Path(root) / "models.json"], settings,
                )
            thread = server.request(
                "thread/start",
                {
                    "model": settings.model,
                    "cwd": work,
                    # Codex writes its rollout of the thread into its private home.
                    "ephemeral": False,
                    "approvalPolicy": "never",
                    # With the shell, the permissions among its switches apply.
                    **({} if settings.shell else {"sandbox": "read-only"}),
                    "config": {"model_reasoning_effort": settings.effort} if settings.effort else {},
                    # Replaces Codex's instructions for coding work.
                    "baseInstructions": instructions,
                    "dynamicTools": tools.specs,
                },
                deadline(),
            )
            actual_model = thread.get("model")
            thread_id = thread["thread"]["id"]

            def start_turn(*texts: str) -> str:
                content = [{"type": "text", "text": text} for text in texts]
                turn = {"threadId": thread_id, "input": content}
                return server.request("turn/start", turn, deadline())["turn"]["id"]

            started, playing = time.monotonic(), True
            turn_id = start_turn(task)
            interrupted = False

            def interrupt() -> None:
                """Tell Codex to stop the turn."""
                nonlocal interrupted
                if not interrupted:
                    interrupted = True
                    server.tell("turn/interrupt", {"threadId": thread_id, "turnId": turn_id})

            def show_time() -> None:
                """Tell the model its time. Codex adds the message to the next model request.

                The result of a command comes from Codex itself, so the time cannot be in it. When
                the turn is over by now, Codex answers with an error, which is no problem.
                """
                text = json.dumps({"agent_time_s": settings.agent_time(agent_time())})
                content = [{"type": "text", "text": text}]
                server.tell("turn/steer", {"threadId": thread_id, "expectedTurnId": turn_id, "input": content})

            # Once the episode is over, Codex is given a short time to report
            # the usage of its last request before the turn is interrupted.
            wind_down: float | None = None
            while True:
                limit = deadline() if wind_down is None else min(deadline(), wind_down)
                try:
                    message = server.receive(limit)
                except TimeoutError:
                    if wind_down is None or interrupted:
                        raise
                    interrupt()
                    wind_down = time.monotonic() + settings.end_wait_s
                    continue
                method, params = message.get("method"), message.get("params") or {}
                if _is_answer(method, params):
                    trouble = None
                if method == "thread/tokenUsage/updated":
                    # Codex sends each thread's running total after a model
                    # request. Threads of sub-agents report their own.
                    total = dict(params["tokenUsage"]["total"])
                    if usage.get(params["threadId"]) != total:
                        usage[params["threadId"]] = total
                        usage_updates += 1
                    if tools.ended:  # the last request has been counted
                        interrupt()
                elif method == "item/tool/call":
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
                            data, images = tools.call(params.get("tool"), params.get("arguments"), used)
                        except Exception as failure:  # the simulator failed; Codex is stopped
                            tool_failure = failure
                            break
                        finally:
                            tool_time += time.monotonic() - call_started
                    server.send({"id": message["id"], "result": _content_items(data, images)})
                    if late:  # replied first, so the usage of that request can still arrive
                        interrupt()
                    elif tools.ended and wind_down is None:
                        wind_down = time.monotonic() + settings.end_wait_s
                elif method == "item/started" and params["item"]["type"] == "commandExecution":
                    commands += 1  # here, because a command may still run when the turn ends
                    said("command", params["item"]["command"])
                elif method == "item/commandExecution/terminalInteraction" and not tools.ended:
                    show_time()  # the model looked at a command that goes on in the background
                elif method == "item/completed":
                    item = params["item"]
                    if item["type"] == "agentMessage" and item.get("text"):
                        said("message", item["text"])
                    elif item["type"] == "reasoning":
                        # OpenAI gives a summary only, other vendors the whole text.
                        for kind, texts in (("reasoning", item.get("content")),
                                            ("reasoning_summary", item.get("summary"))):
                            if texts:
                                said(kind, "\n\n".join(texts))
                    elif item["type"] == "commandExecution":
                        output = (item.get("aggregatedOutput") or "").rstrip()
                        said("output", f"{output}\n[exit code {item.get('exitCode')}]".lstrip())
                        if not tools.ended:
                            show_time()
                    elif item["type"] == "contextCompaction":
                        compactions += 1
                        said("compaction", "The conversation up to here was replaced by a summary.")
                elif method == "error":  # Codex tries the request again, or its turn fails next
                    trouble = str(params.get("error"))
                elif method == "turn/completed" and params["turn"]["id"] == turn_id:
                    if params["turn"].get("status") != "failed" or tools.ended:
                        break
                    reason = params["turn"].get("error") or {}
                    trouble = str(reason)
                    if reason.get("codexErrorInfo") == "contextWindowExceeded":
                        stop_reason = "context_full"
                        break
                    if _is_refusal(reason):
                        stop_reason, error = "refused", trouble
                        break
                    if retries == settings.retries or reason.get("codexErrorInfo") == "modelNotFound":
                        stop_reason, error = "codex_error", trouble
                        break
                    retries += 1
                    failed = time.monotonic()
                    time.sleep(settings.retry_wait_s)
                    waited += time.monotonic() - failed
                    turn_id = start_turn()
                elif method and message.get("id") is not None:
                    refusal = {"code": -32601, "message": f"{method} is not served here"}
                    server.send({"id": message["id"], "error": refusal})
        except TimeoutError:
            if not tools.ended:
                stop_reason, error = ("codex_error", trouble) if trouble else ("time_limit", None)
        except Exception as failure:  # Codex stopped, refused a request or sent something unexpected
            if not tools.ended:
                stop_reason, error = "codex_error", f"{type(failure).__name__}: {failure}"
        finally:
            # Taken here, because the time Codex takes to exit does not count.
            agent_time_s = agent_time() if playing else 0.0
            if server is not None:
                server.close(settings.end_wait_s)
            _keep_rollouts(Path(root) / "codex", record)
            if settings.shell:
                try:
                    shell.archive(Path(work), record / "scratch", settings)
                except OSError as problem:  # the episode counts without these files
                    not_kept = str(problem)

    if tool_failure is not None:
        stop_reason, error = "tool_error", f"{type(tool_failure).__name__}: {tool_failure}"
    elif tools.ended:
        stop_reason = "episode_ended"
    tokens: dict[str, int] = {}
    for total in usage.values():  # the counts as Codex reports them
        for key, count in total.items():
            if isinstance(count, int) and not isinstance(count, bool):
                tokens[key] = tokens.get(key, 0) + count
    # agent.py adds these keys to report.json.
    report = {
        # How Codex names itself, with its version. Null when it did not start.
        "codex": codex,
        # The model that Codex says it ran, or the requested one when it named none.
        "model": actual_model or settings.model,
        # The requested reasoning effort, null when none was sent.
        "reasoning_effort": settings.effort,
        # Why the turn ended:
        #   episode_ended  Codex called finish, or the environment ended the episode, normally
        #                  because the step limit was reached
        #   model_stopped  Codex ended its turn without calling finish
        #   time_limit     Codex used up time_limit_s
        #   context_full   the conversation outgrew the model's context window
        #   refused        the model's API refused the conversation, such as for its content or
        #                  its number of images. Before the first step a wrong setting is the
        #                  likely reason, and the episode is not scored
        #   codex_error    Codex failed, or the model stopped answering; do not score the episode
        #   tool_error     the environment failed in a tool call; do not score the episode
        "stop_reason": stop_reason,
        # Token usage of the episode under Codex's own names, such as totalTokens. inputTokens
        # includes cachedInputTokens, and outputTokens includes reasoningOutputTokens.
        "tokens": tokens,
        # Model requests that reported their usage.
        "usage_updates": usage_updates,
        # Times that Codex was asked to go on after a failed model request.
        "retries": retries,
        # Times that Codex replaced the conversation with a summary. See auto_compact_tokens.
        "compactions": compactions,
        # Tool calls that Codex made, those returned with an error included.
        "tool_calls": tool_calls,
        # Commands that the model ran in the shell. Always 0 without it.
        "commands": commands,
        # Seconds that count toward time_limit_s: the turn from the moment Codex got the task, without
        # the time inside tool calls and the waits before another try.
        "agent_time_s": round(agent_time_s, 1),
        # Seconds inside tool calls, most of it simulation.
        "tool_time_s": round(tool_time, 1),
    }
    if error is not None:
        # Why Codex or a tool call failed, or the refusal. Missing when nothing failed.
        report["error"] = error
    if not_kept is not None:
        # Why the model's files are not all in scratch/. Missing when they are.
        report["scratch_error"] = not_kept
    if tool_failure is not None:
        raise ToolError(report) from tool_failure
    return report
