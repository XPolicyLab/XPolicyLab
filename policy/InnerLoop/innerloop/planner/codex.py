"""The codex planner provider: one planning round is one codex turn, the tools are served over MCP.

This replaces Q0-Preview's API provider (harness/api.py, api_worker.py). It follows RPent's codex planner
(rpent/planner/codex.py: the openai_codex SDK drives the codex binary's app server; our tools reach the child
through ``mcp_servers.<name>.url``; the child's own tools are switched off) with the minimum kept:

* a round runs one turn with the round context as text and the three camera images as local image inputs, on
  a thread whose base instructions are the prompt derived from Q0-Preview's. The thread is either fresh for that round
  (``thread="ephemeral"``, the checkpoint's way) or the episode's conversation (``"new"`` opens it, ``"continue"``
  adds a turn to it), so that the earlier rounds' images, calculations and tool results stay in the model's
  context; the round's usage is then what the thread's totals grew by;
* the turn ends when the planner's ``submit_trajectory`` or ``end_attempt`` is accepted: the planner process calls
  ``end_turn_now`` before it answers that tool call, so that codex sends no further model request for the round
  (in v1.1 the model was asked for "one short line" after it, ten requests and ~0.8 M input tokens an episode);
  otherwise at the round deadline, or when codex ends it;
* token usage comes from ``thread/tokenUsage/updated`` (input, cached input, output, reasoning output);
* the model is reached in one of two ways. With an account: the login in ``CODEX_HOME``, and no API key is read.
  With an API key (:class:`ModelApi`, deploy.yml ``api_base_url``): an endpoint that speaks the OpenAI Responses
  API, and no login is read. Either way the key or the login is never set in a record or a log.
"""

from __future__ import annotations

import hashlib
import json
import re
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Our MCP server's name in the codex child's configuration.
MCP_SERVER = "innerloop"
#: Codex features switched off for the planner: everything it could use besides our MCP tools.
DISABLED_FEATURES = ("shell_tool", "unified_exec", "shell_snapshot", "view_image", "image_generation", "apps",
                     "plugins", "remote_plugin", "tool_suggest", "skill_mcp_dependency_install", "browser_use",
                     "browser_use_external", "in_app_browser", "computer_use", "hooks", "multi_agent", "goals",
                     "sleep_tool", "skill_search", "memories", "workspace_dependencies")
# Not switched off: code_mode_host. In this codex version MCP tool calls go through the code-mode host; without
# it the model is told its tool environment is disabled and no tool call succeeds (seen 2026-11-09).
POLICY_SETTINGS = ('web_search="disabled"', "notify=[]", "project_doc_max_bytes=0")
NETWORK_ERRORS = ("waiting for network", "response_stream_disconnected", "connection failed", "stream disconnected")
#: A round whose model has been unreachable this long is ended as a network loss.
NETWORK_GRACE_S = float(os.environ.get("INNERLOOP_CODEX_NETWORK_GRACE_S", "600"))
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
#: The planner's model when no setting names one; every policy shell's deploy.yml names the same one (a test keeps
#: them equal). The account serves it only to codex 0.170.0 or newer, so the shells also name the codex program
#: (``codex_bin``): the one bundled with the planner's Python environment (0.155.1) is answered ``model_not_found``.
DEFAULT_MODEL = "gpt-6.2-astra"
#: What the planner says when the codex program it was told to start is not there.
NO_CODEX_PROGRAM = ("the codex program {path} does not exist (deploy.yml codex_bin, or INNERLOOP_CODEX_BIN). The "
                    "planner's model is served only to the codex version named there: install that version at "
                    "this path, or name another program.")
#: Signs that the model service refused or dropped a request for a moment: a rate limit (HTTP 429), an overload or a
#: gateway error (5xx). Codex gives such a request up after a few seconds ("exceeded retry limit"). Nothing about
#: the task is involved, so the round waits and asks again instead of ending as the planner's failure. (On
#: 2026-11-16 three spikes of 429, one to two minutes each, ended 21 of 300 episodes this way.)
PROVIDER_BUSY = re.compile(r"(?:last status:\s*|status(?:_code)?[\"']?\s*[:=]\s*)(?:429|5\d\d)\b|too many requests|"
                           r"rate.?limit|overloaded|service unavailable|bad gateway|gateway time-?out", re.IGNORECASE)
#: Waits before a busy service is asked again (seconds; the last one repeats), and the longest a round waits in all.
PROVIDER_WAITS_S = (15.0, 30.0, 60.0, 120.0)
PROVIDER_WAIT_TOTAL_S = float(os.environ.get("INNERLOOP_CODEX_PROVIDER_WAIT_S", "600"))
#: Time a round keeps for the turn itself after a wait.
PROVIDER_TURN_ROOM_S = 30.0
#: What the turn that asks again carries. The same for every task.
PROVIDER_RETRY = ("The previous request did not reach the model: the model service was busy. Nothing has changed. "
                  "Continue this round from the round context, the images and your earlier work above.")


#: Reaching the model with an API key instead of an account login: codex's own way of naming a model provider
#: (``model_providers.<name>`` with ``base_url``, ``env_key`` and ``wire_api``), set from the policy shell's deploy.yml.
API_PROVIDER = "innerloop_api"
#: The variable the key is read from, and handed to the codex child in, unless ``api_key_env`` names another.
DEFAULT_API_KEY_ENV = "INNERLOOP_API_KEY"
NO_API_KEY = ("the model API key was not found: api_base_url is set, so the planner reaches its model with a key and "
              "reads no account login. Set the environment variable {env} for the policy server, or put the key "
              "into a file outside the checkout and name the file by api_key_file (INNERLOOP_API_KEY_FILE).")
NO_API_ENDPOINT = ("model_access is api but no api_base_url is set: name the endpoint in deploy.yml (or "
                   "INNERLOOP_API_BASE_URL), or set model_access to account to use a login in codex_home.")
NO_MODEL_SETTINGS = ("the codex program {program} has no settings for the model {model!r} (deploy.yml model). With "
                     "api_model naming the endpoint's own name for the model, model must be a name this codex "
                     "version knows: the request settings are taken from it.")


@dataclass(frozen=True)
class ModelApi:
    """An endpoint and a key in place of an account login. The key is read when the planner starts and reaches
    the codex child through the variable ``key_env`` only; nothing here ever holds or prints it."""

    base_url: str
    key_env: str = DEFAULT_API_KEY_ENV
    key_file: str | None = None
    #: The endpoint's own name for the model when it differs from the name codex knows it by (a gateway's prefix,
    #: a dated snapshot). The request settings stay those of the planner's ``model``.
    model: str | None = None

    @classmethod
    def from_config(cls, config: dict) -> "ModelApi | None":
        """The API of a planner's settings; ``None`` when the planner uses an account login instead:
        ``model_access: account``, or no ``model_access`` and no ``api_base_url``."""
        access = str(config.get("model_access") or "").strip().lower()
        base = str(config.get("api_base_url") or "").strip().rstrip("/")
        if access not in ("", "api", "account"):
            raise ValueError(f"model_access must be api or account, not {access!r}")
        if access == "account" or (not access and not base):
            return None
        if not base:
            raise RuntimeError(NO_API_ENDPOINT)
        return cls(base, str(config.get("api_key_env") or DEFAULT_API_KEY_ENV),
                   str(config["api_key_file"]) if config.get("api_key_file") else None,
                   str(config["api_model"]) if config.get("api_model") else None)

    def key_source(self, environ: dict | None = None) -> str | None:
        """Where the key is found: "environment", "file", or ``None``."""
        environ = os.environ if environ is None else environ
        if str(environ.get(self.key_env) or "").strip():
            return "environment"
        if self.key_file:
            try:
                if Path(self.key_file).expanduser().read_text().strip():
                    return "file"
            except OSError:
                return None
        return None

    def key(self, environ: dict | None = None) -> str:
        environ = os.environ if environ is None else environ
        source = self.key_source(environ)
        if source == "environment":
            return str(environ[self.key_env]).strip()
        if source == "file":
            return Path(self.key_file).expanduser().read_text().strip()
        raise RuntimeError(NO_API_KEY.format(env=self.key_env))

    def overrides(self) -> list[str]:
        prefix = f"model_providers.{API_PROVIDER}"
        return [f"model_provider={json.dumps(API_PROVIDER)}", f'{prefix}.name="InnerLoop model API"',
                f"{prefix}.base_url={json.dumps(self.base_url)}", f"{prefix}.env_key={json.dumps(self.key_env)}",
                f'{prefix}.wire_api="responses"']

    def record(self, environ: dict | None = None) -> dict:
        """What a record says about the API: the endpoint, the variable's name and where the key came from."""
        return {"base_url": self.base_url, "key_env": self.key_env, "key_from": self.key_source(environ),
                "model": self.model}


def provider_busy(error: Any) -> bool:
    """Whether a turn's error says the model service was busy for a moment (not a usage limit, not our fault)."""
    return bool(error) and bool(PROVIDER_BUSY.search(str(error)))


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _unwrap(value: Any) -> Any:
    return getattr(value, "root", value)


def _jsonable(value: Any) -> Any:
    value = _unwrap(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, bytes):
        return {"type": "bytes", "size": len(value)}
    return value


def _shrink(value: Any, limit: int = 4000) -> Any:
    """The value with long strings (image data, big outputs) replaced by their length."""
    if isinstance(value, str):
        return value if len(value) <= limit else value[:200] + f"...<{len(value)} chars>"
    if isinstance(value, dict):
        return {k: _shrink(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_shrink(v, limit) for v in value]
    return value


def codex_environment(codex_home: str | None = None, api_key: tuple[str, str] | None = None) -> dict[str, str]:
    """The codex child's environment: ours with loopback exempt from the proxy, and the planner's account home.
    ``api_key`` (variable, key) is set for a planner that reaches its model with a key; no other key variable
    is passed on, so a key lying in the caller's environment is never used by accident."""
    env = dict(os.environ)
    entries = [e.strip() for key in ("NO_PROXY", "no_proxy") for e in env.get(key, "").split(",") if e.strip()]
    bypass = ",".join(dict.fromkeys(entries + ["127.0.0.1", "localhost"]))
    env["NO_PROXY"] = env["no_proxy"] = bypass
    if codex_home:
        env["CODEX_HOME"] = str(codex_home)
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", DEFAULT_API_KEY_ENV):
        env.pop(key, None)
    if api_key is not None:
        env[api_key[0]] = api_key[1]
    return env


def resolve_codex_bin(explicit: str | None = None) -> str | None:
    if explicit:
        return shutil.which(explicit) or explicit
    try:
        from codex_cli_bin import bundled_codex_path

        return str(bundled_codex_path())
    except (ImportError, FileNotFoundError):
        return shutil.which("codex")


def offered_models(codex_home: str | None, codex_bin: str | None = None, timeout_s: float = 60.0) -> list[str] | None:
    """The models the account of ``codex_home`` offers now (``codex debug models`` with that home, the binary the
    planner resolves); ``None`` when that cannot be read. No model call is made. Run it on the host that owns the
    home: codex opens the home's state databases."""
    binary = resolve_codex_bin(codex_bin)
    if not binary:
        return None
    with tempfile.TemporaryDirectory(prefix="codex_models_") as scratch:
        try:
            done = subprocess.run([binary, "debug", "models"], env=codex_environment(codex_home), cwd=scratch,
                                  capture_output=True, text=True, timeout=timeout_s, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
    if done.returncode != 0:
        return None
    try:
        catalog = json.loads(done.stdout)
    except ValueError:
        return None
    models = catalog.get("models") if isinstance(catalog, dict) else None
    if not isinstance(models, list):
        return None
    return [str(model["slug"]) for model in models if isinstance(model, dict) and model.get("slug")]


def model_offered(model: str, codex_home: str | None, codex_bin: str | None = None,
                  timeout_s: float = 60.0) -> bool | None:
    """Whether the account of ``codex_home`` offers ``model``; ``None`` when its models cannot be read."""
    slugs = offered_models(codex_home, codex_bin, timeout_s)
    return None if slugs is None else model in slugs


def model_catalog_without_patch_tool(codex_bin: str | None, folder: Path, env: dict,
                                     alias: tuple[str, str] | None = None) -> Path | None:
    """The binary's model catalog with no apply_patch tool for any model (a scratch CODEX_HOME, no login).

    ``alias`` (name, model) adds an entry ``name`` that is a copy of ``model``'s: an API endpoint that knows the
    model by another name is then asked with exactly the request settings of ``model``. Codex has no settings
    for a name it does not know, so with an alias a catalog that cannot be read, or that lacks ``model``, is an
    error instead of a silent change of settings."""
    if not codex_bin:
        if alias:
            raise RuntimeError(NO_MODEL_SETTINGS.format(program="(none found)", model=alias[1]))
        return None
    folder.mkdir(parents=True, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="codex_catalog_", dir=str(folder))
    try:
        done = subprocess.run([codex_bin, "debug", "models"], env={**env, "CODEX_HOME": scratch}, cwd=scratch,
                              capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        if alias:
            raise RuntimeError(NO_MODEL_SETTINGS.format(program=codex_bin, model=alias[1])) from None
        return None
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if done.returncode != 0:
        catalog = None
    else:
        try:
            catalog = json.loads(done.stdout)
        except ValueError:
            catalog = None
    if not isinstance(catalog, dict):
        if alias:
            raise RuntimeError(NO_MODEL_SETTINGS.format(program=codex_bin, model=alias[1]))
        return None
    if alias:
        name, known = alias
        models = [m for m in catalog.get("models") or [] if isinstance(m, dict)]
        source = next((m for m in models if m.get("slug") == known), None)
        if source is None:
            raise RuntimeError(NO_MODEL_SETTINGS.format(program=codex_bin, model=known))
        if not any(m.get("slug") == name for m in models):
            catalog["models"].append({**json.loads(json.dumps(source)), "slug": name})
    for model in catalog.get("models") or []:
        if isinstance(model, dict):
            model["apply_patch_tool_type"] = None
    text = json.dumps(catalog, ensure_ascii=False, sort_keys=True)
    path = folder / f"model_catalog_{hashlib.sha256(text.encode()).hexdigest()[:16]}.json"
    if not path.is_file():
        path.write_text(text)
    return path


def foreign_mcp_servers(codex_home: str | None) -> list[str]:
    home = Path(codex_home) if codex_home else Path.home() / ".codex"
    try:
        import tomllib

        with (home / "config.toml").open("rb") as handle:
            servers = tomllib.load(handle).get("mcp_servers")
    except (OSError, ValueError):
        return []
    return sorted(str(n) for n in (servers or {}) if str(n) != MCP_SERVER and str(n).replace("_", "").replace("-", "").isalnum())


def config_overrides(mcp_url: str, codex_home: str | None, catalog: Path | None = None,
                     tool_timeout_s: int = 180) -> list[str]:
    out = [f"mcp_servers.{MCP_SERVER}.url={json.dumps(mcp_url)}",
           f'mcp_servers.{MCP_SERVER}.default_tools_approval_mode="approve"',
           f"mcp_servers.{MCP_SERVER}.tool_timeout_sec={int(tool_timeout_s)}",
           f"mcp_servers.{MCP_SERVER}.startup_timeout_sec=30"]
    out += [f"features.{name}=false" for name in DISABLED_FEATURES]
    out += list(POLICY_SETTINGS)
    out += [f"mcp_servers.{name}.enabled=false" for name in foreign_mcp_servers(codex_home)]
    if catalog is not None:
        out.append(f"model_catalog_json={json.dumps(str(catalog))}")
    return out


@dataclass
class RoundUsage:
    input: int = 0
    cached: int = 0
    output: int = 0
    reasoning: int = 0

    def as_dict(self) -> dict:
        return {"input": self.input, "cached": self.cached, "output": self.output, "reasoning": self.reasoning}

    def add(self, other: "RoundUsage") -> None:
        self.input += other.input
        self.cached += other.cached
        self.output += other.output
        self.reasoning += other.reasoning


@dataclass
class TurnResult:
    status: str = "unknown"
    usage: RoundUsage = field(default_factory=RoundUsage)
    final_message: str = ""
    error: str | None = None
    error_kind: str | None = None
    interrupted: str | None = None
    tool_calls: int = 0
    seconds: float = 0.0
    events: int = 0
    #: Input tokens of the turn's last model request (the size of the conversation so far) and the model's window.
    context_tokens: int = 0
    context_window: int = 0
    #: "ephemeral", "new" or "continue": the thread the turn ran on.
    thread: str = "ephemeral"
    #: How often and how long the round waited for a busy model service before asking again.
    provider_waits: int = 0
    provider_wait_s: float = 0.0


class EventRecorder:
    """Consumes the turn's events: usage, tool calls, the final message, errors and network losses."""

    def __init__(self, log_path: Path | None):
        self.result = TurnResult()
        self.log = open(log_path, "a", buffering=1) if log_path else None  # noqa: SIM115
        self.network_down_since = None
        self.network_lost = None

    def close(self):
        if self.log:
            self.log.close()

    def begin_turn(self):
        """A new turn of the round: its own outcome decides, not the turn before it."""
        self.result.error = self.result.error_kind = None
        self.result.status = "unknown"

    def observe(self, event: Any) -> None:
        method = str(_get(event, "method", ""))
        payload = _get(event, "payload")
        self.result.events += 1
        if self.log:
            try:
                record = {"t": round(time.time(), 3), "method": method}
                if method not in ("item/agentMessage/delta", "item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
                    record["payload"] = _shrink(_jsonable(payload))
                    self.log.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            except Exception:  # noqa: BLE001 - logging must not break a round
                pass
        if method in ("error", "fatal"):
            text = json.dumps(_jsonable(payload), default=str).lower()
            if any(m in text for m in NETWORK_ERRORS):
                now = time.monotonic()
                self.network_down_since = self.network_down_since or now
                if NETWORK_GRACE_S > 0 and now - self.network_down_since >= NETWORK_GRACE_S:
                    self.network_lost = f"planner network lost for {now - self.network_down_since:.0f}s"
            self.result.error = text[:500]
            return
        self.network_down_since = None
        if method == "thread/tokenUsage/updated":
            usage = _get(payload, "token_usage")
            total = _get(usage, "total", usage)
            last = _get(usage, "last")
            if last is not None:
                self.result.context_tokens = int(_get(last, "input_tokens", 0) or 0)
            self.result.context_window = int(_get(usage, "model_context_window", 0) or 0) or self.result.context_window
            if total is not None:
                self.result.usage = RoundUsage(int(_get(total, "input_tokens", 0) or 0),
                                               int(_get(total, "cached_input_tokens", 0) or 0),
                                               int(_get(total, "output_tokens", 0) or 0),
                                               int(_get(total, "reasoning_output_tokens", 0) or 0))
        elif method == "item/completed":
            item = _unwrap(_get(payload, "item"))
            kind = str(_get(item, "type", ""))
            if kind == "agentMessage":
                text = str(_get(item, "text", "") or "").strip()
                if text:
                    self.result.final_message = text
            elif kind in ("mcpToolCall", "dynamicToolCall"):
                self.result.tool_calls += 1
        elif method == "turn/completed":
            turn = _get(payload, "turn")
            status = _get(turn, "status", "")
            self.result.status = str(getattr(status, "value", status))
            error = _get(turn, "error")
            if error:
                self.result.error = str(_get(error, "message", error))[:500]
                kind = _unwrap(_get(error, "codex_error_info"))
                kind = getattr(kind, "value", kind)
                self.result.error_kind = kind if isinstance(kind, str) else None


def usage_since(total: RoundUsage, baseline: RoundUsage) -> RoundUsage:
    """What a thread's cumulative usage grew by since ``baseline`` (never negative)."""
    return RoundUsage(*(max(0, getattr(total, k) - getattr(baseline, k)) for k in ("input", "cached", "output", "reasoning")))


class CodexPlanner:
    """One codex app server for an episode. A planning round is one turn, on a fresh thread or on the episode's
    conversation (see :meth:`run_round`)."""

    def __init__(self, *, mcp_url: str, workdir: Path, log_dir: Path, model: str = DEFAULT_MODEL,
                 effort: str = "high", codex_home: str | None = None, codex_bin: str | None = None,
                 tool_timeout_s: int = 180, api: ModelApi | None = None):
        if effort not in EFFORTS:
            raise ValueError(f"unsupported reasoning effort {effort!r}")
        self.mcp_url, self.workdir, self.log_dir = mcp_url, Path(workdir), Path(log_dir)
        self.model, self.effort, self.codex_home = model, effort, codex_home
        #: With an API: the endpoint and where its key comes from; no account login is read then.
        self.api = api
        #: The name the model is asked for by: the endpoint's own name for it when one is given.
        self.request_model = api.model if api is not None and api.model else model
        self._own_home: str | None = None
        #: A program that was named must be there: without this the planner would go on to fail at its first
        #: turn with an error that does not say why.
        if codex_bin and not Path(resolve_codex_bin(codex_bin) or "").is_file():
            raise RuntimeError(NO_CODEX_PROGRAM.format(path=codex_bin))
        self.codex_bin = resolve_codex_bin(codex_bin)
        #: How long codex waits for one tool call: a run_python call that executes motion needs more than a
        #: calculation does.
        self.tool_timeout_s = int(tool_timeout_s)
        self.codex = None
        self.policy_record: dict = {}
        self._conversation = None  # the kept thread of the episode's conversation
        self._conversation_total = RoundUsage()
        self.conversations = 0  # threads opened with thread="new"

    def start(self):
        import openai_codex

        self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.api is not None:
            key = self.api.key()
            # No login is read: codex gets an empty home of its own, made for this episode and removed with it,
            # so nothing codex keeps in its home outlives the episode or lands in the episode's record.
            self._own_home = home = tempfile.mkdtemp(prefix="innerloop_codex_home_")
            env = codex_environment(home, api_key=(self.api.key_env, key))
        else:
            home = self.codex_home
            env = codex_environment(home)
        alias = (self.request_model, self.model) if self.request_model != self.model else None
        catalog = model_catalog_without_patch_tool(self.codex_bin, self.log_dir / "catalog", env, alias)
        overrides = config_overrides(self.mcp_url, home, catalog, self.tool_timeout_s)
        if self.api is not None:
            overrides += self.api.overrides()
        kwargs = {"cwd": str(self.workdir), "env": env, "experimental_api": True, "config_overrides": tuple(overrides)}
        if self.codex_bin:
            kwargs["codex_bin"] = self.codex_bin
        self.policy_record = {"codex_bin": self.codex_bin, "codex_home": self.codex_home, "model": self.model,
                              "request_model": self.request_model,
                              "model_access": "api" if self.api is not None else "account",
                              "api": self.api.record() if self.api is not None else None,
                              "effort": self.effort, "overrides": overrides, "apply_patch": "removed" if catalog else "offered"}
        (self.log_dir / "codex_policy.json").write_text(json.dumps(self.policy_record, indent=1))
        self.codex = openai_codex.Codex(config=openai_codex.CodexConfig(**kwargs))
        return self

    def close(self):
        if self.codex is not None:
            try:
                self.codex.close()
            except Exception:  # noqa: BLE001
                pass
            self.codex = None
        if self._own_home:
            shutil.rmtree(self._own_home, ignore_errors=True)
            self._own_home = None

    def _inputs(self, parts: list) -> list:
        import openai_codex

        items = []
        for part in parts:
            if isinstance(part, dict) and "image" in part:
                items.append(openai_codex.LocalImageInput(path=str(part["image"])))
            else:
                items.append(openai_codex.TextInput(text=str(part["text"] if isinstance(part, dict) else part)))
        return items

    def run_round(self, *, instructions: str, parts: list, deadline: float, done: threading.Event,
                  log_path: Path | None = None, followups: list | None = None, effort: str | None = None,
                  done_grace_s: float = 10.0, should_stop=None, thread: str = "ephemeral") -> TurnResult:
        """Run one round: one turn (plus ``followups`` turns while ``done`` is unset).

        ``thread``: "ephemeral" runs it on a fresh thread that is not kept; "new" opens the episode's
        conversation with it; "continue" adds it to that conversation (or opens one when there is none). The
        result's usage is the round's own: for a conversation, what the thread's totals grew by.
        ``should_stop`` (optional) returns a reason to interrupt the turn, e.g. the episode has ended.
        """
        import openai_codex
        from openai_codex.generated.v2_all import ReasoningEffort

        started = time.monotonic()
        recorder = EventRecorder(log_path)
        kept = thread in ("new", "continue")
        if thread == "continue" and self._conversation is not None:
            thread_handle, baseline = self._conversation, self._conversation_total
        else:
            thread = "new" if kept else "ephemeral"
            thread_handle = self.codex.thread_start(approval_mode=openai_codex.ApprovalMode.deny_all,
                                                    base_instructions=instructions, cwd=str(self.workdir), ephemeral=True,
                                                    model=self.request_model, sandbox=openai_codex.Sandbox.read_only)
            baseline = RoundUsage()
            if kept:
                self._conversation, self._conversation_total = thread_handle, RoundUsage()
                self.conversations += 1
        recorder.result.thread = thread
        turns = [parts] + list(followups or [])
        waits, waited_s, index = 0, 0.0, 0
        try:
            while index < len(turns):
                turn_parts = turns[index]
                if index and (done.is_set() or time.time() >= deadline or (should_stop and should_stop())):
                    break
                index += 1
                recorder.begin_turn()
                turn = thread_handle.turn(self._inputs(turn_parts), effort=getattr(ReasoningEffort, effort or self.effort))
                state = {"stop": None}
                self._active = (turn, state)

                def watchdog(turn=turn, state=state):
                    done_at = None
                    while state["stop"] is None:
                        now = time.time()
                        if done.is_set():
                            done_at = done_at or time.monotonic()
                            if time.monotonic() - done_at > done_grace_s:
                                state["stop"] = "accepted_final_tool"
                        if now >= deadline:
                            state["stop"] = "round_deadline"
                        if recorder.network_lost:
                            state["stop"] = recorder.network_lost
                        if state["stop"] is None and should_stop is not None:
                            state["stop"] = should_stop() or None
                        if state["stop"] is not None:
                            try:
                                turn.interrupt()
                            except Exception:  # noqa: BLE001
                                pass
                            return
                        time.sleep(0.5)

                guard = threading.Thread(target=watchdog, name="codex-round-watchdog", daemon=True)
                guard.start()
                try:
                    for event in turn.stream():
                        recorder.observe(event)
                finally:
                    self._active = None
                    if state["stop"] is None:
                        state["stop"] = "turn_ended"
                    else:
                        recorder.result.interrupted = state["stop"]
                    guard.join(timeout=2)
                if recorder.result.error_kind or recorder.network_lost:
                    break
                if provider_busy(recorder.result.error) and not done.is_set():
                    # The model service was busy: wait and ask again, within the round's time. The planned
                    # follow-ups stay behind the turn that asks again.
                    delay = PROVIDER_WAITS_S[min(waits, len(PROVIDER_WAITS_S) - 1)]
                    if waited_s + delay > PROVIDER_WAIT_TOTAL_S or time.time() + delay + PROVIDER_TURN_ROOM_S >= deadline:
                        break
                    if not self._pause(delay, done, should_stop):
                        break
                    waits, waited_s = waits + 1, waited_s + delay
                    recorder.result.provider_waits, recorder.result.provider_wait_s = waits, round(waited_s, 1)
                    turns.insert(index, [PROVIDER_RETRY])
        except Exception as exc:  # noqa: BLE001 - reported to the caller as the round's error
            recorder.result.error = f"{type(exc).__name__}: {exc}"[:500]
            recorder.result.status = "failed"
        finally:
            recorder.close()
        if recorder.network_lost:
            recorder.result.interrupted = recorder.network_lost
        recorder.result.seconds = round(time.monotonic() - started, 1)
        if kept:
            total = recorder.result.usage
            if total.input or total.output:  # the thread's cumulative totals; keep them, report the growth
                recorder.result.usage = usage_since(total, baseline)
                self._conversation_total = total
            if recorder.result.status == "failed" or recorder.result.error_kind or recorder.network_lost:
                self.end_conversation()  # never add a round to a conversation that ended in a failure
        return recorder.result

    @staticmethod
    def _pause(seconds: float, done: threading.Event, should_stop) -> bool:
        """Wait ``seconds``; False when the round was finished or the episode ended meanwhile."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if done.is_set() or (should_stop is not None and should_stop()):
                return False
            time.sleep(min(0.5, max(0.0, end - time.monotonic())))
        return True

    def end_turn_now(self, reason: str = "accepted_final_tool") -> bool:
        """End the running turn at once, before the tool call that ended the round is answered, so that codex sends
        no further model request for it. Returns whether a turn was interrupted."""
        active = getattr(self, "_active", None)
        if active is None:
            return False
        turn, state = active
        if state["stop"] is not None:
            return False
        state["stop"] = reason
        try:
            turn.interrupt()
        except Exception:  # noqa: BLE001 - the watchdog's grace period still ends the turn
            return False
        return True

    def end_conversation(self):
        """Forget the episode's conversation: the next kept round opens a new one."""
        self._conversation, self._conversation_total = None, RoundUsage()

    def ask(self, *, instructions: str, parts: list, deadline: float, effort: str = "low",
            log_path: Path | None = None, should_stop=None) -> TurnResult:
        """A single tool-free turn (the checkpoint fallback); returns the final message."""
        return self.run_round(instructions=instructions, parts=parts, deadline=deadline, done=threading.Event(),
                              log_path=log_path, effort=effort, should_stop=should_stop)
