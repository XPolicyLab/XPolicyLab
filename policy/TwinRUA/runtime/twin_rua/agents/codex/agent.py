"""Codex SDK agent.

Drive the conversation through the openai_codex Python SDK.
Expose Toolkit tools to the Codex binary through a background HTTP MCP server.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import site
import sys
import sysconfig
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

from twin_rua.context.prompt import Prompt
from twin_rua.events import AssistantText, EventBus, ReasoningSummary, AgentRunStarted
from twin_rua.agents.contracts import AgentCapabilities, AgentInterrupted, AgentResult, CodePolicyContext
from twin_rua.execution import ToolExecutor
from twin_rua.services.mcp.http import HttpMcpServer as _HttpMcpServer
from twin_rua.telemetry.logging import get_logger
from twin_rua.tools.toolkit import Toolkit

logger = get_logger("codex")

from .config import CodexConfig, REASONING_EFFORTS, BASE_PROMPTS, validate_agent_python
from .events import CodexAgentEventAdapter, CodexEventSource, _arguments, _get, _unwrap
from .checkpoint import OperatorCheckpoint, PLAN, prepared_episode
from .model_binding import CodexResponsesBinding, _is_compaction_request, _request_agent_metadata
from .artifacts import finalize_model_records
from twin_rua.agents.runtime import ModelRuntime
from twin_rua.provider.registry import build_provider_adapter
from twin_rua.provider.protocols.responses import ResponsesProtocol


# Pin the stock SDK text, not the tag alone: a customized block can carry
# real deployment constraints. Unknown SDK revisions pass through unchanged.
_SDK_BLOCK = re.compile(
    r"^<(?P<tag>skills_instructions|permissions instructions|collaboration_mode)>"
    r".*?^</(?P=tag)>$", re.MULTILINE | re.DOTALL,
)


def _resolve_codex_binary() -> tuple[Path, Path | None]:
    """Return the codex CLI executable path and optional bundled binary directory."""
    try:
        from codex_cli_bin import bundled_codex_path, bundled_path_dir
    except ImportError:
        found = shutil.which("codex")
        if not found:
            raise RuntimeError("Codex binary not found; install codex_cli_bin or ensure codex is on PATH")
        return Path(found), None
    path_dir = bundled_path_dir()
    return Path(bundled_codex_path()), (Path(path_dir) if path_dir else None)


def _codex_app_server(env, overrides):
    """Reproduce the SDK command and collect runtime paths shared by both roles."""
    codex_path, path_dir = _resolve_codex_binary()
    paths = sysconfig.get_paths()
    read_exec = [
        "/usr", "/bin", "/sbin", "/lib", "/lib64",
        sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, *site.getsitepackages(),
        *(paths[key] for key in ("stdlib", "platstdlib", "purelib", "platlib")),
        Path(__file__).resolve().parents[2], codex_path.parent,
    ]
    if codex_path.parent.parent.name == "codex_cli_bin":
        read_exec.append(codex_path.parent.parent)
    if path_dir is not None:
        read_exec.append(path_dir)
        env["PATH"] = str(path_dir) + os.pathsep + env.get("PATH", os.defpath)
    read_exec.extend(p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p and os.path.isdir(p))
    resolver = Path("/etc/resolv.conf").resolve()
    policy = {
        "read_exec": read_exec,
        "read_only": ["/etc", "/proc", "/sys", "/dev", resolver, resolver.parent, Path("/etc/localtime").resolve()],
        "rw": ["/dev/null", "/dev/tty", "/dev/ptmx", "/dev/pts"],
    }
    cmd = (str(codex_path), *(arg for kv in overrides for arg in ("--config", kv)),
           "app-server", "--listen", "stdio://")
    return cmd, policy


_SDK_DIGESTS = {
    "skills_instructions": {
        "02db762aa50ed2267863275cdb35fcba631fa9c3b1f99bb2c64fd10deec4ef24",  # SDK
        "f166603aab776a10ab287afc0c80543757f9480d002e8f29a2498b8e7674fc06",  # with usage guide
    },
    "permissions instructions": {"681b5ba580483b28751dbafd95e30f80ebb6ab9cc2d3ca4462f0f187d0784070"},
    "collaboration_mode": {"6e651ca509225e58a776627d6d8f255ec6cde94d60b6ea0eaec1503fb80b2c21"},
}
_ROBOT_HANDOFF = (
    "Preserve the measured step-0 control_pose for each arm, active Twin UIDs and verified placements, "
    "measured 3D openings and planes (frames and units), failed grasp approaches and current retry "
    "level per object, and applicable constraints from skills already read. Mark unknowns explicitly."
)

# Codex 0.147 applies tool_output_token_limit to MCP text after JSON wrapping.
# Keep the escaped UTF-8 envelope below its byte allowance, with room for SDK framing.
_ROBOT_TOOL_OUTPUT_TOKENS = 8_000
_ROBOT_MCP_TEXT_BYTES = 24_000


def _receipt_guard_enabled() -> bool:
    value = os.environ.get("RD_CODEX_RECEIPT_GUARD", "0").strip().casefold()
    if value in ("1", "true", "on"):
        return True
    if value in ("0", "false", "off", ""):
        return False
    raise ValueError("RD_CODEX_RECEIPT_GUARD must be on or off")


def _mcp_text_size(text: str) -> int:
    return len(json.dumps({"type": "text", "text": text}, ensure_ascii=False).encode())


def _reject_json_constant(value: str):
    raise ValueError(f"Non-JSON number: {value}")


class _RobotMcpServer(_HttpMcpServer):
    """Protect the SDK text boundary while retaining the full executor receipt."""

    def __init__(self, executor, *, session_dir, event_bus=None):
        super().__init__(executor, event_bus=event_bus)
        self._receipt_dir = Path(session_dir).resolve() / "tool-receipts" if session_dir is not None else None

    def _call_tool(self, params):
        result = super()._call_tool(params)
        for part in result.get("content", ()):
            if part.get("type") == "text":
                part["text"], valid = self._receipt_text(part["text"], params)
                if not valid:
                    result["isError"] = True
        return result

    def _receipt_text(self, text: str, params: dict) -> tuple[str, bool]:
        try:
            payload = json.loads(text, parse_constant=_reject_json_constant)
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
        except (ValueError, RecursionError):
            error = text if len(text) <= 1_000 else "The tool returned an invalid or oversized error."
            return json.dumps({"call_ok": False, "error": error}, ensure_ascii=False), False
        if _mcp_text_size(text) <= _ROBOT_MCP_TEXT_BYTES:
            return text, True

        truncation: dict[str, Any] = {"original_utf8_bytes": len(text.encode())}
        summary: dict[str, Any] = {"receipt_truncation": truncation}
        from twin_rua.artifacts.run import write_json_atomic

        if self._receipt_dir is not None:
            digest = hashlib.sha256(text.encode()).hexdigest()
            path = self._receipt_dir / f"{digest}.json"
            try:
                write_json_atomic(path, payload, allow_nan=False)
            except OSError as error:
                logger.warning("Could not persist full MCP receipt: %s", error)
            else:
                truncation["full_receipt_path"] = str(path)
        if "full_receipt_path" not in truncation:
            truncation["full_receipt_available"] = False

        def encode() -> str:
            return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))

        # Reserve the short post-lift verdict even if the full motion feedback cannot fit.
        feedback = payload.get("feedback")
        if isinstance(feedback, dict) and feedback.get("thin_grasp_critic_summary"):
            summary["feedback"] = {"thin_grasp_critic_summary": feedback["thin_grasp_critic_summary"]}

        priorities = ("call_ok", "success", "execution_status", "no_execution", "execution_uncertain",
                      "snapshot_id", "version", "state_version", "historical", "twin_scope", "snapshots_used",
                      "partial_motion", "acknowledged_native_steps", "recovery", "state", "feedback", "error",
                      "found", "geometry", "image_cameras", "available_cameras", "unattached_cameras_note",
                      "submitted", "already_ended", "observation_path", "action_effect", "held_check",
                      "press_bottom_snapshot", "press_bottom_artifact_error", "image_sources",
                      "warnings", "same_state_retry_warning", "empty_grasp_warning", "empty_grasp_guidance",
                      "empty_transit_warning", "transit_slip_diagnosis", "capacity_recovery",
                      "progress_note", "replan")
        if params.get("name") == "finish":
            priorities += ("early_finish_blocked", "confirmation_required", "ended", "message",
                           "finish_review_ledger", "task_instruction", "arm_return_status", "twin_status")
        if params.get("name") == "locate":
            priorities += ("reason", "rejection", "checked_cameras", "held_identity_check",
                           "overlays", "views", "overlay", "candidate_crops")
        if params.get("name") == "twin_query":
            priorities += ("feature_delta", "kinematics", "objects", "plans", "reason",
                           "crops", "coordinates", "direction_overlay", "held_identity_check",
                           "candidate_crops", "twin_sync")
        for key in priorities:
            if key not in payload:
                continue
            summary[key] = payload[key]
            if _mcp_text_size(encode()) > _ROBOT_MCP_TEXT_BYTES - 2_000:
                del summary[key]
                if key == "state" and isinstance(payload[key], dict):
                    summary[key] = {k: payload[key][k] for k in ("native_steps", "state_version", "ended")
                                    if k in payload[key]}
                if key == "feedback" and isinstance(feedback, dict) and feedback.get("thin_grasp_critic_summary"):
                    summary[key] = {"thin_grasp_critic_summary": feedback["thin_grasp_critic_summary"]}
                if key == "objects" and isinstance(payload[key], list) and all(isinstance(row, dict) for row in payload[key]):
                    summary[key] = [{k: v for k, v in row.items() if k not in {"asset", "local_vertices_m"}}
                                    for row in payload[key]]
                if key in summary and _mcp_text_size(encode()) <= _ROBOT_MCP_TEXT_BYTES - 2_000:
                    truncation.setdefault("summarized_fields", []).append(key)
                else:
                    summary.pop(key, None)

        truncation["omitted_fields"] = [key for key in payload if key not in summary and len(key) <= 80][:15]
        truncation["omitted_field_count"] = sum(key not in summary for key in payload)
        if params.get("name") == "twin_query":
            objects = payload.get("objects")
            if isinstance(objects, list):
                truncation["object_count"] = len(objects)
            arguments = params.get("arguments") or {}
            if isinstance(arguments, dict) and (arguments.get("include_asset") or arguments.get("include_vertices")):
                truncation["hint"] = ("Retry the same UID and snapshot without asset history or vertices for a shorter view, "
                                      "or read the full receipt file when available.")
        if _mcp_text_size(encode()) > _ROBOT_MCP_TEXT_BYTES:
            summary = {"call_ok": payload.get("call_ok") is True,
                       "receipt_truncation": {"omitted_field_count": len(payload),
                                              "full_receipt_available": False}}
        return encode(), True


def _trim_sdk_block(match):
    text = match[0]
    tag = match["tag"]
    if tag == "skills_instructions":
        # Only installation paths vary across frozen episode homes.
        text = re.sub(r"\(file: /[^\n()]*?/skills/\.system/", "(file: /skills/.system/", text)
    return "" if hashlib.sha256(text.encode()).hexdigest() in _SDK_DIGESTS[tag] else match[0]


def _trim_initial_developer(item):
    if (not isinstance(item, dict) or item.get("role") != "developer"
            or item.get("type", "message") != "message"):
        return item
    content = item.get("content")
    if isinstance(content, str):
        text = _SDK_BLOCK.sub(_trim_sdk_block, content)
        if text != content:
            return {**item, "content": text} if text.strip() else None
    elif isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_text" and isinstance(part.get("text"), str):
                text = _SDK_BLOCK.sub(_trim_sdk_block, part["text"])
                if text != part["text"]:
                    if text.strip():
                        parts.append({**part, "text": text})
                    continue
            parts.append(part)
        if parts != content:
            return {**item, "content": parts} if parts else None
    return item


def _robot_exec(tool):
    schema = tool.get("parameters", {})
    fields = schema.get("properties", {})
    hidden = {"tty", "login", "shell", "sandbox_permissions", "justification", "prefix_rule"}
    if "cmd" not in fields or hidden.intersection(schema.get("required", ())):
        return tool  # Never advertise an invalid invocation for an unfamiliar SDK.
    return {
        **tool, "description": "Run a noninteractive shell command and return its output.",
        "parameters": {**schema, "properties": {k: v for k, v in fields.items() if k not in hidden}},
    }


class RobotToolsProtocol(ResponsesProtocol):
    """Limit the operator model's declarations while keeping SDK dispatch routes intact."""

    def __init__(self, checkpoint=None, *, trim: bool = True):
        self.checkpoint = checkpoint
        self.trim = trim

    @staticmethod
    def _allowed(tools, *, trim: bool = True):
        native = {"exec_command"} if os.getenv("RD_TWIN_QUERY_CROPS") == "1" else {"exec_command", "view_image"}
        return [_robot_exec(tool) if trim and tool["name"] == "exec_command" else tool for tool in tools
                if (tool["type"] == "namespace" and tool["name"] == "mcp__twin_rua")
                or (tool["type"] == "function" and (tool["name"] in native
                    or tool["name"].startswith("mcp__twin_rua__")))]

    def generation_request(self, request, parallel_tool_calls):
        result = super().generation_request(request, parallel_tool_calls)
        compacting = _is_compaction_request(result)
        if "tools" in result:
            result["tools"] = self._allowed(result["tools"], trim=self.trim)
        if isinstance(result.get("input"), list):
            items = [
                {**item, "tools": self._allowed(item["tools"], trim=self.trim)}
                if isinstance(item, dict) and item.get("type") == "additional_tools" else item
                for item in result["input"]
            ]
            if self.trim and items:
                first = _trim_initial_developer(items[0])
                items[:1] = [] if first is None else [first]
            if compacting and items and (self.trim or self.checkpoint is not None):
                item = items[-1]
                if isinstance(item, dict) and item.get("role") == "user" and item.get("type") == "message":
                    content = item["content"]
                    instructions = PLAN if self.checkpoint is not None else _ROBOT_HANDOFF
                    if isinstance(content, str) and not content.endswith(instructions):
                        items[-1] = {**item, "content": content + "\n\n" + instructions}
                    elif isinstance(content, list):
                        hint = {"type": "input_text", "text": instructions}
                        if hint not in content:
                            items[-1] = {**item, "content": [*content, hint]}
            if self.checkpoint is not None:
                metadata = _request_agent_metadata(result, operator_window=True)
                items = self.checkpoint.insert(items, metadata, compacting=compacting)
            result["input"] = items
        return result


class CodexAgent(CodexConfig):
    """Agent backed by the OpenAI Codex SDK."""

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout_s: int | None = 10800,
        reasoning_effort: str = "max",
        cwd: str | None = None,
        api_key: str | None = None,
        mcp_timeout_s: int | None = 10800,
        mcp_parallel_dispatch: bool = False,
        base_prompt: str = "robot",
        web_search: str | None = None,
        agent_python: str | None = None,
        native_tools: str = "default",
    ):
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if base_prompt not in BASE_PROMPTS:
            raise ValueError(f"unsupported Codex base prompt: {base_prompt}")
        if native_tools not in ("default", "robot"):
            raise ValueError(f"unsupported Codex native tools mode: {native_tools}")
        self._native_tools = native_tools
        self._model = model
        self._timeout_s = timeout_s
        self._deadline = None if timeout_s is None else time.monotonic() + timeout_s
        self._reasoning_effort = reasoning_effort
        self._cwd = cwd or "."
        self._api_key = api_key
        self._mcp_timeout_s = mcp_timeout_s
        self._mcp_parallel_dispatch = mcp_parallel_dispatch
        self._base_prompt = base_prompt
        self._web_search = web_search
        self._agent_python = validate_agent_python(agent_python)
        self._sdk_events = CodexAgentEventAdapter()
        self._state: dict[str, Any] = {}
        self._worker: threading.Thread | None = None
        self._cancel_reason: str | None = None
        self._mcp_server = None
        self._instructions_dir: TemporaryDirectory | None = None
        self._checkpoint = None

    capabilities = AgentCapabilities(tool_event_source="agent")

    def model_runtime(self, profile, event_bus=None):
        trim_on = os.getenv("RD_CODEX_TRIM", "0") == "1"
        ckpt_on = os.getenv("RD_OPERATOR_CHECKPOINT", "0") == "1"
        self._checkpoint = OperatorCheckpoint(event_bus) if (self._native_tools == "robot" and ckpt_on) else None
        protocol = (RobotToolsProtocol(self._checkpoint, trim=trim_on)
                    if self._native_tools == "robot" else ResponsesProtocol())
        return ModelRuntime(
            "codex_responses", build_provider_adapter(profile, client_protocol=self.model_protocol), protocol,
            self.responses_binding(event_bus), finalize_model_records,
        )

    def finalize_without_provider(self, result, session_dir):
        if session_dir is not None and result.trace_format == "codex_responses":
            result.train_error = "Codex trusted SFT export requires --provider-url so provider traffic can be recorded"

    def responses_binding(self, event_bus: EventBus | None = None):
        self._sdk_events = CodexAgentEventAdapter()
        # 0.147 registers these functions even when absent from model declarations.
        blocked = frozenset({"write_stdin", "list_mcp_resources", "list_mcp_resource_templates",
                             "read_mcp_resource"}) if self._native_tools == "robot" else frozenset()
        if self._native_tools == "robot" and os.getenv("RD_TWIN_QUERY_CROPS") == "1":
            blocked |= {"view_image"}
        return CodexResponsesBinding(event_bus=event_bus, sdk_events=self._sdk_events,
                                     blocked_functions=blocked, checkpoint=self._checkpoint)

    def cancel(self, reason: str) -> None:
        if getattr(self, "_code_policy", None) is not None:
            self._code_policy.revoke()
        self._cancel_reason = self._state.get("stop_reason") or reason
        self._state["stop_reason"] = self._cancel_reason
        self._interrupt(self._state)

    def close(self) -> None:
        try:
            worker = self._worker
            if worker is not None and worker.is_alive():
                self.cancel(self._cancel_reason or "cancelled")
                worker.join(timeout=15)
                if worker.is_alive():
                    raise RuntimeError("Codex SDK worker did not stop during cleanup")
            self._worker = None
        finally:
            try:
                if self._mcp_server is not None:
                    self._mcp_server.stop()
                    self._mcp_server = None
            finally:
                if self._instructions_dir is not None:
                    self._instructions_dir.cleanup()
                    self._instructions_dir = None

    def run(
        self,
        *,
        prompt: Prompt,
        task: str,
        toolkit: Toolkit,
        executor: ToolExecutor,
        max_turns: int = 0,
        event_bus: EventBus | None = None,
        session_dir: Path | None = None,
        model_endpoint: str | None = None,
        code_policy: CodePolicyContext | None = None,
    ) -> AgentResult:
        """Run a Codex SDK session."""
        if self._native_tools == "robot" and not model_endpoint:
            raise ValueError("robot native tools require the operator provider gateway")
        self._code_policy = code_policy
        if self._checkpoint is not None:
            self._checkpoint.attach(toolkit, executor)
        if self._deadline is not None and time.monotonic() >= self._deadline:
            return AgentResult(
                stop_reason="wall_time_limit",
                message="Episode deadline reached during startup",
            )
        if self._base_prompt == "robot" and not (prompt.system or "").strip():
            raise ValueError("robot base prompt requires a nonempty Prompt.system")
        try:
            import openai_codex
        except ImportError:
            raise RuntimeError("pip install openai-codex")

        from twin_rua.services.mcp.http import HttpMcpServer
        from . import landlock_exec

        if event_bus:
            event_bus.emit(
                AgentRunStarted(
                    instruction=task,
                    model=self._model or "",
                    agent_backend="codex",
                    tool_event_source="execution" if code_policy else self.capabilities.tool_event_source,
                )
            )

        sdk_events = self._sdk_events
        receipt_guard = _receipt_guard_enabled()
        if self._native_tools == "robot" and receipt_guard:
            mcp_server = _RobotMcpServer(executor, event_bus=event_bus, session_dir=session_dir)
        else:
            mcp_server = HttpMcpServer(executor, event_bus=event_bus)
        self._mcp_server = mcp_server
        mcp_url = mcp_server.start()
        logger.debug("MCP HTTP endpoint: %s", mcp_url)

        config_overrides = _sdk_config_overrides(
            mcp_url,
            self._reasoning_effort,
            self._mcp_timeout_s,
            mcp_parallel_dispatch=self._mcp_parallel_dispatch,
            web_search=self._web_search,
        )
        if self._native_tools == "robot":
            config_overrides.extend([
                'web_search="disabled"', 'tools.update_plan.enabled=false',
                'tools.experimental_request_user_input.enabled=false',
                'features.multi_agent=false', 'features.goals=false', 'features.shell_tool=true', 'features.unified_exec=true',
                'features.view_image=false' if os.getenv('RD_TWIN_QUERY_CROPS') == '1' else 'features.view_image=true',
            ])
            if receipt_guard:
                config_overrides.append(f'tool_output_token_limit={_ROBOT_TOOL_OUTPUT_TOKENS}')
        turn_input = prompt.flatten()
        instructions_dir = None
        if session_dir is not None:
            session_dir = Path(session_dir).resolve()
            for name in ("artifacts", "images", "tool-receipts", "scratch"):
                (session_dir / name).mkdir(parents=True, exist_ok=True)
        if self._base_prompt == "robot":
            if session_dir is None:
                if self._instructions_dir is None:
                    self._instructions_dir = TemporaryDirectory(prefix="twin-rua-codex-")
                instructions_dir = Path(self._instructions_dir.name)
            else:
                instructions_dir = session_dir
            instructions = instructions_dir / "codex_base_instructions.md"
            instructions.write_text(prompt.system, encoding="utf-8")
            turn_input = prompt.user
            (instructions_dir / "codex_user_input.md").write_text(turn_input, encoding="utf-8")
            if os.environ.get("TWIN_RUA_OFFICIAL_ONLY"):
                from twin_rua.integrations.robodojo.official_prompt import verify
                verify(instructions_dir)
            # Preserve assembled roles: system replaces SDK instructions; user contains only the task input.
            config_overrides.append(f"model_instructions_file={json.dumps(str(instructions.resolve()))}")
        if prompt.images:
            from base64 import b64encode
            turn_input = [openai_codex.TextInput(text=turn_input), *(
                openai_codex.ImageInput(url=f"data:{image.mime_type};base64,{b64encode(image.data).decode('ascii')}")
                for image in prompt.images
            )]
        local_gateway = bool(os.environ.get("TWIN_RUA_METRICS_ONLY"))
        if model_endpoint:
            provider_key = "TWIN_RUA_SESSION_TOKEN" if local_gateway else "TWIN_RUA_CODEX_KEY"
            config_overrides.extend(
                [
                    'model_provider="twin_rua_proxy"',
                    'model_providers.twin_rua_proxy.name="twin_rua_proxy"',
                    f'model_providers.twin_rua_proxy.base_url="{model_endpoint}"',
                    'model_providers.twin_rua_proxy.wire_api="responses"',
                    f'model_providers.twin_rua_proxy.env_key="{provider_key}"',
                ]
            )

        effective_cwd = Path(code_policy.cwd if code_policy else self._cwd).resolve()
        ep_tmp = (session_dir / "scratch" if session_dir is not None else effective_cwd) / ".tmp"
        ep_tmp.mkdir(parents=True, exist_ok=True)
        shell_env = {
            **(code_policy.env if code_policy else {}),
            "TMPDIR": str(ep_tmp), "TMP": str(ep_tmp), "TEMP": str(ep_tmp),
            "TMPPREFIX": str(ep_tmp / "zsh"), "MPLCONFIGDIR": str(ep_tmp / "matplotlib"),
        }
        env = {**os.environ, **shell_env}
        private = ("TWIN_RUA_MAINTAINER_SKILLS", "TWIN_RUA_MAINTAINER_HOME", "RD_MAINTAINER_REASONING_EFFORT", "TWIN_WRITER_LOCAL_TOKEN")
        for key in private:
            env.pop(key, None)
        shell_excluded = (*private, "TWIN_RUA_API_KEY", "TWIN_RUA_CODEX_KEY")
        config_overrides.append(f"shell_environment_policy.exclude={json.dumps(shell_excluded)}")
        config_overrides.extend(
            f"shell_environment_policy.set.{key}={json.dumps(value)}"
            for key, value in shell_env.items() if key not in shell_excluded
        )
        if self._agent_python is not None:
            python_bin = str(Path(self._agent_python).parent)
            env["PATH"] = python_bin + os.pathsep + env.get("PATH", os.defpath)
            # Profiles and snapshots can restore a different PATH after SDK startup.
            config_overrides.extend([
                f"shell_environment_policy.set.PATH={json.dumps(env['PATH'])}",
                "shell_environment_policy.experimental_use_profile=false",
                "allow_login_shell=false",
                "features.shell_snapshot=false",
            ])
        if session_dir is not None and model_endpoint:
            home = Path(env["HOME"]) if os.environ.get("TWIN_RUA_OFFICIAL_ONLY") else session_dir
            env["CODEX_HOME"] = str(home / ".codex")
            Path(env["CODEX_HOME"]).mkdir(parents=True, exist_ok=True)
        # The SDK overlays its environment onto os.environ at process launch.
        # Codex app-server uses TWIN_RUA_SESSION_TOKEN (local_gateway) or TWIN_RUA_CODEX_KEY, never TWIN_RUA_API_KEY.
        env["TWIN_RUA_API_KEY"] = ""
        if not local_gateway and self._api_key:
            env["TWIN_RUA_CODEX_KEY"] = self._api_key

        cmd, policy = _codex_app_server(env, config_overrides)
        if self._agent_python is not None:
            bin_dir = Path(self._agent_python).parent
            policy["read_exec"].extend((bin_dir, bin_dir.parent))
        if instructions_dir is not None:
            policy["read_only"].extend((instructions_dir / "codex_base_instructions.md",
                                        instructions_dir / "codex_user_input.md"))
        policy["rw"].extend((effective_cwd, ep_tmp, "/dev/shm"))
        if session_dir is not None:
            policy["rw"].append(session_dir / "scratch")
            policy["read_only"].extend(session_dir / name for name in ("artifacts", "images", "tool-receipts"))
            resources = session_dir / "robot_resources.json"
            if resources.exists():
                policy["read_only"].append(resources)
        if env.get("CODEX_HOME"):
            policy["rw"].append(env["CODEX_HOME"])
        if env.get("HOME") and sys.platform == "linux":
            import pwd
            home = Path(env["HOME"]).resolve()
            if home != Path(pwd.getpwuid(os.getuid()).pw_dir).resolve():
                for key in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
                    if env.get(key) and home in Path(env[key]).resolve().parents:
                        policy["rw"].append(env[key])
        endpoint = urlsplit(model_endpoint or "https://localhost")
        policy["tcp_connect_ports"] = [
            urlsplit(mcp_url).port, endpoint.port or (80 if endpoint.scheme == "http" else 443),
        ]
        # The SDK overlays env on os.environ. Strip inherited private keys at exec.
        launch = landlock_exec.build_launch_args(
            sys.executable, policy, cmd, unset_env=private if any(key in os.environ for key in private) else (),
        )
        codex_config = openai_codex.CodexConfig(
            launch_args_override=launch,
            config_overrides=tuple(config_overrides),
            cwd=str(effective_cwd),
            env=env,
            # Avoid experimental app-server API fields to preserve provider compatibility.
            experimental_api=False,
        )

        turn_options = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": str(effective_cwd),
            "model": self._model,
            # codex-cli 0.147.0's bwrap fails under Ubuntu 24.04 userns restrictions.
            # landlock_exec confines app-server before launch and every exec_command inherits it.
            "sandbox": openai_codex.Sandbox.full_access,
        }

        self._cancel_reason = None
        state = self._state = {}
        episode = prepared_episode(toolkit)
        # With checkpoints enabled, confirmed delivery already resets the review before the next request.
        if self._checkpoint is None:
            state["on_compaction"] = getattr(episode, "reset_finish_confirmation", None)
        stopped = threading.Event()

        def run_worker():
            try:
                self._run_sdk_session(
                    openai_codex, codex_config, turn_options,
                    turn_input, max_turns, state, event_bus, sdk_events,
                    code_policy=code_policy,
                    episode_ended=lambda: _get(_get(episode, "state"), "ended") is True,
                    deadline=self._deadline,
                )
            finally:
                stopped.set()

        worker = threading.Thread(target=run_worker, name="codex-sdk", daemon=True)

        self._worker = worker
        started = time.time()
        worker.start()
        error: str | None = None

        # Interrupting Thread.join can mark a live thread stopped on some Python versions.
        # Wait on explicit completion so cleanup never freezes records before the worker exits.
        interrupted = False
        try:
            stopped.wait(None if self._deadline is None else max(0.0, self._deadline - time.monotonic()))
        except KeyboardInterrupt:
            interrupted = True
            self.cancel("interrupted")
        if not stopped.is_set():
            if not interrupted:
                self.cancel("wall_time_limit")
            if not stopped.wait(timeout=15):
                error = "Codex SDK did not stop after cancellation"
        if error is None and "error" in state:
            error = str(state["error"])

        elapsed = time.time() - started
        texts = state.get("texts", [])
        turns_used = state.get("turns", 0)
        tool_calls = state.get("tool_calls", 0)
        steps = state.get("steps", 0)
        finish_request = code_policy.finish_request() if code_policy else state.get("finish_request")

        if finish_request:
            message = (
                finish_request.get("summary", "")
                or finish_request.get("message", "")
                or "\n".join(texts)
            )
        elif texts:
            message = "\n".join(texts)
        elif error:
            message = ""
        elif tool_calls > 0 or steps > 0:
            if state.get("stop_reason") == "native_end" or state.get("native_ended"):
                message = f"Episode ended natively after {tool_calls} tool call(s)"
            else:
                message = f"Codex session ended after {tool_calls} tool call(s) without assistant text"
        else:
            message = "Codex session ended without output (no agent messages or tool calls)"
            if tb := state.get("traceback"):
                logger.debug("traceback:\n%s", tb)

        success = finish_request is not None
        if code_policy:
            success = success and bool(state.get("completed")) and not error and not state.get("stop_reason")

        result = AgentResult(
            success=success,
            message=message,
            error=error,
            stop_reason=state.get("stop_reason"),
            turns_used=turns_used,
            tool_calls=tool_calls,
            steps_used=steps,
            elapsed_s=elapsed,
            main_thread_id=str(state.get("thread_id") or ""),
            trace_format="codex_responses",
            traceback=state.get("traceback"),
        )
        if interrupted:
            result.success = False
            result.stop_reason = "interrupted"
            result.error = "Interrupted by user (Ctrl-C)"
            raise AgentInterrupted(result)
        return result

    @staticmethod
    def _run_sdk_session(
        openai_codex: Any,
        config: Any,
        turn_options: dict,
        turn_input: Any,
        max_turns: int,
        state: dict[str, Any],
        event_bus: EventBus | None,
        sdk_events: CodexAgentEventAdapter | None = None,
        *,
        code_policy: CodePolicyContext | None = None,
        episode_ended: Any = None,
        deadline: float | None = None,
        max_continuation_nudges: int | None = None,
    ) -> None:
        """Run the Codex session in a worker thread."""
        bus = event_bus
        sdk_events = sdk_events or CodexAgentEventAdapter()

        try:
            # Update shared counts as events arrive so result.json preserves completed turns
            # and calls even when the session is interrupted or exits with an error.
            state.update(texts=[], turns=0, tool_calls=0, steps=0, finish_request=None, pending_reasoning=False)
            texts = state["texts"]

            with openai_codex.Codex(config=config) as codex:
                state["codex"] = codex
                thread = codex.thread_start(**turn_options)
                # Subsequent turns inherit the sandbox selected by thread_start.
                turn_options = {key: value for key, value in turn_options.items() if key != "sandbox"}
                state["thread"] = thread
                state["thread_id"] = str(thread.id)
                main_activity = sdk_events.set_main_agent(state["thread_id"])
                if bus:
                    bus.emit(main_activity)

                source = CodexEventSource(codex, openai_codex.__version__, bus, sdk_events) if bus else nullcontext()
                with source:
                    limit = os.getenv("RD_CODEX_MAX_CONTINUATION_NUDGES", "6")
                    try:
                        max_nudges = max(0, int(limit if max_continuation_nudges is None else max_continuation_nudges))
                    except ValueError:
                        max_nudges = 6
                    nudges, next_input = 0, turn_input
                    while True:
                        prev_steps = state["steps"]
                        state.update(completed=False, turn_failed=False)
                        state["turn"] = thread.turn(next_input, **turn_options)
                        _consume_main_turn(state["turn"], state, texts, max_turns, bus, sdk_events)
                        native_stop = bool(state.get("native_ended") or (episode_ended is not None and episode_ended()))
                        no_finish = (
                            state["finish_request"] is None
                            and (code_policy is None or code_policy.finish_request() is None)
                        )
                        if (not no_finish
                            or not state["completed"] or state["turn_failed"] or state.get("error")
                            or state.get("stop_reason") or native_stop
                            or (max_turns > 0 and state["turns"] >= max_turns)
                            or (deadline is not None and time.monotonic() >= deadline)
                            or nudges >= max_nudges or (nudges > 0 and state["steps"] == prev_steps)):
                            if native_stop and no_finish and not state.get("stop_reason"):
                                state["stop_reason"] = "native_end"
                            break
                        nudges += 1
                        state["continuation_nudges"] = nudges
                        logger.info("Codex turn completed without finish (turns=%d, tool_calls=%d). Sending nudge %d/%d",
                                    state["turns"], state["tool_calls"], nudges, max_nudges)
                        next_input = _CONTINUATION_NUDGE
        except Exception as e:
            # Interrupting an SDK stream can raise while unwinding the expected stop.
            if state.get("stop_reason") in {"max_turns", "wall_time_limit", "native_end"}:
                return
            import traceback

            state["error"] = f"{type(e).__name__}: {e}"
            state["traceback"] = traceback.format_exc()
            logger.error("codex session error: %s", state["error"])

    @staticmethod
    def _interrupt(state: dict[str, Any]) -> None:
        if turn := state.get("turn"):
            try:
                turn.interrupt()
            except Exception:
                pass
        if codex := state.get("codex"):
            try:
                codex.close()
            except Exception:
                pass


def _consume_main_turn(
    turn: Any,
    state: dict[str, Any],
    texts: list[str],
    max_turns: int,
    bus: EventBus | None,
    sdk_events: CodexAgentEventAdapter,
) -> None:
    """Consume the main turn; CodexEventSource publishes agent activity."""
    for event in turn.stream():
        method = _get(event, "method", "")
        payload = _get(event, "payload")
        logger.debug("codex event: method=%s payload=%s", method, _summarize(payload))

        if method == "turn/completed":
            state["completed"] = True
            turn_obj = _unwrap(_get(payload, "turn"))
            status = _get(turn_obj, "status", "")
            status_val = getattr(status, "value", status)
            if str(status_val).lower() not in {"", "completed"}:
                state["turn_failed"] = True
            if state["pending_reasoning"]:
                logger.warning(
                    "Codex turn completed with reasoning only; "
                    "no assistant message or tool call followed"
                )
            return
        if method not in {"item/completed", "thread/compacted"}:
            continue

        item = _unwrap(_get(payload, "item"))
        item_type = str(_get(item, "type", ""))
        agent_id = sdk_events.agent_id_from_payload(payload)
        if not sdk_events.is_main(agent_id):
            continue

        if item_type == "contextCompaction" or method == "thread/compacted":
            if reset := state.get("on_compaction"):
                reset()
            continue
        if item_type == "reasoning":
            state["pending_reasoning"] = True
            if bus and (text := _reasoning_summary(item)):
                bus.emit(ReasoningSummary(text=text))
            continue

        if item_type == "agentMessage":
            if max_turns > 0 and state["turns"] >= max_turns:
                state["stop_reason"] = "max_turns"
                turn.interrupt()
                return
            text = str(_get(item, "text", "")).strip()
            if text:
                state["pending_reasoning"] = False
                texts.append(text)
                state["turns"] += 1
                state["steps"] += 1
                if bus:
                    bus.emit(AssistantText(text=text, agent_step=state["steps"], turn=state["turns"]))
            continue

        if item_type not in {"mcpToolCall", "dynamicToolCall", "commandExecution", "fileChange"}:
            continue

        state["pending_reasoning"] = False
        state["tool_calls"] += 1
        state["steps"] += 1
        if item_type in {"mcpToolCall", "dynamicToolCall"}:
            name = str(_get(item, "tool", ""))
            result = _get(item, "result", {})
            structured = _get(result, "structured_content") or _get(result, "structuredContent")
            outputs = [structured]
            for content in (_get(result, "content") or _get(item, "contentItems") or []):
                body = _get(content, "text")
                if isinstance(body, str):
                    try:
                        outputs.append(json.loads(body))
                    except ValueError:
                        continue
            for output in outputs:
                if not isinstance(output, dict):
                    continue
                if (
                    output.get("ended") is True
                    or output.get("already_ended") is True
                    or (isinstance(output.get("state"), dict) and output["state"].get("ended") is True)
                    or (isinstance(output.get("feedback"), dict) and output["feedback"].get("stop_reason") == "native_end")
                ):
                    state["native_ended"] = True
            if _is_finish_tool(name):
                if any(isinstance(output, dict) and output.get("already_ended") is True for output in outputs):
                    state["stop_reason"] = "native_end"
                    turn.interrupt()
                    return
                if any(isinstance(output, dict) and output.get("submitted") is True for output in outputs):
                    state["finish_request"] = _arguments(item)
                continue


# Helpers


def _summarize(value: Any, max_len: int = 200) -> str:
    """Condense a payload into a readable debug string."""
    try:
        s = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        s = repr(value)
    return s[:max_len] + "..." if len(s) > max_len else s


_CONTINUATION_NUDGE = (
    "The episode is still active (ended=false). Inspect the current scene and remaining requirements "
    "(including object states, arm return-to-initial poses, and gripper opening) and execute the next tool call now."
)


def _is_finish_tool(name: str) -> bool:
    normalized = name.lower()
    return normalized == "finish" or normalized.endswith("__finish")


def _reasoning_summary(item: Any) -> str:
    """Extract the public summary from an SDK reasoning item."""
    value = _get(item, "summary") or _get(item, "content")
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, (list, tuple)):
        return ""

    parts = []
    for block in value:
        text = _get(_unwrap(block), "text", "")
        if text := str(text).strip():
            parts.append(text)
    return "\n\n".join(parts)


def _sdk_config_overrides(
    mcp_url: str,
    reasoning_effort: str,
    mcp_timeout_s: int | None = None,
    *,
    mcp_parallel_dispatch: bool = False,
    web_search: str | None = None,
) -> list[str]:
    """Return provider-independent Codex runtime configuration."""
    overrides = [
        f'mcp_servers.twin_rua.url="{mcp_url}"',
        # Control only Codex dispatch; model batching and background execution have separate owners.
        f"mcp_servers.twin_rua.supports_parallel_tool_calls={str(mcp_parallel_dispatch).lower()}",
        f'model_reasoning_effort="{reasoning_effort}"',
    ]
    if web_search is not None:
        overrides.append(f"web_search={json.dumps(web_search)}")
    if mcp_timeout_s is not None:
        if mcp_timeout_s <= 0:
            raise ValueError("mcp_timeout_s must be positive")
        overrides.append(f"mcp_servers.twin_rua.tool_timeout_sec={mcp_timeout_s}")
    return overrides
