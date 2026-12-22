"""Bind Codex Responses exchanges to agent identities and tool delivery events."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from twin_rua.events import EventBus, ToolCallBatch
from twin_rua.provider.contracts import PreparedReply, RequestContext
from twin_rua.provider.protocols.responses import order_function_call_completions
from twin_rua.telemetry.logging import get_logger

logger = get_logger("codex")

from .events import CodexAgentEventAdapter, _emit_events

def _emit_provider_batch(
    bus: EventBus | None,
    adapter: CodexAgentEventAdapter,
    batch_id: str,
    metadata: Mapping[str, Any],
    calls: tuple[dict[str, Any], ...],
) -> None:
    if bus is None:
        return
    activities = adapter.from_provider_batch(batch_id, metadata, calls)
    _emit_events(bus, activities)
    batch = activities[-1]
    # ToolCallBatch feeds the main-agent view; AgentActivity carries subagent batches.
    if adapter.is_main(batch.agent_id):
        bus.emit(
            ToolCallBatch(
                batch_id=batch_id,
                tool_names=tuple(str(call.get("name", "")) for call in calls),
                tool_calls=tuple(calls),
            )
        )

def _request_agent_metadata(request: dict[str, Any] | None, *, operator_window=False) -> dict[str, str]:
    """Extract Codex thread relationships without inferring roles from identifiers."""
    if not request:
        return {}
    client = request.get("client_metadata")
    if not isinstance(client, dict):
        return {}
    embedded: dict[str, Any] = {}
    raw = client.get("x-codex-turn-metadata")
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
            if isinstance(value, dict):
                embedded = value
        except ValueError:
            pass
    result = {}
    for key in ("thread_id", "parent_thread_id", "turn_id", "thread_source"):
        value = client.get(key) or embedded.get(key)
        if value:
            result[key] = str(value)
    if operator_window:
        window = client.get("x-codex-window-id") or embedded.get("window_id")
        if window:
            result["window_id"] = str(window)
    if "parent_thread_id" not in result:
        value = client.get("x-codex-parent-thread-id")
        if value:
            result["parent_thread_id"] = str(value)
    return result

def _tool_calls_from_codex_response(response: bytes, blocked: frozenset[str] = frozenset()) -> tuple[dict[str, Any], ...]:
    # Check before a final SSE summary or duplicate call ID can hide a streamed function.
    def checked_name(item):
        name = item.get("name") if isinstance(item, dict) and item.get("type") == "function_call" else None
        if not isinstance(name, str):
            return None
        if name in blocked:
            raise ValueError(f"Undeclared operator tool: {name}")
        return name

    lines = response.decode("utf-8", errors="replace").splitlines()
    payloads: list[dict[str, Any]] = []
    if any(line.startswith("data:") for line in lines):
        for line in lines:
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                continue
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if event.get("type") == "response.completed":
                completed = event.get("response")
                if isinstance(completed, dict):
                    payloads = [completed]
                    break
            if event.get("type") in ("response.output_item.added", "response.output_item.done"):
                item = event.get("item")
                if checked_name(item) and event["type"] == "response.output_item.done":
                    payloads.append({"output": [item]})
    else:
        try:
            payload = json.loads(response)
        except (TypeError, ValueError):
            return ()
        payloads = [payload] if isinstance(payload, dict) else []

    calls: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for payload in payloads:
        for item in payload.get("output") or ():
            if not (name := checked_name(item)):
                continue
            key = item.get("call_id") or item.get("id") or (name, len(calls))
            if key in seen:
                continue
            seen.add(key)
            arguments = item.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    pass
            calls.append(
                {
                    "name": name,
                    "call_id": str(item.get("call_id") or item.get("id") or ""),
                    "arguments": arguments,
                }
            )
    return tuple(calls)


def _compaction_reply(body: bytes):
    """Extract text from a terminal Codex Responses compaction reply."""
    try:
        wire = body.decode("utf-8")
    except UnicodeDecodeError:
        return None
    output = []
    done = None
    try:
        if wire.lstrip().startswith("{"):
            done = json.loads(wire)
        else:
            for line in wire.splitlines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                event = json.loads(raw)
                if event.get("type") == "response.output_item.done":
                    output.append(event.get("item", {}))
                if event.get("type") == "response.completed":
                    done = event.get("response")
    except (TypeError, ValueError):
        return None
    if not isinstance(done, dict) or done.get("status") not in {None, "completed"}:
        return None
    messages = (item for item in done.get("output") or output if isinstance(item, dict)
                and item.get("type") == "message" and item.get("role") == "assistant")
    return done, "\n".join(_plain_text(item.get("content")) for item in messages).strip()


class CodexResponsesBinding:
    """Codex request identity and tool delivery semantics for the HTTP gateway."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        sdk_events: CodexAgentEventAdapter | None = None,
        blocked_functions: frozenset[str] = frozenset(),
        checkpoint=None,
    ) -> None:
        self._checkpoint = checkpoint
        self._blocked_functions = blocked_functions
        self._event_bus = event_bus
        self._sdk_events = sdk_events or CodexAgentEventAdapter()

    def request_context(self, request: dict[str, Any] | None) -> RequestContext:
        # Compaction preserves text and calls; the selected policy still filters images.
        metadata = _request_agent_metadata(request, operator_window=self._checkpoint is not None)
        compacting = _is_compaction_request(request or {})
        if self._checkpoint is not None and compacting and self._sdk_events.is_main(metadata.get("thread_id", "")):
            metadata["operator_compaction"] = "true"
        return RequestContext(metadata=metadata, preserve_history=compacting)

    def prepare_response(
        self,
        body: bytes,
        exchange_id: str,
        metadata: dict[str, str],
    ) -> PreparedReply:
        ordered = order_function_call_completions(body)
        calls = _tool_calls_from_codex_response(ordered, self._blocked_functions)
        try:
            self._sdk_events.prepare_provider_calls(calls)
        except Exception:
            logger.exception("Tool batch prepare callback failed")
        if self._checkpoint is not None and metadata.get("operator_compaction") == "true" and not calls:
            if reply := _compaction_reply(ordered):
                from .checkpoint import clean_summary
                done, text = reply
                summary = clean_summary(text)
                if summary != text:
                    from twin_rua.provider.conversions.responses_chat import encode_response
                    message = dict(type='message', id='msg_'+exchange_id, role='assistant', status='completed',
                                   content=[dict(type='output_text', text=summary, annotations=[])])
                    ordered = encode_response(dict(done, output=[message], status='completed'),
                                              stream=not ordered.lstrip().startswith(b'{'))
                self._checkpoint.prepare(exchange_id, metadata, summary)
        return PreparedReply(ordered, exchange_id, metadata, calls)

    def response_written(self, reply: PreparedReply) -> None:
        if self._checkpoint is not None and reply.metadata.get("operator_compaction") == "true":
            self._checkpoint.delivered(reply.exchange_id)
        if reply.tool_calls:
            try:
                _emit_provider_batch(
                    self._event_bus,
                    self._sdk_events,
                    reply.exchange_id,
                    reply.metadata,
                    reply.tool_calls,
                )
            except Exception:
                logger.exception("Tool batch callback failed")

    def response_failed(self, reply: PreparedReply) -> None:
        if self._checkpoint is not None and reply.metadata.get("operator_compaction") == "true":
            self._checkpoint.discard(reply.exchange_id)
        try:
            self._sdk_events.discard_provider_calls(reply.tool_calls)
        except Exception:
            logger.exception("Tool batch cancel callback failed")

def _is_compaction_request(request: dict[str, Any]) -> bool:
    if request.get("tools"):
        return False
    value = request.get("input")
    if not isinstance(value, list):
        return False
    for item in reversed(value):
        if not isinstance(item, dict):
            continue
        if item.get("type") != "message" or item.get("role") != "user":
            continue
        return "CONTEXT CHECKPOINT COMPACTION" in _plain_text(item.get("content"))
    return False

def _plain_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            str(item.get("text", "")) for item in value if isinstance(item, dict)
        )
    return ""
