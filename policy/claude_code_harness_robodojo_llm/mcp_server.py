"""Local Streamable HTTP MCP server bridging Claude Code tool calls to the main thread.

Claude Code runs as a child process and speaks MCP JSON-RPC 2.0 over HTTP to this server on
``127.0.0.1``. Every ``tools/call`` request is forwarded onto a queue so the evaluation client's
main thread executes ``TASK_ENV`` / ``RobotTools`` synchronously, keeping simulator access
single-threaded and letting the runner exclude simulation time from ``time_limit_s``.

Standard library only.
"""

from __future__ import annotations

import base64
import json
import queue
import secrets
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SERVER_NAME = "robot"
"""The MCP server name in Claude Code; tool names appear as ``mcp__robot__<name>``."""

TOOL_TIMEOUT_MS = 3_600_000
"""How long Claude Code waits for a tool. By default it gives up after a minute, while a long motion or
command goes on. What limits the episode is ``time_limit_s`` and the step limit."""


@dataclass
class McpToolCall:
    """One in-flight ``tools/call`` request waiting for the main thread's result."""

    name: str
    arguments: Any
    done: threading.Event
    result: dict[str, Any] | None = None


def mcp_tool_name(name: str) -> str:
    """The qualified name Claude Code assigns to a tool served by this MCP server."""
    return f"mcp__{SERVER_NAME}__{name}"


def format_tool_result(data: dict[str, Any] | str, images: dict[str, bytes]) -> dict[str, Any]:
    """Return an MCP ``CallToolResult`` with text and base64-encoded JPEG images."""
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for name, image in images.items():
        content.append({"type": "text", "text": f"Image from {name}:"})
        encoded = base64.b64encode(image).decode("ascii")
        content.append({"type": "image", "data": encoded, "mimeType": "image/jpeg"})
    is_error = isinstance(data, dict) and data.get("error") is not None
    return {"content": content, "isError": is_error}


class LocalMcpServer:
    """In-process MCP Streamable HTTP server bound to an ephemeral ``127.0.0.1`` port."""

    def __init__(self, specs: list[dict[str, Any]], events: queue.Queue[tuple[str, Any]]) -> None:
        self._specs = list(specs)
        self._events = events
        self._token = secrets.token_urlsafe(24)
        self._closed = threading.Event()
        self._pending: list[McpToolCall] = []
        self._pending_lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_port}/mcp"

    @property
    def token(self) -> str:
        return self._token

    def mcp_config(self) -> dict[str, Any]:
        """The JSON object passed to Claude Code via ``--mcp-config``."""
        return {
            "mcpServers": {
                SERVER_NAME: {
                    "type": "http",
                    "url": self.url,
                    "headers": {"Authorization": f"Bearer {self._token}"},
                    "timeout": TOOL_TIMEOUT_MS,
                }
            }
        }

    def allowed_tools(self) -> list[str]:
        """The exact qualified tool names to allow via ``--allowedTools``."""
        return [mcp_tool_name(spec["name"]) for spec in self._specs]

    def start(self) -> None:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                if self.path != "/mcp":
                    self._send_empty(404)
                    return
                if self.headers.get("Authorization") != f"Bearer {owner._token}":
                    self._send_empty(401)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length))
                except (ValueError, OSError):
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
                    return
                req_id = body.get("id")
                method = body.get("method")
                params = body.get("params") or {}
                if req_id is None:
                    # JSON-RPC notification (e.g. notifications/initialized).
                    self._send_empty(202)
                    return
                response = owner._handle_rpc(req_id, method, params)
                self._send_json(200, response)

            def do_GET(self) -> None:
                # Server-initiated SSE stream is not needed; 405 signals POST-only Streamable HTTP.
                self._send_empty(405)

            def do_DELETE(self) -> None:
                if self.headers.get("Authorization") != f"Bearer {owner._token}":
                    self._send_empty(401)
                    return
                self._send_empty(200)

            def _send_empty(self, status: int) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                except OSError:
                    pass

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:
                    pass

            def log_message(self, *_: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _handle_rpc(self, req_id: Any, method: Any, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            version = params.get("protocolVersion") or "2025-11-25"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": "1.0.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self._specs}}
        if method == "tools/call":
            if self._closed.is_set():
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": format_tool_result(
                        {"error": {"code": "EPISODE_ENDED", "message": "The episode has ended."}}, {}
                    ),
                }
            call = McpToolCall(
                name=str(params.get("name") or ""),
                arguments=params.get("arguments"),
                done=threading.Event(),
            )
            with self._pending_lock:
                if self._closed.is_set():
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": format_tool_result(
                            {"error": {"code": "EPISODE_ENDED", "message": "The episode has ended."}}, {}
                        ),
                    }
                self._pending.append(call)
            self._events.put(("mcp_call", call))
            call.done.wait()
            with self._pending_lock:
                if call in self._pending:
                    self._pending.remove(call)
            result = call.result or format_tool_result(
                {"error": {"code": "EPISODE_ENDED", "message": "The episode has ended."}}, {}
            )
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"{method} is not served here"},
        }

    def close(self) -> None:
        """Unblock any waiting tool calls and shut down the local HTTP server."""
        self._closed.set()
        with self._pending_lock:
            for call in self._pending:
                if call.result is None:
                    call.result = format_tool_result(
                        {"error": {"code": "EPISODE_ENDED", "message": "The episode has ended."}}, {}
                    )
                call.done.set()
            self._pending.clear()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
