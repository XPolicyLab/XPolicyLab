"""A minimal MCP server (streamable HTTP, JSON responses, stateless) on the standard library.

The codex child reaches the planner's tools through ``mcp_servers.<name>.url``; this server answers JSON-RPC 2.0
POSTs on one path: ``initialize``, ``ping``, ``tools/list`` and ``tools/call``; notifications get 202. A GET (the
optional server-sent-event stream) gets 405, which the transport allows. Tool calls run one at a time.

A tool is ``Tool(name, description, input_schema, handler)``; the handler takes the arguments dict and returns
``(content, is_error)`` where content is a list of MCP blocks (:func:`text_block`, :func:`image_block`).
"""

from __future__ import annotations

import base64
import json
import socket
import threading
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], tuple[list, bool]]


def text_block(text: str) -> dict:
    return {"type": "text", "text": str(text)}


def image_block(path) -> dict:
    path = Path(path)
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return {"type": "image", "data": base64.b64encode(path.read_bytes()).decode("ascii"), "mimeType": mime}


class McpServer:
    def __init__(self, tools: list[Tool], *, name: str = "innerloop", host: str = "127.0.0.1", port: int = 0,
                 path: str = "/mcp", log: Callable[[dict], None] | None = None):
        self.tools = {t.name: t for t in tools}
        self.name, self.host, self.path = name, host, path.rstrip("/") or "/mcp"
        self.port = port or self._free_port(host)
        self.log = log or (lambda event: None)
        self._lock = threading.Lock()
        self._server = None
        self._thread = None

    @staticmethod
    def _free_port(host: str) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((host, 0))
            return int(s.getsockname()[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}{self.path}"

    # -- JSON-RPC -----------------------------------------------------------------------------------------
    def handle(self, message: dict) -> dict | None:
        """The response to one JSON-RPC message (None for a notification)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        method, ident = message.get("method"), message.get("id")
        if ident is None:  # a notification, or a response to a server request we never send
            return None
        params = message.get("params") or {}
        try:
            if method == "initialize":
                asked = str(params.get("protocolVersion") or "")
                version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
                result = {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": {"name": self.name, "version": "0.1.0"}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                                    for t in self.tools.values()]}
            elif method == "tools/call":
                result = self.call(str(params.get("name") or ""), params.get("arguments") or {})
            else:
                return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"method not found: {method}"}}
        except Exception as exc:  # noqa: BLE001 - reported to the client, never raised into the HTTP thread
            return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"}}
        return {"jsonrpc": "2.0", "id": ident, "result": result}

    def call(self, name: str, arguments: dict) -> dict:
        tool = self.tools.get(name.split("__")[-1])
        if tool is None:
            return {"content": [text_block(f"Unknown tool {name!r}; no action executed.")], "isError": True}
        with self._lock:
            self.log({"event": "tool_call", "tool": tool.name})
            try:
                content, is_error = tool.handler(arguments if isinstance(arguments, dict) else {})
            except Exception as exc:  # noqa: BLE001 - a tool error is feedback for the planner
                content, is_error = [text_block(f"Tool error: {type(exc).__name__}: {exc}")], True
                self.log({"event": "tool_exception", "tool": tool.name, "traceback": traceback.format_exc()[-4000:]})
        return {"content": content, "isError": bool(is_error)}

    # -- HTTP ----------------------------------------------------------------------------------------------
    def start(self) -> str:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # quiet
                pass

            def _send(self, code: int, body: bytes = b"", content_type: str = "application/json"):
                self.send_response(code)
                if body:
                    self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                self._send(405, b'{"error":"server-sent events are not offered"}')

            def do_DELETE(self):  # noqa: N802
                self._send(200)

            def do_POST(self):  # noqa: N802
                if self.path.rstrip("/") != server.path:
                    self._send(404, b'{"error":"not found"}')
                    return
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    payload = json.loads(self.rfile.read(length) or b"null")
                except ValueError:
                    self._send(400, json.dumps({"jsonrpc": "2.0", "id": None,
                                                "error": {"code": -32700, "message": "parse error"}}).encode())
                    return
                if isinstance(payload, list):
                    replies = [r for r in (server.handle(m) for m in payload) if r is not None]
                    body = json.dumps(replies).encode() if replies else b""
                else:
                    reply = server.handle(payload)
                    body = json.dumps(reply).encode() if reply is not None else b""
                if body:
                    self._send(200, body)
                else:
                    self._send(202)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="innerloop-mcp", daemon=True)
        self._thread.start()
        return self.url

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = self._thread = None
