"""Stdlib-only stdio MCP server forwarding tool calls over a UNIX domain socket to the host.

Invoked inside the isolated agent container as:
    python3 -m knowin_agent.bridge.mcp --socket /run/knowin_agent/knowin_agent.sock --role task
"""

from __future__ import annotations

import argparse
import json
import os
import select
import socket
import sys
from typing import Any, Optional

from knowin_agent import __version__

PROTOCOL_VERSION = "2025-06-18"


class SocketClient:
    def __init__(self, path: str, timeout: Optional[float] = None) -> None:
        raw_to = timeout if timeout is not None else os.environ.get("KNOWIN_AGENT_MCP_TIMEOUT")
        self.path = str(path)
        # No read timeout by default: the host deadline and the agent's tool timeout bound each call.
        self.timeout: Optional[float] = None if raw_to is None or float(raw_to) <= 0 else max(5.0, float(raw_to))
        self.sock: Optional[socket.socket] = None
        self.reader: Any = None
        self._connect()

    def _connect(self) -> None:
        self.close()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.path)
        self.sock = sock
        self.reader = sock.makefile("rb")

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(payload).encode("utf-8") + b"\n"
        for attempt in range(2):
            if self.sock is None or self.reader is None or self._peer_closed():
                try:
                    self._connect()
                except OSError as exc:
                    self.close()
                    raise ConnectionError(f"episode host socket unavailable: {exc}") from exc
            assert self.sock is not None and self.reader is not None
            try:
                self.sock.settimeout(self.timeout)
                self.sock.sendall(raw)
                break
            except (BrokenPipeError, ConnectionResetError) as exc:
                # The peer was already gone, so it never read this request; reconnecting is safe.
                self.close()
                if attempt == 1:
                    raise ConnectionError(f"episode host socket unavailable: {exc}") from exc
        # Never resend once the request was delivered: a resend would execute the tool call twice.
        try:
            line = self.reader.readline()
        except OSError as exc:
            self.close()
            raise ConnectionError(f"episode host request failed without a reply (not retried): {exc}") from exc
        if not line:
            self.close()
            raise ConnectionError("episode host closed socket connection")
        return json.loads(line.decode("utf-8"))

    def _peer_closed(self) -> bool:
        """True when the host already closed this idle connection (EOF pending, nothing sent yet)."""
        assert self.sock is not None
        try:
            readable, _, _ = select.select([self.sock], [], [], 0)
            if not readable:
                return False
            return self.sock.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def close(self) -> None:
        if self.reader is not None:
            try:
                self.reader.close()
            except OSError:
                pass
            self.reader = None
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


def format_tool_result(reply: dict[str, Any]) -> dict[str, Any]:
    if "error" in reply and "result" not in reply:
        return {"content": [{"type": "text", "text": str(reply["error"])}], "isError": True}
    content: list[dict[str, Any]] = [
        {"type": "text", "text": str(reply.get("result", ""))},
    ]
    ctx = str(reply.get("context") or "").strip()
    if ctx:
        content.append({"type": "text", "text": ctx})
    for b64_img in reply.get("images") or []:
        content.append({"type": "image", "data": str(b64_img), "mimeType": "image/jpeg"})
    if reply.get("episode_done"):
        content.append({"type": "text", "text": "The episode is over. Stop calling tools and conclude your turn."})
    return {"content": content, "isError": not bool(reply.get("ok", False))}


def serve_stdio(client: SocketClient, role: str, stdin=sys.stdin, stdout=sys.stdout) -> None:
    def emit(msg: dict[str, Any]) -> None:
        stdout.write(json.dumps(msg) + "\n")
        stdout.flush()

    for line in stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            emit({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        ident = msg.get("id")
        if ident is None:
            continue
        method = msg.get("method")
        try:
            if method == "initialize":
                ver = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
                res: Any = {
                    "protocolVersion": ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": f"knowin_agent-{role}", "version": __version__},
                    "instructions": "KnowinAgent robot perception and control tools.",
                }
            elif method == "ping":
                res = {}
            elif method == "tools/list":
                res = {"tools": client.request({"op": "tools", "role": role})["tools"]}
            elif method == "tools/call":
                params = msg.get("params") or {}
                reply = client.request(
                    {
                        "op": "call",
                        "role": role,
                        "name": params.get("name"),
                        "arguments": params.get("arguments") or {},
                    }
                )
                res = format_tool_result(reply)
            else:
                emit({"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"unknown method {method}"}})
                continue
            emit({"jsonrpc": "2.0", "id": ident, "result": res})
        except Exception as exc:  # noqa: BLE001
            emit({"jsonrpc": "2.0", "id": ident, "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"}})


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--role", default="task")
    ap.add_argument("--timeout", type=float, default=None)
    args = ap.parse_args(argv)
    client = SocketClient(args.socket, timeout=args.timeout)
    try:
        serve_stdio(client, args.role)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
