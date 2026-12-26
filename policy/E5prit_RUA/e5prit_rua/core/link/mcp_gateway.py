"""Pure-stdlib MCP stdio gateway bridging JSON-RPC messages over a UNIX domain socket."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import select
import socket
import sys
from typing import Any, Callable, Optional, TextIO

from e5prit_rua.core import __version__

PROTOCOL_VERSION = "2025-06-18"
_TIMEOUT_ENV = "E5PRIT_RUA_MCP_TIMEOUT"
_MIN_WAIT_SEC = 5.0
_RPC_PARSE_ERR = -32700
_RPC_UNKNOWN_ERR = -32601
_RPC_CALL_ERR = -32000


def _compute_socket_timeout(explicit: Optional[float]) -> Optional[float]:
    candidate = explicit if explicit is not None else os.environ.get(_TIMEOUT_ENV)
    if candidate is None:
        return None
    val = float(candidate)
    return None if val <= 0.0 else max(_MIN_WAIT_SEC, val)


def _make_ok_frame(req_id: Any, body: Any) -> dict[str, Any]:
    return dict(jsonrpc="2.0", id=req_id, result=body)


def _make_err_frame(req_id: Any, code: int, detail: str) -> dict[str, Any]:
    return dict(jsonrpc="2.0", id=req_id, error=dict(code=code, message=detail))


def _text_block(value: Any) -> dict[str, str]:
    return dict(type="text", text=str(value))


def pack_mcp_reply(reply: dict[str, Any]) -> dict[str, Any]:
    """Translate a host RPC response dict into MCP tool content blocks."""
    error_only = ("error" in reply) and ("result" not in reply)
    if error_only:
        return dict(content=[_text_block(reply["error"])], isError=True)

    blocks: list[dict[str, Any]] = [_text_block(reply.get("result", ""))]
    extra_ctx = str(reply.get("context") or "").strip()
    if extra_ctx:
        blocks.append(_text_block(extra_ctx))
    for img_b64 in reply.get("images") or ():
        blocks.append(dict(type="image", data=str(img_b64), mimeType="image/jpeg"))
    if bool(reply.get("episode_done")):
        blocks.append(_text_block("Session closed; emit no further calls and wrap up."))
    return dict(content=blocks, isError=not bool(reply.get("ok", False)))


class UdsRpcClient:
    """Newline-delimited JSON RPC client over a host UNIX stream socket."""

    def __init__(self, path: str, timeout: Optional[float] = None) -> None:
        self.path = str(path)
        self.timeout = _compute_socket_timeout(timeout)
        self.sock: Optional[socket.socket] = None
        self.reader: Any = None
        self._dial_socket()

    def close(self) -> None:
        handles = (self.reader, self.sock)
        self.reader = None
        self.sock = None
        for obj in handles:
            if obj is not None:
                with contextlib.suppress(OSError):
                    obj.close()

    def _remote_eof(self) -> bool:
        fd_obj = self.sock
        if fd_obj is None:
            return True
        try:
            readable, _, _ = select.select([fd_obj], [], [], 0)
            return bool(readable) and fd_obj.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _dial_socket(self) -> None:
        self.close()
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(self.timeout)
        conn.connect(self.path)
        self.sock = conn
        self.reader = conn.makefile("rb")

    def _ensure_and_send(self, frame_bytes: bytes) -> None:
        for try_num in (0, 1):
            if self.sock is None or self.reader is None or self._remote_eof():
                try:
                    self._dial_socket()
                except OSError as io_err:
                    self.close()
                    raise ConnectionError(f"cannot reach host socket: {io_err}") from io_err
            conn = self.sock
            if conn is None:
                raise ConnectionError("host socket unexpectedly unset")
            try:
                conn.settimeout(self.timeout)
                conn.sendall(frame_bytes)
                return
            except (BrokenPipeError, ConnectionResetError) as io_err:
                # Retry once only when the send failed prior to delivery.
                self.close()
                if try_num == 1:
                    raise ConnectionError(f"cannot reach host socket: {io_err}") from io_err

    def _await_response(self) -> dict[str, Any]:
        # Never retransmit after sending so side effects run at most once.
        buf_reader = self.reader
        if buf_reader is None:
            raise ConnectionError("host reader unexpectedly unset")
        try:
            resp_bytes = buf_reader.readline()
        except OSError as io_err:
            self.close()
            raise ConnectionError(f"host reply failed (no retry): {io_err}") from io_err
        if not resp_bytes:
            self.close()
            raise ConnectionError("host closed UNIX socket")
        return json.loads(resp_bytes.decode("utf-8"))

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Transmit one JSON command and decode its matching reply object."""
        encoded = f"{json.dumps(payload)}\n".encode("utf-8")
        self._ensure_and_send(encoded)
        return self._await_response()


def _rpc_init(_cli: UdsRpcClient, role: str, params: dict[str, Any]) -> dict[str, Any]:
    ver = params.get("protocolVersion") or PROTOCOL_VERSION
    return dict(
        protocolVersion=ver,
        capabilities=dict(tools=dict(listChanged=False)),
        serverInfo=dict(name=f"e5prit-rua-{role}", version=__version__),
        instructions="E5pritRUA manipulation perception and execution tools.",
    )


def _rpc_ping(_cli: UdsRpcClient, _role: str, _params: dict[str, Any]) -> dict[str, Any]:
    return {}


def _rpc_tools_list(cli: UdsRpcClient, role: str, _params: dict[str, Any]) -> dict[str, Any]:
    reply = cli.request(dict(op="tools", role=role))
    return dict(tools=reply["tools"])


def _rpc_tools_call(cli: UdsRpcClient, role: str, params: dict[str, Any]) -> dict[str, Any]:
    cmd = dict(op="call", role=role, name=params.get("name"), arguments=params.get("arguments") or {})
    return pack_mcp_reply(cli.request(cmd))


_RpcCallback = Callable[[UdsRpcClient, str, dict[str, Any]], dict[str, Any]]
_RPC_HANDLERS: dict[str, _RpcCallback] = {
    "initialize": _rpc_init,
    "ping": _rpc_ping,
    "tools/list": _rpc_tools_list,
    "tools/call": _rpc_tools_call,
}


def _decode_incoming(raw_text: str) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    try:
        return json.loads(raw_text), None
    except ValueError:
        return None, _make_err_frame(None, _RPC_PARSE_ERR, "parse error")


def _process_rpc_line(client: UdsRpcClient, role: str, raw_text: str) -> Optional[dict[str, Any]]:
    doc, parse_err = _decode_incoming(raw_text)
    if parse_err is not None or doc is None:
        return parse_err
    req_id = doc.get("id")
    if req_id is None:
        return None
    rpc_method = doc.get("method")
    callback = _RPC_HANDLERS.get(rpc_method)
    if callback is None:
        return _make_err_frame(req_id, _RPC_UNKNOWN_ERR, f"unknown method {rpc_method}")
    try:
        result_body = callback(client, role, doc.get("params") or {})
    except Exception as call_err:  # noqa: BLE001
        return _make_err_frame(req_id, _RPC_CALL_ERR, f"{type(call_err).__name__}: {call_err}")
    return _make_ok_frame(req_id, result_body)


def _emit_frame(stream: TextIO, frame: dict[str, Any]) -> None:
    stream.write(f"{json.dumps(frame)}\n")
    stream.flush()


def run_stdio_bridge(
    client: UdsRpcClient, role: str, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout,
) -> None:
    """Loop over stdin JSON-RPC frames and forward replies to stdout until EOF."""
    for entry in stdin:
        if not entry.strip():
            continue
        response = _process_rpc_line(client, role, entry)
        if response is not None:
            _emit_frame(stdout, response)


def _parse_cli_args(argv: Optional[list[str]]) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--role", default="task")
    ap.add_argument("--timeout", type=float, default=None)
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    opts = _parse_cli_args(argv)
    bridge_client = UdsRpcClient(opts.socket, timeout=opts.timeout)
    try:
        run_stdio_bridge(bridge_client, opts.role)
    finally:
        bridge_client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
