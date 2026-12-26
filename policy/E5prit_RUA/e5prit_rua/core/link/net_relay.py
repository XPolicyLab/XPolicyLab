"""Authenticated HTTP CONNECT allowlist proxy and dual-network TCP relay container."""

from __future__ import annotations

import base64
import contextlib
import hmac
import http.server
import os
import re
import secrets
import select
import socket
import subprocess
import threading
import time
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import urlsplit as _split_url

RELAY_PORT = 3128
CONNECT_TIMEOUT_SEC = float(15)
IO_TIMEOUT_SEC = float(30)
UPSTREAM_SILENCE_SEC = float(300)
UPSTREAM_IDLE_SEC = UPSTREAM_SILENCE_SEC
HTTP_200_STATUS_RE = re.compile(rb"^HTTP/1\.[01]\s+200\b")
ALLOWED_HOSTS: frozenset[str] = frozenset(
    ("api.openai.com", "auth.openai.com", "chatgpt.com", "ab.chatgpt.com", "wham.chatgpt.com")
)

_BUF_SZ = 65536
_MAX_HDR_BYTES = 16384
_LOOPBACK_NAMES = frozenset(("127.0.0.1", "localhost"))
_HOP_BY_HOP = frozenset(("proxy-authorization", "proxy-connection", "connection"))
_PROXY_VARS = ("E5PRIT_RUA_UPSTREAM_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
_BYPASS_VALUES = frozenset(("direct", "none", "off"))
_RELAY_CONTAINER_LIMITS = (
    ("--read-only",),
    ("--cap-drop", "ALL"),
    ("--security-opt", "no-new-privileges"),
    ("--pids-limit", "64"),
    ("--memory", "256m"),
    ("--cpus", "1"),
)

RELAY_SCRIPT = (
    "import contextlib, socket as _sk, sys as _sy, threading as _th\n"
    "dest_addr, bind_port = (_sy.argv[1], int(_sy.argv[2])), int(_sy.argv[3])\n"
    "def _relay_one(src, dst):\n"
    "    try:\n"
    "        while (buf := src.recv(65536)):\n"
    "            dst.sendall(buf)\n"
    "    except OSError:\n"
    "        pass\n"
    "    for ep in (src, dst):\n"
    "        with contextlib.suppress(OSError):\n"
    "            ep.shutdown(_sk.SHUT_RDWR)\n"
    "def _serve(client):\n"
    "    try:\n"
    "        remote = _sk.create_connection(dest_addr, timeout=15)\n"
    "    except OSError:\n"
    "        return client.close()\n"
    "    client.settimeout(300)\n"
    "    remote.settimeout(300)\n"
    "    _th.Thread(target=_relay_one, args=(client, remote), daemon=True).start()\n"
    "    _relay_one(remote, client)\n"
    "listener = _sk.socket()\n"
    "listener.setsockopt(_sk.SOL_SOCKET, _sk.SO_REUSEADDR, 1)\n"
    "listener.bind(('0.0.0.0', bind_port))\n"
    "listener.listen(64)\n"
    "while True:\n"
    "    accepted, _ = listener.accept()\n"
    "    _th.Thread(target=_serve, args=(accepted,), daemon=True).start()\n"
)


def _rm_container(cid: str) -> None:
    subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=15)


def remove_relay_container(name: str) -> None:
    """Force-stop and delete the named relay container when present."""
    _rm_container(name)


def _build_relay_docker_cmd(
    name: str, image: str, outbound_net: str, target: tuple[str, int], labels: Optional[dict[str, str]],
) -> list[str]:
    argv = ["docker", "run", "-d", "--rm", "--name", name]
    for lbl_k, lbl_v in (labels or {}).items():
        argv.extend(("--label", f"{lbl_k}={lbl_v}"))
    argv.extend(("--network", outbound_net))
    for opt in _RELAY_CONTAINER_LIMITS:
        argv.extend(opt)
    dst_host, dst_port = target
    argv.extend((image, "python3", "-c", RELAY_SCRIPT, dst_host, str(dst_port), str(RELAY_PORT)))
    return argv


def launch_relay_container(
    name: str, *, image: str, internal_net: str, outbound_net: str,
    target: tuple[str, int], labels: Optional[dict[str, str]] = None,
) -> str:
    """Spawn a read-only TCP bridge linking outbound and internal Docker networks."""
    _rm_container(name)
    docker_cmd = _build_relay_docker_cmd(name, image, outbound_net, target, labels)
    started = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=30)
    if started.returncode != 0:
        raise RuntimeError(f"relay launch failed ({name}): {started.stderr.strip()[-300:]}")
    net_cmd = ["docker", "network", "connect", internal_net, name]
    linked = subprocess.run(net_cmd, capture_output=True, text=True, timeout=15)
    if linked.returncode != 0:
        _rm_container(name)
        raise RuntimeError(f"relay attach failed ({name}->{internal_net}): {linked.stderr.strip()[-300:]}")
    return f"{name}:{RELAY_PORT}"


def _extract_host_port(spec_text: str) -> Optional[tuple[str, int]]:
    trimmed = spec_text.strip()
    if not trimmed or trimmed.lower() in _BYPASS_VALUES:
        return None
    if "://" in trimmed:
        uri = _split_url(trimmed)
        return (uri.hostname, int(uri.port)) if (uri.hostname and uri.port) else None
    if ":" in trimmed:
        addr, port_txt = trimmed.rsplit(":", 1)
        clean_addr = addr.strip("[]")
        return clean_addr, int(port_txt)
    return None


def parse_upstream_proxy(explicit: Optional[str] = None) -> Optional[tuple[str, int]]:
    """Resolve an upstream HTTP proxy host/port from explicit text or environment."""
    raw_val = explicit or next((os.environ[var] for var in _PROXY_VARS if os.environ.get(var)), "")
    return _extract_host_port(raw_val)


def _read_connect_status(chan: socket.socket, deadline_ts: float) -> bytes:
    header_buf = bytearray()
    while b"\r\n\r\n" not in header_buf and len(header_buf) < _MAX_HDR_BYTES:
        left = deadline_ts - time.monotonic()
        if left <= 0:
            raise TimeoutError("CONNECT response timed out")
        chan.settimeout(left)
        piece = chan.recv(min(4096, _MAX_HDR_BYTES - len(header_buf)))
        if not piece:
            break
        header_buf.extend(piece)
    return bytes(header_buf).split(b"\r\n", 1)[0]


def dial_tunnel(authority: str, upstream_proxy: Optional[tuple[str, int]]) -> socket.socket:
    """Open a TCP stream to authority directly or through an upstream HTTP CONNECT hop."""
    dest_host, port_txt = authority.rsplit(":", 1)
    if upstream_proxy is None:
        return socket.create_connection((dest_host, int(port_txt)), timeout=CONNECT_TIMEOUT_SEC)
    hop_sock = socket.create_connection(upstream_proxy, timeout=CONNECT_TIMEOUT_SEC)
    try:
        hop_sock.settimeout(CONNECT_TIMEOUT_SEC)
        req_line = f"CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n\r\n"
        hop_sock.sendall(req_line.encode("ascii"))
        status_line = _read_connect_status(hop_sock, time.monotonic() + CONNECT_TIMEOUT_SEC)
        if not HTTP_200_STATUS_RE.match(status_line):
            raise OSError(f"upstream CONNECT refused: {status_line[:80]!r}")
        return hop_sock
    except Exception:
        hop_sock.close()
        raise


def _verify_auth_header(headers: Mapping[str, str], expected_hdr: str) -> bool:
    received = headers.get("Proxy-Authorization", "").encode("utf-8", "surrogateescape")
    return hmac.compare_digest(received, expected_hdr.encode("utf-8"))


def _match_connect_host(raw_path: str, allowed_set: set[str]) -> Optional[str]:
    stripped = raw_path.strip()
    return stripped if stripped in allowed_set else None


def _match_loopback_target(raw_url: str, allowed_set: set[str]) -> Optional[tuple[int, str]]:
    uri = _split_url(raw_url)
    host_name = (uri.hostname or "").strip()
    port_num = uri.port or 80
    if uri.scheme != "http" or host_name not in _LOOPBACK_NAMES or f"{host_name}:{port_num}" not in allowed_set:
        return None
    rel_url = uri.path or "/"
    return port_num, (f"{rel_url}?{uri.query}" if uri.query else rel_url)


def _parse_int_or_none(text: str, radix: int = 10) -> Optional[int]:
    with contextlib.suppress(ValueError):
        return int(text, radix)
    return None


def _build_forward_head(verb: str, rel_url: str, headers: Mapping[str, str]) -> tuple[bytes, Optional[int], bool]:
    # Strip hop-by-hop proxy headers before relaying to loopback.
    out_rows = [f"{verb} {rel_url} HTTP/1.1\r\n"]
    body_size: Optional[int] = None
    is_chunked = False
    for hdr_name, hdr_val in headers.items():
        low_name = hdr_name.lower()
        if low_name in _HOP_BY_HOP:
            continue
        if low_name == "content-length":
            body_size = _parse_int_or_none(hdr_val.strip())
        elif low_name == "transfer-encoding" and "chunked" in hdr_val.lower():
            is_chunked = True
        out_rows.append(f"{hdr_name}: {hdr_val}\r\n")
    out_rows.append("Connection: close\r\n\r\n")
    return "".join(out_rows).encode("latin-1"), body_size, is_chunked


def _forward_exact_len(src_file: Any, dest_sock: socket.socket, total_bytes: int) -> None:
    remaining = total_bytes
    while remaining > 0 and (segment := src_file.read(min(_BUF_SZ, remaining))):
        dest_sock.sendall(segment)
        remaining -= len(segment)


def _forward_chunked(src_file: Any, dest_sock: socket.socket) -> None:
    while (size_row := src_file.readline()):
        dest_sock.sendall(size_row)
        token = size_row.split(b";", 1)[0].strip().decode("ascii", "ignore")
        chunk_len = _parse_int_or_none(token, 16)
        if chunk_len is None:
            return
        if chunk_len == 0:
            while (trailer_row := src_file.readline()):
                dest_sock.sendall(trailer_row)
                if trailer_row in (b"\r\n", b"\n"):
                    return
            return
        _forward_exact_len(src_file, dest_sock, chunk_len + 2)


def _drain_upstream_sse(remote_sock: socket.socket, guest_sock: socket.socket) -> None:
    # Relay bytes eagerly so SSE streams stay unbuffered.
    remote_sock.settimeout(UPSTREAM_SILENCE_SEC)
    while (packet := remote_sock.recv(_BUF_SZ)):
        guest_sock.sendall(packet)


def _pump_duplex(guest_sock: socket.socket, remote_sock: socket.socket) -> None:
    guest_sock.settimeout(IO_TIMEOUT_SEC)
    remote_sock.settimeout(IO_TIMEOUT_SEC)
    watched = (guest_sock, remote_sock)
    last_upstream_rx = time.monotonic()
    while True:
        ready_list, _, _ = select.select(watched, [], [], IO_TIMEOUT_SEC)
        if time.monotonic() - last_upstream_rx > UPSTREAM_SILENCE_SEC:
            return
        for active_sock in ready_list:
            chunk = active_sock.recv(_BUF_SZ)
            if not chunk:
                return
            if active_sock is remote_sock:
                last_upstream_rx = time.monotonic()
            other = remote_sock if active_sock is guest_sock else guest_sock
            other.settimeout(IO_TIMEOUT_SEC)
            other.sendall(chunk)


def _send_empty_status(handler: http.server.BaseHTTPRequestHandler, status_code: int) -> None:
    with contextlib.suppress(OSError):
        handler.send_response(status_code)
        handler.send_header("Content-Length", "0")
        handler.send_header("Connection", "close")
        handler.end_headers()
    handler.close_connection = True


def _ack_tunnel_open(handler: http.server.BaseHTTPRequestHandler, remote_sock: socket.socket) -> None:
    handler.connection.settimeout(IO_TIMEOUT_SEC)
    handler.send_response(200, "Connection established")
    handler.end_headers()
    _pump_duplex(handler.connection, remote_sock)


def _expand_allowlist(hosts: Iterable[str]) -> set[str]:
    return {item if ":" in item else f"{item}:443" for item in hosts}


def _handle_loopback_request(handler: http.server.BaseHTTPRequestHandler, verb: str) -> None:
    handler.close_connection = True
    srv: Any = handler.server
    if not _verify_auth_header(handler.headers, srv.auth_header):
        return _send_empty_status(handler, 407)
    dest = _match_loopback_target(handler.path, srv.allowed_authorities)
    if dest is None:
        return _send_empty_status(handler, 405)
    port_num, rel_url = dest
    try:
        egress = socket.create_connection(("127.0.0.1", port_num), timeout=CONNECT_TIMEOUT_SEC)
    except OSError:
        return _send_empty_status(handler, 502)
    with egress, contextlib.suppress(OSError):
        egress.settimeout(IO_TIMEOUT_SEC)
        handler.connection.settimeout(IO_TIMEOUT_SEC)
        hdr_bytes, body_len, chunked = _build_forward_head(verb, rel_url, handler.headers)
        egress.sendall(hdr_bytes)
        if body_len is not None and body_len > 0:
            _forward_exact_len(handler.rfile, egress, body_len)
        elif chunked:
            _forward_chunked(handler.rfile, egress)
        _drain_upstream_sse(egress, handler.connection)


def _handle_connect_request(handler: http.server.BaseHTTPRequestHandler) -> None:
    handler.close_connection = True
    srv: Any = handler.server
    if not _verify_auth_header(handler.headers, srv.auth_header):
        return _send_empty_status(handler, 407)
    authority = _match_connect_host(handler.path, srv.allowed_authorities)
    if authority is None:
        return _send_empty_status(handler, 403)
    try:
        egress = dial_tunnel(authority, srv.upstream_proxy)
    except OSError:
        return _send_empty_status(handler, 502)
    with egress, contextlib.suppress(OSError):
        _ack_tunnel_open(handler, egress)


class _ProxyRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: Any) -> None:
        return None

    do_GET = lambda self: _handle_loopback_request(self, "GET")  # noqa: E731
    do_POST = lambda self: _handle_loopback_request(self, "POST")  # noqa: E731
    do_CONNECT = _handle_connect_request


class AllowlistRelay(http.server.ThreadingHTTPServer):
    """Per-session HTTP proxy enforcing Basic auth and an explicit host allowlist."""

    daemon_threads = True
    allow_reuse_address = False

    def __init__(
        self, bind_host: str = "127.0.0.1", *,
        upstream_proxy: Optional[tuple[str, int]] = None,
        allowed_hosts: Iterable[str] = ALLOWED_HOSTS,
    ) -> None:
        self.upstream_proxy = upstream_proxy
        self.allowed_authorities = _expand_allowlist(allowed_hosts)
        self.credentials = f"codex:{secrets.token_urlsafe(32)}"
        token_b64 = base64.b64encode(self.credentials.encode("ascii")).decode("ascii")
        self.auth_header = f"Basic {token_b64}"
        super().__init__((bind_host, 0), _ProxyRequestHandler)
        self.url = f"http://{self.credentials}@{bind_host}:{self.server_port}"
        pump_thr = threading.Thread(target=self.serve_forever, daemon=True)
        pump_thr.start()
