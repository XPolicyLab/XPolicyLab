"""Allowlist HTTP CONNECT proxy for isolated containers supporting direct :443, upstream proxy,
and both HTTP/1.0 200 and HTTP/1.1 200 upstream responses with strict timeouts."""

from __future__ import annotations

import base64
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import re
import secrets
import select
import socket
import subprocess
import threading
import time
from typing import Iterable, Optional
from urllib.parse import urlsplit

ALLOWED_HOSTS: frozenset[str] = frozenset({
    "api.openai.com",
    "auth.openai.com",
    "chatgpt.com",
    "ab.chatgpt.com",
    "wham.chatgpt.com",
})
CONNECT_TIMEOUT_SEC = 15.0
IO_TIMEOUT_SEC = 30.0
UPSTREAM_SILENCE_SEC = 300.0
UPSTREAM_IDLE_SEC = UPSTREAM_SILENCE_SEC
RELAY_PORT = 3128
HTTP_200_STATUS_RE = re.compile(rb"^HTTP/1\.[01]\s+200\b")

RELAY_SCRIPT = r"""
import socket, sys, threading
dst = (sys.argv[1], int(sys.argv[2]))
srv = socket.socket()
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("0.0.0.0", int(sys.argv[3])))
srv.listen(64)
def pump(a, b):
    try:
        while True:
            buf = a.recv(65536)
            if not buf:
                break
            b.sendall(buf)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
def handle(c):
    try:
        u = socket.create_connection(dst, timeout=15)
    except OSError:
        c.close()
        return
    c.settimeout(300)
    u.settimeout(300)
    threading.Thread(target=pump, args=(c, u), daemon=True).start()
    pump(u, c)
while True:
    conn, _ = srv.accept()
    threading.Thread(target=handle, args=(conn,), daemon=True).start()
"""


def resolve_upstream_proxy(explicit: Optional[str] = None) -> Optional[tuple[str, int]]:
    """Resolve optional upstream proxy from config or environment; ``None`` means direct :443."""
    raw = (
        explicit
        or os.environ.get("KNOWIN_AGENT_UPSTREAM_PROXY")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or ""
    ).strip()
    if not raw or raw.lower() in ("direct", "none", "off"):
        return None
    if "://" in raw:
        p = urlsplit(raw)
        return (p.hostname, int(p.port)) if (p.hostname and p.port) else None
    if ":" in raw:
        host, port_s = raw.rsplit(":", 1)
        return (host.strip("[]"), int(port_s))
    return None


def open_tunnel_socket(authority: str, upstream_proxy: Optional[tuple[str, int]]) -> socket.socket:
    """Connect directly to ``authority`` or tunnel via ``upstream_proxy`` (accepts HTTP/1.0 & 1.1 200)."""
    host, port_s = authority.rsplit(":", 1)
    port = int(port_s)
    if upstream_proxy is None:
        return socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_SEC)

    sock = socket.create_connection(upstream_proxy, timeout=CONNECT_TIMEOUT_SEC)
    try:
        sock.settimeout(CONNECT_TIMEOUT_SEC)
        req = f"CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n\r\n".encode("ascii")
        sock.sendall(req)
        header = bytearray()
        deadline = time.monotonic() + CONNECT_TIMEOUT_SEC
        while b"\r\n\r\n" not in header and len(header) < 16384:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("upstream CONNECT response timed out")
            sock.settimeout(rem)
            chunk = sock.recv(min(4096, 16384 - len(header)))
            if not chunk:
                break
            header.extend(chunk)
        status_line = bytes(header).split(b"\r\n", 1)[0]
        if not HTTP_200_STATUS_RE.match(status_line):
            raise OSError(f"upstream proxy rejected CONNECT: {status_line[:80]!r}")
        return sock
    except BaseException:
        sock.close()
        raise


class _ConnectHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        return None

    def _reject(self, code: int) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            pass
        self.close_connection = True

    def do_CONNECT(self) -> None:
        self.close_connection = True
        auth_hdr = self.headers.get("Proxy-Authorization", "")
        if not hmac.compare_digest(auth_hdr.encode("utf-8", "surrogateescape"), self.server.auth_header.encode("utf-8")):  # type: ignore[attr-defined]
            return self._reject(407)
        if self.path not in self.server.allowed_authorities:  # type: ignore[attr-defined]
            return self._reject(403)
        try:
            upstream = open_tunnel_socket(self.path, self.server.upstream_proxy)  # type: ignore[attr-defined]
        except OSError:
            return self._reject(502)
        with upstream:
            try:
                self.connection.settimeout(IO_TIMEOUT_SEC)
                self.send_response(200, "Connection established")
                self.end_headers()
                upstream.settimeout(IO_TIMEOUT_SEC)
                sockets = [self.connection, upstream]
                last_up = time.monotonic()
                while True:
                    ready, _, _ = select.select(sockets, [], [], 30.0)
                    if time.monotonic() - last_up > UPSTREAM_SILENCE_SEC:
                        return
                    for cur in ready:
                        data = cur.recv(65536)
                        if not data:
                            return
                        if cur is upstream:
                            last_up = time.monotonic()
                        peer = upstream if cur is self.connection else self.connection
                        peer.settimeout(IO_TIMEOUT_SEC)
                        peer.sendall(data)
            except OSError:
                return

    def _proxy_loopback_http(self, method: str) -> None:
        self.close_connection = True
        auth_hdr = self.headers.get("Proxy-Authorization", "")
        if not hmac.compare_digest(auth_hdr.encode("utf-8", "surrogateescape"), self.server.auth_header.encode("utf-8")):  # type: ignore[attr-defined]
            return self._reject(407)
        parsed = urlsplit(self.path)
        host = (parsed.hostname or "").strip()
        port = parsed.port or 80
        authority = f"{host}:{port}"
        if (
            parsed.scheme != "http"
            or host not in ("127.0.0.1", "localhost", "omni-gw.local")
            or authority not in self.server.allowed_authorities  # type: ignore[attr-defined]
        ):
            return self._reject(405)
        target_path = parsed.path or "/"
        if parsed.query:
            target_path = f"{target_path}?{parsed.query}"
        try:
            upstream = socket.create_connection(("127.0.0.1", port), timeout=CONNECT_TIMEOUT_SEC)
        except OSError:
            return self._reject(502)
        with upstream:
            try:
                upstream.settimeout(IO_TIMEOUT_SEC)
                self.connection.settimeout(IO_TIMEOUT_SEC)
                # Forward request line + headers (strip hop-by-hop proxy headers).
                hdr_lines = [f"{method} {target_path} HTTP/1.1\r\n"]
                cl_val: Optional[int] = None
                is_chunked = False
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("proxy-authorization", "proxy-connection", "connection"):
                        continue
                    if kl == "content-length":
                        try:
                            cl_val = int(v.strip())
                        except ValueError:
                            cl_val = None
                    elif kl == "transfer-encoding" and "chunked" in v.lower():
                        is_chunked = True
                    hdr_lines.append(f"{k}: {v}\r\n")
                hdr_lines.append("Connection: close\r\n\r\n")
                upstream.sendall("".join(hdr_lines).encode("latin-1"))

                # Stream request body to loopback gateway.
                if cl_val is not None and cl_val > 0:
                    rem = cl_val
                    while rem > 0:
                        chunk = self.rfile.read(min(65536, rem))
                        if not chunk:
                            break
                        upstream.sendall(chunk)
                        rem -= len(chunk)
                elif is_chunked:
                    while True:
                        size_line = self.rfile.readline()
                        if not size_line:
                            break
                        upstream.sendall(size_line)
                        try:
                            sz = int(size_line.split(b";", 1)[0].strip(), 16)
                        except ValueError:
                            break
                        if sz == 0:
                            while True:
                                tr = self.rfile.readline()
                                upstream.sendall(tr)
                                if tr in (b"\r\n", b"\n", b""):
                                    break
                            break
                        rem = sz + 2
                        while rem > 0:
                            buf = self.rfile.read(min(65536, rem))
                            if not buf:
                                break
                            upstream.sendall(buf)
                            rem -= len(buf)

                # Stream response back immediately (preserves SSE streaming with zero buffering lag).
                upstream.settimeout(UPSTREAM_SILENCE_SEC)
                while True:
                    data = upstream.recv(65536)
                    if not data:
                        break
                    self.connection.sendall(data)
            except OSError:
                return

    def do_GET(self) -> None:
        self._proxy_loopback_http("GET")

    def do_POST(self) -> None:
        self._proxy_loopback_http("POST")


class ModelProxy(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(
        self,
        bind_host: str = "127.0.0.1",
        *,
        upstream_proxy: Optional[tuple[str, int]] = None,
        allowed_hosts: Iterable[str] = ALLOWED_HOSTS,
    ) -> None:
        self.upstream_proxy = upstream_proxy
        self.allowed_authorities = {h if ":" in h else f"{h}:443" for h in allowed_hosts}
        token = secrets.token_urlsafe(32)
        self.credentials = f"codex:{token}"
        self.auth_header = "Basic " + base64.b64encode(self.credentials.encode("ascii")).decode("ascii")
        super().__init__((bind_host, 0), _ConnectHandler)
        self.url = f"http://{self.credentials}@{bind_host}:{self.server_port}"
        threading.Thread(target=self.serve_forever, daemon=True).start()


def start_relay(
    name: str,
    *,
    image: str,
    internal_net: str,
    outbound_net: str,
    target: tuple[str, int],
    labels: Optional[dict[str, str]] = None,
) -> str:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
    label_flags = [tok for k, v in (labels or {}).items() for tok in ("--label", f"{k}={v}")]
    res = subprocess.run(
        [
            "docker", "run", "-d", "--rm", "--name", name, *label_flags,
            "--network", outbound_net, "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pids-limit", "64",
            "--memory", "256m", "--cpus", "1", image,
            "python3", "-c", RELAY_SCRIPT, target[0], str(target[1]), str(RELAY_PORT),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        raise RuntimeError(f"failed to start proxy relay {name}: {res.stderr.strip()[-300:]}")
    att = subprocess.run(["docker", "network", "connect", internal_net, name], capture_output=True, text=True, timeout=15)
    if att.returncode != 0:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
        raise RuntimeError(f"failed to attach relay {name} to {internal_net}: {att.stderr.strip()[-300:]}")
    return f"{name}:{RELAY_PORT}"


def stop_relay(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
