#!/usr/bin/env python3
"""Stateless quantized-batch sliding image-window gateway for OpenAI Responses API (50-image cap).

- When total input_image count <= MAX_IMAGES (48): forwards raw JSON untouched (100% cache hit).
- When total input_image count > MAX_IMAGES (48):
    * Permanently pins first PIN_HEAD (6) images (Turn-1 Demo cards + t=0 initial 3-cam state).
    * Quantized batch-evicts K = ceil((N - MAX_IMAGES) / BATCH) * BATCH oldest middle images
      (BATCH = 24), replacing each with a lightweight input_text placeholder while preserving
      all text, code, 3D coords, tool calls, and encrypted_content reasoning items verbatim.
    * Because K jumps in steps of 24, the next ~7-8 turns share a byte-identical prefix -> 99.5% KV cache hit.
"""
from __future__ import annotations

import gzip
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import ssl
import sys
import threading
import time
from urllib.parse import urlsplit

UPSTREAM_HOST = os.environ.get("OMNI_UPSTREAM_HOST", "omnirouters.com.cn")
UPSTREAM_PORT = int(os.environ.get("OMNI_UPSTREAM_PORT", "443"))
LISTEN_HOST = os.environ.get("OMNI_GW_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("OMNI_GW_PORT", "18765"))
MAX_IMAGES = int(os.environ.get("OMNI_MAX_IMAGES", "48"))
PIN_HEAD = int(os.environ.get("OMNI_PIN_HEAD", "6"))
EVICT_BATCH = int(os.environ.get("OMNI_EVICT_BATCH", "24"))

SSL_CTX = ssl.create_default_context()
STATS_LOCK = threading.Lock()
STATS = {
    "requests": 0,
    "pruned_requests": 0,
    "images_evicted": 0,
    "errors": 0,
    "observed_models": [],
    "observed_fingerprints": [],
    "model_drift_detected": False,
}
_MODEL_RE = re.compile(rb'"model"\s*:\s*"([^"]{1,128})"')
_FINGERPRINT_RE = re.compile(rb'"system_fingerprint"\s*:\s*"([^"]{1,128})"')


def _observe_response_metadata(sample: bytes) -> bool:
    """Passively inspect upstream response metadata for model/fingerprint drift without altering payloads."""
    if not sample:
        return False
    models = [m.decode("utf-8", errors="ignore") for m in _MODEL_RE.findall(sample)]
    fps = [f.decode("utf-8", errors="ignore") for f in _FINGERPRINT_RE.findall(sample)]
    if not models and not fps:
        return False
    drift_now = False
    with STATS_LOCK:
        obs_m: list[str] = STATS["observed_models"]
        obs_f: list[str] = STATS["observed_fingerprints"]
        for m in models:
            if m not in obs_m:
                if obs_m:
                    drift_now = True
                obs_m.append(m)
        for fp in fps:
            if fp not in obs_f:
                if obs_f:
                    drift_now = True
                obs_f.append(fp)
        if drift_now:
            STATS["model_drift_detected"] = True
            m_snap = list(obs_m)
            f_snap = list(obs_f)
    if drift_now:
        sys.stderr.write(
            f"[gw][MODEL_DRIFT_WARNING] upstream model/fingerprint changed during run: "
            f"observed_models={m_snap} observed_fingerprints={f_snap}\n"
        )
        sys.stderr.flush()
    return drift_now


def _collect_image_slots(obj, slots: list) -> None:
    """Recursively collect (parent_list, index) of every input_image dict in chronological order."""
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, dict) and item.get("type") == "input_image":
                slots.append((obj, i))
            else:
                _collect_image_slots(item, slots)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("input", "content", "output") and isinstance(v, (list, dict)):
                _collect_image_slots(v, slots)


def prune_images_quantized(raw_body: bytes) -> tuple[bytes, int, int]:
    """Return (possibly_modified_body, orig_img_count, evicted_count)."""
    try:
        data = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return raw_body, 0, 0
    if not isinstance(data, dict) or not isinstance(data.get("input"), list):
        return raw_body, 0, 0

    slots: list[tuple[list, int]] = []
    _collect_image_slots(data["input"], slots)
    n = len(slots)
    if n <= MAX_IMAGES:
        return raw_body, n, 0

    needed = n - MAX_IMAGES
    # Quantize eviction count K to multiples of EVICT_BATCH so the prefix remains byte-identical across ~8 turns!
    k = ((needed + EVICT_BATCH - 1) // EVICT_BATCH) * EVICT_BATCH
    pin_head = min(PIN_HEAD, max(0, MAX_IMAGES - 12))
    # Never evict past the tail; guarantee at least (MAX_IMAGES - pin_head - EVICT_BATCH) newest images stay.
    max_evictable = max(0, n - pin_head - max(12, MAX_IMAGES - pin_head - EVICT_BATCH))
    k = min(k, max_evictable)
    if n - k > MAX_IMAGES:
        k = n - MAX_IMAGES
    evict_start = pin_head
    evict_end = min(n, evict_start + k)
    for parent_list, idx in slots[evict_start:evict_end]:
        parent_list[idx] = {
            "type": "input_text",
            "text": "[earlier intermediate camera frame omitted to satisfy API 50-image request limit]",
        }
    out = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return out, n, (evict_end - evict_start)


class _GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return None

    def _read_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks = []
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                sz = int(line.split(b";", 1)[0].strip(), 16)
                if sz == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    break
                chunks.append(self.rfile.read(sz))
                self.rfile.read(2)
            return b"".join(chunks)
        cl = int(self.headers.get("Content-Length") or "0")
        return self.rfile.read(cl) if cl > 0 else b""

    def _forward(self, method: str) -> None:
        t0 = time.monotonic()
        if self.path == "/health":
            with STATS_LOCK:
                body = json.dumps({"status": "ok", "upstream": UPSTREAM_HOST, "max_images": MAX_IMAGES, "pin_head": PIN_HEAD, "evict_batch": EVICT_BATCH, **STATS}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return

        raw_body = self._read_body()
        ce = (self.headers.get("Content-Encoding") or "").lower()
        decoded_body = gzip.decompress(raw_body) if ("gzip" in ce and raw_body) else raw_body
        pruned_body = decoded_body
        orig_imgs = evicted = 0
        if method == "POST" and "/responses" in self.path and decoded_body:
            pruned_body, orig_imgs, evicted = prune_images_quantized(decoded_body)

        with STATS_LOCK:
            STATS["requests"] += 1
            if evicted > 0:
                STATS["pruned_requests"] += 1
                STATS["images_evicted"] += evicted

        fwd_headers = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in ("host", "content-length", "transfer-encoding", "connection", "proxy-connection", "proxy-authorization", "content-encoding"):
                continue
            fwd_headers[k] = v
        fwd_headers["Host"] = UPSTREAM_HOST
        fwd_headers["Content-Length"] = str(len(pruned_body))
        fwd_headers["Connection"] = "close"

        conn = http.client.HTTPSConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=300, context=SSL_CTX)
        try:
            conn.request(method, self.path, body=pruned_body if method != "GET" else None, headers=fwd_headers)
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason)
            is_chunked = False
            has_cl = False
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in ("connection", "keep-alive", "transfer-encoding"):
                    if kl == "transfer-encoding" and "chunked" in v.lower():
                        is_chunked = True
                    continue
                if kl == "content-length":
                    has_cl = True
                self.send_header(k, v)
            if is_chunked or not has_cl:
                self.send_header("Transfer-Encoding", "chunked")
                use_chunked_out = True
            else:
                use_chunked_out = False
            self.send_header("Connection", "close")
            self.end_headers()

            resp_sample = bytearray()
            while True:
                chunk = resp.read1(16384) if hasattr(resp, "read1") else resp.read(4096)
                if not chunk:
                    break
                if len(resp_sample) < 65536:
                    resp_sample.extend(chunk[: 65536 - len(resp_sample)])
                if use_chunked_out:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if use_chunked_out:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            if resp.status < 400 and resp_sample:
                _observe_response_metadata(bytes(resp_sample))

            if evicted > 0 or resp.status >= 400:
                sys.stderr.write(f"[gw] {method} {self.path} -> {resp.status} imgs={orig_imgs} evicted={evicted} dt={time.monotonic()-t0:.2f}s\n")
                sys.stderr.flush()
        except Exception as exc:
            with STATS_LOCK:
                STATS["errors"] += 1
            msg = json.dumps({"error": {"message": f"omni_imgwin_gw upstream error: {exc}"}}).encode()
            try:
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(msg)
            except OSError:
                pass
        finally:
            conn.close()
            self.close_connection = True

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        self._forward("POST")


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    srv = _Server((LISTEN_HOST, LISTEN_PORT), _GatewayHandler)
    sys.stderr.write(f"[gw] listening on http://{LISTEN_HOST}:{LISTEN_PORT} -> https://{UPSTREAM_HOST}:{UPSTREAM_PORT} (max={MAX_IMAGES}, pin={PIN_HEAD}, batch={EVICT_BATCH})\n")
    sys.stderr.flush()
    srv.serve_forever()
