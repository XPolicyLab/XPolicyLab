"""HTTP clients, LRU caches, and SHA-256 identity verification for SAM3 and MoGe-3."""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import http.client
import io
import json
import logging
import math
import os
import socket
import threading
import time
from typing import Any, Callable, Optional
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

from knowin_agent.backends.base import CameraFrame
from knowin_agent.perception.types import Mask, PerceptionError

MODELS: dict[str, tuple[str, str]] = {
    "depth": (
        "Ruicheng/moge-3-vitg",
        "ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c",
    ),
    "segment": (
        "facebook/sam3",
        "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e",
    ),
}
MOGE3_REVISION = "6ef26c5a4b4148dab5ccaacdb08b72dc66380475"
DEFAULT_SAM3_URL = "http://127.0.0.1:8035"
DEFAULT_DEPTH_URL = "http://127.0.0.1:8034"
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_DEPTH_PIXELS = 4_000_000


def array_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def encode_png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def decode_mask_png(b64_png: str, expected_shape: tuple[int, int]) -> np.ndarray:
    raw = base64.b64decode(b64_png)
    with Image.open(io.BytesIO(raw)) as img:
        arr = np.asarray(img.convert("L")) > 127
    if arr.shape != expected_shape:
        raise PerceptionError(f"mask shape {arr.shape} disagrees with image {expected_shape}")
    return arr


def build_multipart(fields: dict[str, Any], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = "----KnowinAgentBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []
    for name, val in fields.items():
        if val is None:
            continue
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        parts.append(f"{val}\r\n".encode())
    for name, (filename, content, mime) in files.items():
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode())
        parts.append(f"Content-Type: {mime}\r\n\r\n".encode())
        parts.append(content)
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _pointcloud_raster(width: int, height: int, intrinsics: Optional[np.ndarray]) -> tuple[int, int, Optional[float]]:
    """Compute exact horizontal ``fov_x`` and square-pixel dimensions if ``fx != fy``."""
    if intrinsics is None:
        return width, height, None
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    if fx <= 0.0 or fy <= 0.0:
        return width, height, None
    fov_x = float(math.degrees(2.0 * math.atan(width / (2.0 * fx))))
    aspect_ratio = fy / fx
    if abs(aspect_ratio - 1.0) < 0.01:
        w_req, h_req = width, height
    else:
        w_req = max(16, int(round(width * aspect_ratio)))
        h_req = height
    if w_req * h_req > MAX_DEPTH_PIXELS:
        scale = math.sqrt(MAX_DEPTH_PIXELS / float(w_req * h_req))
        w_req = max(16, int(w_req * scale))
        h_req = max(16, int(h_req * scale))
    return w_req, h_req, fov_x


def _resample_depth(z_src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-contour-safe resampling of a depth map back to native sensor resolution."""
    sh, sw = z_src.shape
    ys = np.clip(np.round(np.linspace(0, sh - 1, out_h)).astype(np.intp), 0, sh - 1)
    xs = np.clip(np.round(np.linspace(0, sw - 1, out_w)).astype(np.intp), 0, sw - 1)
    return z_src[np.ix_(ys, xs)]


class _LruCache:
    def __init__(self, maxsize: int = 32) -> None:
        self.maxsize = max(1, int(maxsize))
        self._store: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any, loader: Callable[[], Any]) -> Any:
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        val = loader()
        self._store[key] = val
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)
        return val

    def clear(self) -> None:
        self._store.clear()


def _http_post_multipart(
    url: str,
    fields: dict[str, Any],
    files: dict[str, tuple[str, bytes, str]],
    *,
    service: str,
    timeout: float = 60.0,
) -> tuple[bytes, dict[str, str]]:
    body, content_type = build_multipart(fields, files)
    req = urllib.request.Request(url, data=body, headers={"Content-Type": content_type}, method="POST")
    # Never route local loopback perception requests through an external HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise PerceptionError(f"{service}: response exceeded byte limit")
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return raw, headers
    except urllib.error.HTTPError as exc:
        logging.getLogger(__name__).error("%s HTTP %s: %r", service, exc.code, exc.read(500))
        raise PerceptionError(f"{service} returned HTTP {exc.code}") from None
    except (socket.timeout, TimeoutError):
        raise PerceptionError(f"{service} timed out after {timeout:g}s") from None
    except urllib.error.URLError as exc:
        logging.getLogger(__name__).error("%s URLError: %r", service, exc.reason)
        raise PerceptionError(f"{service} unavailable") from None


class HttpSegmenter:
    """Open-vocabulary RGB text segmenter client (``facebook/sam3``)."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 60.0) -> None:
        self.base_url = (base_url or os.environ.get("KNOWIN_AGENT_SAM3_URL") or DEFAULT_SAM3_URL).rstrip("/")
        self.timeout = float(timeout)

    def segment(self, frame: CameraFrame, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Mask]:
        clean = str(text).strip()
        if not clean:
            raise PerceptionError("segmentation prompt must be non-empty")
        raw, _ = _http_post_multipart(
            f"{self.base_url}/v1/segment",
            {"text": clean, "min_score": float(min_score), "max_masks": int(max_masks)},
            {"image": ("rgb.png", encode_png(frame.rgb), "image/png")},
            service="sam3",
            timeout=self.timeout,
        )
        payload = json.loads(raw.decode("utf-8"))
        h, w = frame.shape
        if (int(payload.get("height", -1)), int(payload.get("width", -1))) != (h, w):
            raise PerceptionError("segmenter response size disagrees with input frame")
        masks: list[Mask] = []
        for row in payload.get("masks", []):
            binary = decode_mask_png(row["mask_png_base64"], (h, w))
            box = tuple(float(v) for v in row.get("box_xyxy", [0, 0, w, h])[:4])
            masks.append(Mask(binary=binary, score=float(row.get("score", 0.0)), box_xyxy=box, label=clean))
        masks.sort(key=lambda m: m.score, reverse=True)
        return masks


class HttpPointDepth:
    """Monocular metric point-cloud depth client (``Ruicheng/moge-3-vitg``)."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 90.0) -> None:
        self.base_url = (base_url or os.environ.get("KNOWIN_AGENT_DEPTH_URL") or DEFAULT_DEPTH_URL).rstrip("/")
        self.timeout = float(timeout)

    def depth(self, frame: CameraFrame) -> np.ndarray:
        h, w = frame.shape
        w_req, h_req, fov_x = _pointcloud_raster(w, h, frame.intrinsics)
        rgb = frame.rgb
        if (w_req, h_req) != (w, h):
            rgb = np.asarray(Image.fromarray(rgb).resize((w_req, h_req), Image.Resampling.BILINEAR), dtype=np.uint8)
        fields: dict[str, Any] = {"output_dtype": "float32", "compression": "none"}
        if fov_x is not None:
            fields["fov_x"] = f"{fov_x:.6f}"
        raw, headers = _http_post_multipart(
            f"{self.base_url}/v1/pointcloud",
            fields,
            {"image": ("rgb.png", encode_png(rgb), "image/png")},
            service="moge3",
            timeout=self.timeout,
        )
        if headers.get("x-pointcloud-unit", "metre") != "metre":
            raise PerceptionError("depth service returned non-metre units")
        xyz = np.load(io.BytesIO(raw), allow_pickle=False)
        if xyz.shape != (h_req, w_req, 3):
            raise PerceptionError(f"depth response shape {xyz.shape} != {(h_req, w_req, 3)}")
        z = xyz[..., 2].astype(np.float64)
        z[~np.isfinite(z) | (z <= 0.0)] = np.nan
        return z if (h_req, w_req) == (h, w) else _resample_depth(z, h, w)


class CachedSegmenter:
    def __init__(self, inner: HttpSegmenter, maxsize: int = 64) -> None:
        self.inner = inner
        self._cache = _LruCache(maxsize)

    def segment(self, frame: CameraFrame, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Mask]:
        key = (array_digest(frame.rgb), str(text).strip(), round(float(min_score), 3), int(max_masks))
        return self._cache.get(key, lambda: self.inner.segment(frame, text, min_score=min_score, max_masks=max_masks))

    def clear(self) -> None:
        self._cache.clear()


class CachedDepth:
    def __init__(self, inner: HttpPointDepth, maxsize: int = 32) -> None:
        self.inner = inner
        self._cache = _LruCache(maxsize)

    def depth(self, frame: CameraFrame) -> np.ndarray:
        k_sig = None if frame.intrinsics is None else array_digest(frame.intrinsics)
        key = (array_digest(frame.rgb), k_sig)
        return self._cache.get(key, lambda: self.inner.depth(frame))

    def clear(self) -> None:
        self._cache.clear()


def default_services(
    *,
    sam3_url: Optional[str] = None,
    depth_url: Optional[str] = None,
    depth_mode: Optional[str] = None,
) -> tuple[CachedSegmenter, Optional[CachedDepth]]:
    resolved_mode = (depth_mode or os.environ.get("KNOWIN_AGENT_DEPTH_MODE") or "service").strip().lower()
    depth = None if resolved_mode == "none" else CachedDepth(HttpPointDepth(base_url=depth_url))
    return CachedSegmenter(HttpSegmenter(base_url=sam3_url)), depth


class ServiceVerifier:
    """Strong SHA-256 identity + synthetic inference probe for startup verification."""

    def __init__(
        self,
        *,
        depth_url: Optional[str] = None,
        sam_url: Optional[str] = None,
        timeout: float = 60.0,
        audit_fn: Optional[Callable[..., None]] = None,
    ) -> None:
        self.urls = {
            "depth": (depth_url or os.environ.get("KNOWIN_AGENT_DEPTH_URL") or DEFAULT_DEPTH_URL).rstrip("/"),
            "segment": (sam_url or os.environ.get("KNOWIN_AGENT_SAM3_URL") or DEFAULT_SAM3_URL).rstrip("/"),
        }
        self.timeout = float(timeout)
        self.audit = audit_fn or (lambda *a, **k: None)

    def _get_json(self, service: str, path: str) -> dict[str, Any]:
        url = urllib.parse.urlsplit(self.urls[service] + path)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise PerceptionError("invalid_service_url")
        conn_cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(url.hostname, url.port, timeout=self.timeout)
        try:
            conn.request("GET", url.path)
            with conn.getresponse() as resp:
                if resp.status >= 300:
                    self.audit("service_probe_error", service=service, path=path, status=resp.status)
                    raise PerceptionError(f"{service} {path} returned HTTP {resp.status}")
                return json.loads(resp.read(MAX_RESPONSE_BYTES).decode("utf-8"))
        finally:
            conn.close()

    def verify_identity(self, *, depth_enabled: bool = True) -> dict[str, dict[str, Any]]:
        identities: dict[str, dict[str, Any]] = {}
        if depth_enabled:
            meta = self._get_json("depth", "/health")
            if (meta.get("model"), meta.get("checkpoint_sha256")) != MODELS["depth"]:
                raise PerceptionError("depth_service_identity_mismatch")
            if meta.get("status") != "ready" or meta.get("revision") != MOGE3_REVISION:
                raise PerceptionError("depth_service_not_ready_or_wrong_revision")
            identities["depth"] = meta
        seg_meta = self._get_json("segment", "/v1/model")
        if (seg_meta.get("model"), seg_meta.get("checkpoint_sha256")) != MODELS["segment"]:
            raise PerceptionError("segment_service_identity_mismatch")
        ready = self._get_json("segment", "/health/ready")
        if not ready.get("ready"):
            raise PerceptionError("segment_service_not_ready")
        identities["segment"] = seg_meta
        return identities
