"""HTTP transport adapters, LRU memoizers, and identity probes for vision endpoints."""

from __future__ import annotations

import base64
import collections
import hashlib
from http import client as http_cli
import io
import json
import logging
import math
import os
from typing import Any, Callable
from urllib import parse as url_parse

import numpy
from PIL import Image

from e5prit_rua.core.robot.schema import CameraFrame
from e5prit_rua.core.vision.models import Mask, VisionError

_LOG = logging.getLogger(__name__)
_MULTIPART_TAG = "----E5pritRuaFormToken7X4M"
_DEPTH_MODEL_PAIR = ("Ruicheng/moge-3-vitg", "ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c")
_SEG_MODEL_PAIR = ("facebook/sam3.1", "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6")
_SEG_LEGACY_MODEL_PAIR = ("facebook/sam3", "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e")
_ACCEPTED_SEG_MODEL_PAIRS = frozenset({_SEG_MODEL_PAIR, _SEG_LEGACY_MODEL_PAIR})

MODELS: dict[str, tuple[str, str]] = {"depth": _DEPTH_MODEL_PAIR, "segment": _SEG_MODEL_PAIR}
MOGE3_REVISION = "6ef26c5a4b4148dab5ccaacdb08b72dc66380475"
DEFAULT_SAM3_URL = "http://127.0.0.1:8035"
DEFAULT_DEPTH_URL = "http://127.0.0.1:8034"
DEFAULT_WAM_URL = "http://127.0.0.1:8036"
WAM4D_MODEL_ID = "E5prit/e5prit_4dwam"
WAM4D_REVISION = "69e3a35a56260fe00714560c682dbf71c4a164e8"
WAM4D_WEIGHT_SHA256: dict[str, str] = {
    "gae4d": "c7420fabda0a789a715fd3d17ad096f2764247b02ae245b8d85d7d72b9e8c1c8",
    "physbrain": "38c774596e6474c15eb8a0a5021bf8ae4dde3b48b054243064e42e97cbe44750",
    "wam4d": "6ae2ce7298df0b879fbf2eb4fc6d2fc1f850310c35aa95c0768d40dc935e2381",
}
WAM4D_COMBINED_SHA256 = hashlib.sha256(
    json.dumps(WAM4D_WEIGHT_SHA256, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
MAX_RESPONSE_BYTES = 64 << 20
MAX_DEPTH_PIXELS = 4000000

HeaderMap = dict[str, str]
FormFields = dict[str, Any]
UploadMap = dict[str, tuple[str, bytes, str]]
ArrayF64 = numpy.ndarray


def _pick_endpoint(explicit: str | None, env_var: str, fallback: str) -> str:
    chosen = explicit if explicit else (os.environ.get(env_var) or fallback)
    return chosen.rstrip("/")


def _open_direct_connection(full_url: str, timeout_s: float) -> tuple[http_cli.HTTPConnection, str]:
    parsed = url_parse.urlsplit(full_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise VisionError("invalid_service_url")
    factory = http_cli.HTTPSConnection if parsed.scheme == "https" else http_cli.HTTPConnection
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    return factory(parsed.hostname, parsed.port, timeout=timeout_s), target


def _exchange_http(
    method: str,
    full_url: str,
    *,
    service: str,
    timeout_s: float,
    payload: bytes | None = None,
    req_headers: HeaderMap | None = None,
) -> tuple[int, bytes, HeaderMap]:
    conn, target = _open_direct_connection(full_url, timeout_s)
    try:
        conn.request(method, target, body=payload, headers=req_headers or {})
        with conn.getresponse() as reply:
            blob = reply.read(MAX_RESPONSE_BYTES + 1)
            if len(blob) > MAX_RESPONSE_BYTES:
                raise VisionError(f"{service}: response exceeded byte limit")
            hdr_map = {name.lower(): value for name, value in reply.getheaders()}
            return int(reply.status), blob, hdr_map
    except TimeoutError:
        raise VisionError(f"{service} timed out after {timeout_s:g}s") from None
    except (OSError, http_cli.HTTPException) as failure:
        _LOG.error("%s connection failure: %r", service, failure)
        raise VisionError(f"{service} unavailable") from None
    finally:
        conn.close()


def _post_form_payload(
    endpoint: str,
    form_fields: FormFields,
    upload_files: UploadMap,
    *,
    service: str,
    timeout_s: float,
) -> tuple[bytes, HeaderMap]:
    encoded_body, mime_header = build_multipart(form_fields, upload_files)
    status, blob, hdr_map = _exchange_http(
        "POST",
        endpoint,
        service=service,
        timeout_s=timeout_s,
        payload=encoded_body,
        req_headers={"Content-Type": mime_header},
    )
    if status >= 400:
        _LOG.error("%s HTTP %s: %r", service, status, blob[:500])
        raise VisionError(f"{service} returned HTTP {status}")
    return blob, hdr_map


def _nearest_grid_resize(src: ArrayF64, dst_h: int, dst_w: int) -> ArrayF64:
    orig_h, orig_w = src.shape
    row_idx = numpy.clip(numpy.rint(numpy.linspace(0, orig_h - 1, dst_h)).astype(numpy.intp), 0, orig_h - 1)
    col_idx = numpy.clip(numpy.rint(numpy.linspace(0, orig_w - 1, dst_w)).astype(numpy.intp), 0, orig_w - 1)
    return src[row_idx[:, None], col_idx[None, :]]


def _isotropic_depth_spec(img_w: int, img_h: int, k_mat: ArrayF64 | None) -> tuple[int, int, float | None]:
    if k_mat is None:
        return img_w, img_h, None
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    if min(fx, fy) <= 0.0:
        return img_w, img_h, None
    horiz_fov = math.degrees(2.0 * math.atan(img_w / (2.0 * fx)))
    ratio = fy / fx
    req_w = img_w if abs(ratio - 1.0) < 0.01 else max(16, int(round(img_w * ratio)))
    req_h = img_h
    total_px = req_w * req_h
    if total_px > MAX_DEPTH_PIXELS:
        factor = math.sqrt(MAX_DEPTH_PIXELS / float(total_px))
        req_w = max(16, int(req_w * factor))
        req_h = max(16, int(req_h * factor))
    return req_w, req_h, float(horiz_fov)


def _rgb_digest(frame: CameraFrame) -> str:
    return array_digest(frame.rgb)


class _BoundedLru:
    """Fixed-capacity least-recently-used memoization store."""

    def __init__(self, maxsize: int = 32):
        self.maxsize = max(1, int(maxsize))
        self._entries: collections.OrderedDict[Any, Any] = collections.OrderedDict()

    def clear(self) -> None:
        self._entries.clear()

    def get(self, key: Any, loader: Callable[[], Any]):
        try:
            cached = self._entries.pop(key)
        except KeyError:
            cached = loader()
        self._entries[key] = cached
        while len(self._entries) > self.maxsize:
            self._entries.popitem(last=False)
        return cached


class _HttpEndpointBase:
    """Shared base storing endpoint URL and socket timeout for loopback clients."""

    def __init__(self, base_url: str | None, env_var: str, fallback: str, timeout: float) -> None:
        self.base_url = _pick_endpoint(base_url, env_var, fallback)
        self.timeout = float(timeout)


class _MemoizedBase:
    """Shared LRU wrapper backing cached segmentation and depth providers."""

    def __init__(self, inner: Any, maxsize: int) -> None:
        self.inner = inner
        self._cache = _BoundedLru(maxsize)

    def clear(self) -> None:
        """Drop all cached entries."""
        self._cache.clear()


def array_digest(arr: ArrayF64) -> str:
    """Compute a 16-hex-character SHA-256 prefix over contiguous array memory."""
    contiguous = numpy.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()[:16]


def encode_png(rgb: ArrayF64) -> bytes:
    """Convert an HxWx3 RGB array into lossless PNG bytes."""
    sink = io.BytesIO()
    Image.fromarray(numpy.asarray(rgb, dtype=numpy.uint8)).save(sink, format="PNG")
    return sink.getvalue()


def decode_mask_png(b64_png: str, expected_shape: tuple[int, int]) -> ArrayF64:
    """Decode a base64 grayscale PNG string into a boolean array of ``expected_shape``."""
    payload = base64.b64decode(b64_png)
    with Image.open(io.BytesIO(payload)) as decoded:
        gray = numpy.asarray(decoded.convert("L"))
    binary = gray > 127
    if binary.shape != expected_shape:
        raise VisionError(f"mask shape {binary.shape} disagrees with image {expected_shape}")
    return binary


def build_multipart(fields: FormFields, files: UploadMap) -> tuple[bytes, str]:
    """Encode form fields and binary attachments as RFC-compatible multipart bytes."""
    delim = f"--{_MULTIPART_TAG}\r\n".encode("ascii")
    segments: list[bytes] = []
    for field_name, field_val in fields.items():
        if field_val is None:
            continue
        head = f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'.encode("utf-8")
        segments.extend((delim, head, f"{field_val}\r\n".encode("utf-8")))
    for part_name, (fname, data, content_mime) in files.items():
        head = (
            f'Content-Disposition: form-data; name="{part_name}"; filename="{fname}"\r\n'
            f"Content-Type: {content_mime}\r\n\r\n"
        ).encode("utf-8")
        segments.extend((delim, head, data, b"\r\n"))
    segments.append(f"--{_MULTIPART_TAG}--\r\n".encode("ascii"))
    return b"".join(segments), f"multipart/form-data; boundary={_MULTIPART_TAG}"


class EndpointGuard:
    """Verifies local perception and 4D-WAM server model identities, digests, and readiness."""

    def __init__(
        self,
        *,
        depth_url: str | None = None,
        sam_url: str | None = None,
        wam_url: str | None = None,
        timeout: float = 60.0,
        audit_fn: Callable[..., None] | None = None,
    ) -> None:
        self.urls = {
            "depth": _pick_endpoint(depth_url, "E5PRIT_RUA_DEPTH_URL", DEFAULT_DEPTH_URL),
            "segment": _pick_endpoint(sam_url, "E5PRIT_RUA_SAM3_URL", DEFAULT_SAM3_URL),
            "wam": _pick_endpoint(wam_url, "E5PRIT_RUA_WAM_URL", DEFAULT_WAM_URL),
        }
        self.timeout = float(timeout)
        self.audit = audit_fn if audit_fn is not None else (lambda *_args, **_kw: None)

    def _fetch_json(self, svc_key: str, route: str) -> dict[str, Any]:
        status, blob, _ = _exchange_http("GET", f"{self.urls[svc_key]}{route}", service=svc_key, timeout_s=self.timeout)
        if status >= 300:
            self.audit("service_probe_error", service=svc_key, path=route, status=status)
            raise VisionError(f"{svc_key} {route} returned HTTP {status}")
        return json.loads(blob.decode("utf-8"))

    def _check_depth_service(self) -> dict[str, Any]:
        info = self._fetch_json("depth", "/health")
        if bool(info.get("mock")):
            raise VisionError("depth_service_mock_rejected")
        if (info.get("model"), info.get("checkpoint_sha256")) != MODELS["depth"]:
            raise VisionError("depth_service_identity_mismatch")
        if info.get("status") != "ready" or info.get("revision") != MOGE3_REVISION:
            raise VisionError("depth_service_not_ready_or_wrong_revision")
        return info

    def _check_segment_service(self) -> dict[str, Any]:
        info = self._fetch_json("segment", "/v1/model")
        if bool(info.get("mock")):
            raise VisionError("segment_service_mock_rejected")
        if (info.get("model"), info.get("checkpoint_sha256")) not in _ACCEPTED_SEG_MODEL_PAIRS:
            raise VisionError("segment_service_identity_mismatch")
        if not self._fetch_json("segment", "/health/ready").get("ready"):
            raise VisionError("segment_service_not_ready")
        return info

    def _check_wam_service(self) -> dict[str, Any]:
        info = self._fetch_json("wam", "/health")
        if bool(info.get("mock")):
            raise VisionError("wam_service_mock_rejected")
        if info.get("status") != "ready" or not bool(info.get("healthy")):
            raise VisionError("wam_service_not_ready")
        if info.get("model") != WAM4D_MODEL_ID or info.get("revision") != WAM4D_REVISION:
            raise VisionError("wam_service_identity_mismatch")
        if (
            info.get("weights_sha256") != WAM4D_WEIGHT_SHA256
            or info.get("checkpoint_sha256") != WAM4D_COMBINED_SHA256
        ):
            raise VisionError("wam_service_checksum_mismatch")
        if not bool(info.get("stateless")):
            raise VisionError("wam_service_not_stateless")
        return info

    def verify_identity(
        self,
        *,
        depth_enabled: bool = True,
        wam_enabled: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Probe configured local servers and validate expected checksums and revisions."""
        report: dict[str, dict[str, Any]] = {}
        if depth_enabled:
            report["depth"] = self._check_depth_service()
        report["segment"] = self._check_segment_service()
        if wam_enabled:
            report["wam4d"] = self._check_wam_service()
        return report


def _parse_segment_response(blob: bytes, expected_hw: tuple[int, int], prompt: str) -> list[Mask]:
    body = json.loads(blob.decode("utf-8"))
    rows, cols = expected_hw
    if (int(body.get("height", -1)), int(body.get("width", -1))) != expected_hw:
        raise VisionError("segmenter response size disagrees with input frame")
    fallback_box = (0, 0, cols, rows)
    results: list[Mask] = []
    for entry in body.get("masks", []):
        pix_mask = decode_mask_png(entry["mask_png_base64"], expected_hw)
        raw_box = entry.get("box_xyxy", fallback_box)[:4]
        xyxy = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
        results.append(Mask(binary=pix_mask, score=float(entry.get("score", 0.0)), box_xyxy=xyxy, label=prompt))
    return sorted(results, key=lambda item: item.score, reverse=True)


def _decode_depth_blob(blob: bytes, hdr_map: HeaderMap, req_hw: tuple[int, int], out_hw: tuple[int, int]) -> ArrayF64:
    if hdr_map.get("x-pointcloud-unit", "metre") != "metre":
        raise VisionError("depth service returned non-metre units")
    cloud = numpy.load(io.BytesIO(blob), allow_pickle=False)
    want_shape = (req_hw[0], req_hw[1], 3)
    if cloud.shape != want_shape:
        raise VisionError(f"depth response shape {cloud.shape} != {want_shape}")
    depth_z = cloud[..., 2].astype(numpy.float64, copy=True)
    depth_z[~numpy.isfinite(depth_z) | (depth_z <= 0.0)] = numpy.nan
    return depth_z if req_hw == out_hw else _nearest_grid_resize(depth_z, out_hw[0], out_hw[1])


def _png_attachment(rgb: ArrayF64) -> UploadMap:
    return {"image": ("rgb.png", encode_png(rgb), "image/png")}


class RemoteDepthClient(_HttpEndpointBase):
    """Loopback client for dense metric point-cloud depth estimation."""

    def __init__(self, base_url: str | None = None, timeout: float = 90.0) -> None:
        super().__init__(base_url, "E5PRIT_RUA_DEPTH_URL", DEFAULT_DEPTH_URL, timeout)

    def depth(self, frame: CameraFrame) -> ArrayF64:
        """Query the depth endpoint for ``frame`` and return metric Z in meters."""
        orig_h, orig_w = frame.shape
        req_w, req_h, fov_deg = _isotropic_depth_spec(orig_w, orig_h, frame.intrinsics)
        img_rgb = frame.rgb
        if (req_w, req_h) != (orig_w, orig_h):
            img_rgb = numpy.asarray(Image.fromarray(img_rgb).resize((req_w, req_h), Image.Resampling.BILINEAR), dtype=numpy.uint8)
        params: FormFields = {"output_dtype": "float32", "compression": "none"}
        if fov_deg is not None:
            params["fov_x"] = f"{fov_deg:.6f}"
        route_url = self.base_url + "/v1/pointcloud"
        blob, hdr_map = _post_form_payload(route_url, params, _png_attachment(img_rgb), service="moge3", timeout_s=self.timeout)
        return _decode_depth_blob(blob, hdr_map, (req_h, req_w), (orig_h, orig_w))


class RemoteMaskClient(_HttpEndpointBase):
    """Loopback client for text-prompted SAM3 instance segmentation."""

    def __init__(self, base_url: str | None = None, timeout: float = 60.0) -> None:
        super().__init__(base_url, "E5PRIT_RUA_SAM3_URL", DEFAULT_SAM3_URL, timeout)

    def segment(self, frame: CameraFrame, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Mask]:
        """Request instance masks matching ``text`` sorted from highest to lowest score."""
        query = str(text).strip()
        if not query:
            raise VisionError("segmentation prompt must be non-empty")
        params: FormFields = {"text": query, "min_score": float(min_score), "max_masks": int(max_masks)}
        route_url = self.base_url + "/v1/segment"
        blob, _ = _post_form_payload(route_url, params, _png_attachment(frame.rgb), service="sam3", timeout_s=self.timeout)
        return _parse_segment_response(blob, frame.shape, query)


class MemoizedDepthProvider(_MemoizedBase):
    """LRU cache wrapper keyed on RGB frame hash and camera intrinsics hash."""

    def __init__(self, inner: RemoteDepthClient, maxsize: int = 32) -> None:
        super().__init__(inner, maxsize)

    def depth(self, frame: CameraFrame) -> ArrayF64:
        """Return a memoized or freshly estimated depth image for ``frame``."""
        calib_tag = None if frame.intrinsics is None else array_digest(frame.intrinsics)
        cache_key = (_rgb_digest(frame), calib_tag)
        return self._cache.get(cache_key, lambda: self.inner.depth(frame))


class MemoizedMaskProvider(_MemoizedBase):
    """LRU cache wrapper keyed on RGB hash, prompt text, score threshold, and mask limit."""

    def __init__(self, inner: RemoteMaskClient, maxsize: int = 64) -> None:
        super().__init__(inner, maxsize)

    def segment(self, frame: CameraFrame, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Mask]:
        """Return memoized or freshly segmented masks for ``frame`` and ``text``."""
        cache_key = (_rgb_digest(frame), str(text).strip(), round(float(min_score), 3), int(max_masks))
        return self._cache.get(cache_key, lambda: self.inner.segment(frame, text, min_score=min_score, max_masks=max_masks))


def build_vision_providers(
    *,
    sam3_url: str | None = None,
    depth_url: str | None = None,
    depth_mode: str | None = None,
) -> tuple[MemoizedMaskProvider, MemoizedDepthProvider | None]:
    """Instantiate memoized segmentation and optional depth providers."""
    mode = (depth_mode or os.environ.get("E5PRIT_RUA_DEPTH_MODE") or "service").strip().lower()
    seg_provider = MemoizedMaskProvider(RemoteMaskClient(base_url=sam3_url))
    depth_provider = None if mode == "none" else MemoizedDepthProvider(RemoteDepthClient(base_url=depth_url))
    return seg_provider, depth_provider
