"""HTTP access to the SAM3 segmentation server that runs on this host (services/sam3_server.py).

    client = SegmentClient("http://127.0.0.1:18300")
    client.segment(rgb, text="cup")                              # every cup, best first
    client.segment(rgb, points=clicks, box=(250, 180, 390, 300))  # clicks: a list such as [(320, 240)]

Points use (column, row) order.  A box goes to SAM as given, (x0, y0, x1, y1) as outline(box=) takes it: x1 and y1 one past its
last pixels.  A picture is sent once, by its hash.  One client may be used from several threads at once.
"""

from __future__ import annotations

import base64
import hashlib
import io
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

import httpx
import numpy as np
from PIL import Image

SERVICE_URL = "http://127.0.0.1:18300"


class SegmentError(RuntimeError):
    """Raised when the server rejects a request or cannot complete it."""

    def __init__(self, message: str, status: int | None = None):
        self.status = status
        RuntimeError.__init__(self, message)


class SegmentUnavailable(SegmentError):
    """Raised when the server gives no answer at all (a failed connection or a timeout)."""


def _mask_middle(segment: Segment) -> tuple[float, float]:
    # the mean column, then the mean row, of the mask's pixels
    middle = [float(np.mean(spots)) for spots in np.nonzero(segment.mask)]
    mean_row, mean_column = middle
    return mean_column, mean_row


@dataclass(eq=False)
class Segment:
    mask: np.ndarray  #: bool, H x W
    score: float
    box: tuple[int, int, int, int]  #: inclusive pixels
    area: int = 0
    center = property(_mask_middle)


def picture_key(rgb: np.ndarray) -> str:
    """Hash under which the server files an RGB uint8 image (its size plus its pixel bytes)."""
    parts = [_size_stamp(rgb), np.ascontiguousarray(rgb).tobytes()]
    return hashlib.sha256(b"".join(parts)).hexdigest()


def _size_stamp(rgb: np.ndarray) -> bytes:
    height, width = rgb.shape[:2]
    return b"%dx%d:" % (height, width)


def _checked_picture(image) -> np.ndarray:
    if _is_rgb8(image):
        return np.ascontiguousarray(image)
    raise ValueError(_not_rgb(image))


def _is_rgb8(image) -> bool:
    return isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8


def _not_rgb(image) -> str:
    return ("expected an RGB image as a uint8 array shaped H x W x 3, got "
            f"{type(image).__name__} {getattr(image, 'shape', '')} {getattr(image, 'dtype', '')}")


def _checked_points(points: Any) -> list[list[float]]:
    pairs = _as_pairs(points)
    if pairs is None or not (len(pairs) and np.isfinite(pairs).all()):
        raise ValueError(f"give points as one or more (x, y) pairs in a list, not {points!r}")
    return pairs.tolist()


def _as_pairs(points: Any) -> np.ndarray | None:
    # the points as an (N, 2) float array, one pair alone as N = 1; None when they are not shaped so
    try:
        pairs = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if pairs.shape == (2,):
        return pairs.reshape(1, 2)
    return pairs if pairs.ndim == 2 and pairs.shape[1] == 2 else None


def _request_body(text, points, labels, box, max_masks, min_score, multimask) -> dict[str, Any]:
    body: dict[str, Any] = {"max_masks": None if max_masks is None else int(max_masks), "min_score": float(min_score)}
    if text is not None:
        if any(v is not None for v in (points, labels, box)):
            raise ValueError("text cannot be combined with points or box")
        return body | {"text": str(text)}
    if points is None and box is None:
        raise ValueError("at least one of text=, points= and box= must be given")
    if points is None and labels is not None:
        raise ValueError("labels need points")
    if points is not None:
        body["points"] = _checked_points(points)
        body["labels"] = [1] * len(body["points"]) if labels is None else [int(v) for v in labels]
    if box is not None:
        body["box"] = [float(v) for v in box]
        if len(body["box"]) != 4:
            raise ValueError(f"box {box!r} is not four corner values (x0, y0, x1, y1)")
    if multimask is not None:
        body["multimask"] = bool(multimask)
    return body


#: what SegmentClient.stats counts (besides the milliseconds spent in segment)
_COUNTS = ("segments", "uploads", "reuploads", "retries")


def _local_client(url: str, timeout_s: float) -> httpx.Client:
    # the service is on this machine: never through a proxy
    return httpx.Client(base_url=url, timeout=timeout_s, trust_env=False)


def _answered(status: int, answer: dict, asked: str) -> dict:
    # the answer of a request that the service accepted
    if status != 200:
        raise SegmentError(f"{asked} answered {status}: {answer.get('error', answer)}", status)
    return answer


def _image_body(rgb: np.ndarray) -> dict[str, Any]:
    raw = base64.b64encode(rgb.tobytes())  # raw bytes
    return {"rgb_b64": raw.decode("ascii"), "shape": list(rgb.shape[:2])}


def _reply(response: httpx.Response) -> tuple[int, dict]:
    # the status and the reply's JSON object; anything else as an error text
    try:
        answer = response.json()
    except ValueError:
        answer = {"error": response.text[:300]}
    return response.status_code, answer if isinstance(answer, dict) else {"error": repr(answer)[:300]}


def _push(sent: OrderedDict, key: str, limit: int) -> None:
    # the newest picture the service holds; the oldest beyond ``limit`` are forgotten
    sent[key] = None
    for _ in range(len(sent) - limit):
        sent.popitem(last=False)


def _gpu_busy(status: int, answer: dict) -> bool:
    # a shared GPU ran out of memory for a moment
    return status == 503 and "out of memory" in str(answer.get("error", ""))


class SegmentClient:
    """One service; every call waits for its answer."""

    def __init__(self, url: str = SERVICE_URL, timeout_s: float = 30.0, *, remember: int = 512):
        self.url, self._timeout, self._remember = url.rstrip("/"), timeout_s, remember
        self._http = _local_client(self.url, timeout_s)
        #: pictures the service has, as far as known, and the counts; both guarded by the lock
        self._sent: OrderedDict[str, None] = OrderedDict()
        self.stats, self._lock = dict.fromkeys(_COUNTS, 0) | {"ms": 0.0}, threading.Lock()

    def segment(self, image: np.ndarray, *, text: str | None = None, points: Sequence | None = None, labels: Sequence[int] | None = None,
                box: Sequence[float] | None = None, max_masks: int | None = 8, min_score: float = 0.0,
                multimask: bool | None = None) -> list[Segment]:
        """Ask for masks: a text prompt returns every matching instance, while points and/or a box describe a single object;
        the strongest match comes first."""
        begin = time.perf_counter()
        rgb = _checked_picture(image)
        body = _request_body(text, points, labels, box, max_masks, min_score, multimask)
        key = body["image_id"] = self._ensure(rgb)
        status, answer = self._post("/segment", body)
        if status == 404 and answer.get("error") == "unknown image":  # dropped, or the service restarted
            with self._lock:
                self._sent.pop(key, None)
            self._count("reuploads")
            self._ensure(rgb)
            status, answer = self._post("/segment", body)
        if status != 200:
            raise SegmentError(f"segment failed ({status}): {answer.get('error', answer)}", status)
        found = [_decoded(item, rgb.shape[:2]) for item in answer.get("masks", [])]
        self._count("segments", (time.perf_counter() - begin) * 1000)
        return found

    def upload(self, image: np.ndarray) -> str:
        """Push an image to the server before it is needed and give back the key it is stored under."""
        rgb = _checked_picture(image)
        return self._ensure(rgb)

    def health(self) -> dict:
        return _answered(*self._request("GET", "/health", None), "/health")

    def available(self) -> bool:
        try:
            answer = self.health()
        except SegmentError:
            return False
        return bool(answer.get("ok"))

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "SegmentClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _count(self, what: str, ms: float = 0.0) -> None:
        with self._lock:
            for name, step in ((what, 1), ("ms", ms)):
                self.stats[name] += step

    def _ensure(self, rgb: np.ndarray) -> str:
        """The picture's id; a picture the service is not known to hold is sent first, and must come back under that id."""
        key = picture_key(rgb)
        with self._lock:
            known = key in self._sent
            if known:
                self._sent.move_to_end(key)
        if known:
            return key
        named = _answered(*self._post("/image", _image_body(rgb)), "POST /image").get("image_id")
        if named != key:
            raise SegmentError(f"image id mismatch: sent {key!r}, the service answered {named!r}")
        self._count("uploads")
        with self._lock:
            _push(self._sent, key, self._remember)
        return key

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        for pause in (None, 1.0):  # a second try, a moment later, when the GPU was busy
            if pause is not None:
                time.sleep(pause)
                self._count("retries")
            reply = self._request("POST", path, body)
            if not _gpu_busy(*reply):
                break
        return reply

    def _request(self, method: str, path: str, body: dict | None) -> tuple[int, dict]:
        try:
            return _reply(self._try(method, path, body))
        except httpx.TransportError as exc:
            raise self._unreachable(exc) from exc

    def _unreachable(self, exc: httpx.TransportError) -> SegmentUnavailable:
        if isinstance(exc, httpx.TimeoutException):
            return SegmentUnavailable(f"no reply from SAM3 at {self.url} in {self._timeout:g}s ({type(exc).__name__})")
        return SegmentUnavailable(f"SAM3 service at {self.url} is not reachable ({type(exc).__name__}: {exc}); with sam3_url "
                                  "empty the policy server starts its own (RAASC/server/sam3_service.py), else start "
                                  "services/sam3_server.py --port PORT")

    def _try(self, method, path, body):
        """One request, once more after a lost connection."""
        try:
            return self._http.request(method, path, json=body)
        except httpx.TimeoutException:
            raise
        except httpx.TransportError:
            self._count("retries")
            time.sleep(0.2)
        return self._http.request(method, path, json=body)


def _png_mask(encoded: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as picture:
        return np.asarray(picture.convert("L")) > 0


def _decoded(item: dict, shape: tuple[int, int]) -> Segment:
    mask = _png_mask(item["png_b64"])
    _fits(mask.shape, tuple(shape))
    return Segment(mask, *_numbers(item, mask))


def _fits(got, expected) -> None:
    if got != expected:
        raise SegmentError(f"mask shape {got} does not match the picture's {expected}")


def _numbers(item: dict, mask: np.ndarray) -> tuple[float, tuple[int, ...], int]:
    # score, box, and the area as reported, else counted
    return float(item["score"]), tuple(map(int, item["box"])), int(item.get("area", mask.sum()))
