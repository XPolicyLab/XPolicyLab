"""HTTP client and serialized single-worker wrapper for the local 4D-WAM action service."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
import json
import queue
import threading
import time
from typing import Any, Callable, Protocol
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _open_request(req: urllib.request.Request, *, timeout_s: float):
    host = (urllib.parse.urlsplit(req.full_url).hostname or "").strip().lower()
    if host in _LOOPBACK_HOSTS:
        return _DIRECT_OPENER.open(req, timeout=timeout_s)
    return urllib.request.urlopen(req, timeout=timeout_s)


class WamActionProvider(Protocol):
    """Minimal synchronous prediction contract consumed by the guarded WAM controller."""

    def predict(self, obs: Mapping[str, Any], instruction: str) -> Any: ...


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


class RemoteWamClient:
    """Posts single-shot 4D-WAM inference requests to ``POST {url}/infer``."""

    def __init__(self, url: str, *, timeout_s: float = 8.0, episode_id: str | None = None) -> None:
        self.url = str(url).rstrip("/")
        self.timeout_s = max(0.1, float(timeout_s))
        self.episode_id = str(episode_id or f"ep-{uuid.uuid4().hex[:12]}")

    def predict(self, obs: Mapping[str, Any], instruction: str) -> dict[str, Any]:
        obs_payload = _to_jsonable(obs)
        if isinstance(obs_payload, dict) and not obs_payload.get("episode_id"):
            obs_payload["episode_id"] = self.episode_id
        payload = {
            "model": "wam4d",
            "op": "predict",
            "obs": obs_payload,
            "instruction": str(instruction),
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}/infer",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with _open_request(req, timeout_s=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
                return {"status": "timeout", "error": f"{type(exc).__name__}: {exc}"}
            return {"status": "offline", "error": f"{type(exc).__name__}: {exc}"}
        except TimeoutError as exc:
            return {"status": "timeout", "error": f"{type(exc).__name__}: {exc}"}
        except (OSError, ValueError) as exc:
            return {"status": "offline", "error": f"{type(exc).__name__}: {exc}"}
        if not isinstance(parsed, dict):
            return {"status": "offline", "error": "non-object response from wam service"}
        return parsed

    def reset(self) -> bool:
        """Request explicit model-state reset on ``POST {url}/reset`` at episode boundaries."""
        req = urllib.request.Request(
            f"{self.url}/reset",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with _open_request(req, timeout_s=min(self.timeout_s, 2.0)) as resp:
                return int(getattr(resp, "status", 200)) == 200
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False


class SerializedWamWorker:
    """Runs WAM inference on one daemon thread with per-call timeouts and cumulative budget."""

    def __init__(
        self,
        predict_fn: Callable[[Mapping[str, Any], str], Any],
        *,
        timeout_s: float = 8.0,
        budget_s: float = 45.0,
    ) -> None:
        self._predict_fn = predict_fn
        self.timeout_s = max(0.01, float(timeout_s))
        self.budget_s = max(0.0, float(budget_s))
        self._queue: queue.Queue[tuple[Mapping[str, Any], str, Future[Any]] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._used_s = 0.0
        self._job_started_at: float | None = None
        self._closed = False
        self._in_flight = False
        self._thread = threading.Thread(target=self._loop, name="e5prit-wam", daemon=True)
        self._thread.start()

    @property
    def used_s(self) -> float:
        with self._lock:
            inflight_s = (
                max(0.0, time.monotonic() - self._job_started_at)
                if self._job_started_at is not None
                else 0.0
            )
            return float(self._used_s + inflight_s)

    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            obs, instruction, fut = job
            started = time.monotonic()
            with self._lock:
                if self._job_started_at is None:
                    self._job_started_at = started
            if fut.cancelled():
                with self._lock:
                    self._used_s += max(0.0, time.monotonic() - (self._job_started_at or started))
                    self._job_started_at = None
                    self._in_flight = False
                continue
            try:
                result = self._predict_fn(obs, instruction)
                if not fut.done():
                    fut.set_result(result)
            except Exception as exc:  # noqa: BLE001
                if not fut.done():
                    fut.set_result({"status": "offline", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                with self._lock:
                    base = self._job_started_at if self._job_started_at is not None else started
                    self._used_s += max(0.0, time.monotonic() - base)
                    self._job_started_at = None
                    self._in_flight = False

    def predict(self, obs: Mapping[str, Any], instruction: str) -> Any:
        fut: Future[Any] = Future()
        with self._lock:
            if self._closed:
                return {"status": "closed", "error": "wam worker closed"}
            now = time.monotonic()
            inflight_s = max(0.0, now - self._job_started_at) if self._job_started_at is not None else 0.0
            remaining = self.budget_s - (self._used_s + inflight_s)
            if remaining <= 0.0:
                return {"status": "budget_exhausted", "error": "wam time budget exhausted"}
            if self._in_flight:
                return {"status": "busy", "error": "previous wam request still running"}
            self._in_flight = True
            self._job_started_at = now
            wait_s = min(self.timeout_s, remaining)
            self._queue.put((obs, str(instruction), fut))

        try:
            return fut.result(timeout=wait_s)
        except FutureTimeoutError:
            fut.cancel()
            return {"status": "timeout", "error": f"wam request exceeded {wait_s:.2f}s"}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
