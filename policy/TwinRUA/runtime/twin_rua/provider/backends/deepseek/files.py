"""Upload original images once per client/credential; retain local replay sources."""

from __future__ import annotations

import base64
import hashlib
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import httpx

from twin_rua.services.errors import HttpCallError
from twin_rua.services.http import HttpTransport
from twin_rua.telemetry.logging import get_logger

logger = get_logger("provider.backends.deepseek.files")
_FORMATS = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp"}
_LIFETIME_S = 14400
_PRUNE_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="deepseek-files-prune")


def _is_plain_http_transport(transport) -> bool:
    if not isinstance(transport, HttpTransport):
        return False
    if "request" in transport.__dict__ or type(transport).request is not HttpTransport.request:
        return False
    client = getattr(transport, "client", None)
    if not isinstance(client, httpx.Client):
        return False
    return isinstance(getattr(client, "_transport", None), httpx.HTTPTransport)


def _request_with_deadline(
    transport,
    method: str,
    url: str,
    *,
    deadline_monotonic: float | None,
    timeout_s: float,
    check: bool = True,
    headers: dict | None = None,
    content: bytes | None = None,
    data: dict | None = None,
    files: dict | None = None,
    error_msg: str = "DeepSeek Files deadline exceeded",
):
    if deadline_monotonic is None:
        kwargs: dict = {"timeout_s": timeout_s}
        if headers is not None:
            kwargs["headers"] = headers
        if content is not None:
            kwargs["content"] = content
        if data is not None:
            kwargs["data"] = data
        if files is not None:
            kwargs["files"] = files
        if not check:
            kwargs["check"] = False
        return transport.request(method, url, **kwargs)

    remaining = deadline_monotonic - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError(error_msg)
    limit_s = min(float(timeout_s), remaining)

    done = threading.Event()
    cancelled = threading.Event()
    result_box: list = []
    error_box: list[BaseException] = []
    plain = _is_plain_http_transport(transport)

    def _target() -> None:
        try:
            if plain:
                connect_s = min(limit_s, getattr(transport, "connect_timeout_s", 10.0))
                req_kwargs: dict = {
                    "timeout": httpx.Timeout(limit_s, connect=connect_s, pool=connect_s),
                }
                if headers is not None:
                    req_kwargs["headers"] = headers
                if content is not None:
                    req_kwargs["content"] = content
                if data is not None:
                    req_kwargs["data"] = data
                if files is not None:
                    req_kwargs["files"] = files
                with transport.client.stream(method, url, **req_kwargs) as stream_resp:
                    chunks: list[bytes] = []
                    for chunk in stream_resp.iter_bytes():
                        if cancelled.is_set() or time.monotonic() >= deadline_monotonic:
                            raise TimeoutError(error_msg)
                        chunks.append(chunk)
                    if cancelled.is_set():
                        raise TimeoutError(error_msg)
                    buffered_headers = [
                        (k, v)
                        for k, v in stream_resp.headers.multi_items()
                        if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
                    ]
                    buffered = httpx.Response(
                        stream_resp.status_code,
                        headers=buffered_headers,
                        content=b"".join(chunks),
                    )
                if check and not 200 <= buffered.status_code < 300:
                    raise HttpCallError(buffered)
                result_box.append(buffered)
            else:
                kwargs: dict = {"timeout_s": limit_s}
                if headers is not None:
                    kwargs["headers"] = headers
                if content is not None:
                    kwargs["content"] = content
                if data is not None:
                    kwargs["data"] = data
                if files is not None:
                    kwargs["files"] = files
                if not check:
                    kwargs["check"] = False
                result_box.append(transport.request(method, url, **kwargs))
        except BaseException as exc:
            error_box.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=_target, name="deepseek-files-deadline", daemon=True)
    worker.start()
    if not done.is_set():
        wait_s = deadline_monotonic - time.monotonic()
        if wait_s <= 0.0 or not done.wait(wait_s):
            cancelled.set()
            raise TimeoutError(error_msg)
    if error_box:
        raise error_box[0]
    return result_box[0]


class DeepSeekFiles:
    def __init__(self, transport: HttpTransport, base_url: str, *, state_dir=None,
                 release_state_dir=None,
                 acquire_timeout_s: float = 10800, upload_timeout_s: float = 600,
                 release_timeout_s: float = 15, deadline_monotonic: float | None = None) -> None:
        self._transport = transport
        self._url = base_url.rstrip("/").removesuffix("/v1") + "/files"
        self._cache: dict[tuple[str, str], dict] = {}
        self._owned: list[tuple[str, dict]] = []
        self._lock = Lock()
        self._closed = False
        self._upload_timeout_s = float(upload_timeout_s)
        self._image_turn = 0
        self._deadline_monotonic = None if deadline_monotonic is None else float(deadline_monotonic)
        broker_url = os.environ.get("TWIN_RUA_DEEPSEEK_FILES_BROKER_URL")
        env_state_dir = os.environ.get("TWIN_RUA_DEEPSEEK_FILES_STATE_DIR")
        state_dir = state_dir or env_state_dir
        if broker_url and not state_dir:
            raise ValueError("Set TWIN_RUA_DEEPSEEK_FILES_STATE_DIR when using a Files broker")
        self._broker = (
            _BrokerFiles(
                transport, broker_url, state_dir,
                release_state_dir=release_state_dir or env_state_dir,
                acquire_timeout_s=acquire_timeout_s, upload_timeout_s=upload_timeout_s,
                release_timeout_s=release_timeout_s, deadline_monotonic=deadline_monotonic,
            )
            if broker_url else None
        )

    def prepare_request(self, body: dict, headers: dict, exchange: dict) -> None:
        if self._broker is not None:
            with self._lock:
                if self._closed:
                    raise RuntimeError("DeepSeek Files session is closed")
            self._broker.prepare_request(body, headers, exchange)
            return
        authorization = next((v for k, v in headers.items() if k.lower() == "authorization"), "")
        records = exchange.setdefault("provider_files", [])
        # Serialize preparation, including uploads, to deduplicate simultaneous turns.
        active_keys = set()
        with self._lock:
            if self._closed:
                raise RuntimeError("DeepSeek Files session is closed")
            for message in body["messages"]:
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                for index, part in enumerate(content):
                    if part.get("type") != "image_url":
                        continue
                    image = part["image_url"]
                    url = image["url"]
                    # File references ignore detail; preserve explicit low-resolution inputs.
                    if not url.startswith("data:") or image.get("detail") == "low":
                        continue
                    file_id = self._file_id(url, authorization, records, active_keys)
                    content[index] = {"type": "file", "file_id": file_id}
            if not active_keys:
                return
            self._image_turn += 1
            for key in active_keys:
                self._cache[key]["last_image_turn"] = self._image_turn

            stale = [key for key, entry in self._cache.items()
                     if key not in active_keys and self._image_turn - entry["last_image_turn"] >= 2]
            if not stale:
                return
            stale_ids = {(key[0], self._cache.pop(key)["file_id"]) for key in stale}
            stale_ids.difference_update((key[0], entry["file_id"]) for key, entry in self._cache.items())
            self._owned = [(auth, entry) for auth, entry in self._owned
                           if (auth, entry["file_id"]) not in stale_ids]

        for auth, file_id in stale_ids:
            _PRUNE_POOL.submit(self._delete_stale, auth, file_id)

    def _delete_stale(self, authorization: str, file_id: str) -> None:
        with self._lock:
            if any(key[0] == authorization and entry["file_id"] == file_id
                   for key, entry in self._cache.items()):
                return
        try:
            self._transport.request("DELETE", self._url + "/" + file_id, check=False,
                                    timeout_s=3.0, headers={"Authorization": authorization})
        except Exception:
            pass  # Expiration covers failed deletes, including a closed transport.

    def _file_id(self, url: str, authorization: str, records: list[dict], active_keys: set) -> str:
        if not authorization:
            raise ValueError("DeepSeek image uploads require Authorization")
        prefix, payload = url.split(",", 1)
        media_type = prefix.removeprefix("data:").removesuffix(";base64")
        if media_type not in _FORMATS or not prefix.endswith(";base64"):
            raise ValueError("DeepSeek Files requires base64 JPEG, PNG, GIF or WebP")
        data = base64.b64decode(payload, validate=True)
        if len(data) > 64 * 1024 * 1024:
            raise ValueError("DeepSeek image exceeds the 64 MiB upload limit")
        digest = hashlib.sha256(data).hexdigest()
        key = (authorization, digest)
        stored = self._cache.get(key)
        reused = stored is not None and stored["expires_at"] > time.time() + 1800
        record = {"sha256": digest, "bytes": len(data), "reused": reused}
        records.append(record)
        if not reused:
            try:
                for attempt in range(3):
                    try:
                        deadline = self._deadline_monotonic
                        if deadline is not None:
                            deadline = min(deadline, time.monotonic() + self._upload_timeout_s)
                        result = _request_with_deadline(
                            self._transport, "POST", self._url,
                            deadline_monotonic=deadline, timeout_s=self._upload_timeout_s,
                            headers={"Authorization": authorization},
                            data={"purpose": "user_data", "expires_after[anchor]": "created_at",
                                  "expires_after[seconds]": str(_LIFETIME_S)},
                            files={"file": (digest + "." + _FORMATS[media_type], data, media_type)},
                            error_msg="DeepSeek Files upload deadline exceeded",
                        ).json()
                        break
                    except (HttpCallError, httpx.TransportError) as exc:
                        if attempt == 2:
                            raise
                        delay = 2 ** attempt + random.uniform(0, 0.25)
                        if isinstance(exc, HttpCallError):
                            if exc.status not in (408, 429) and not 500 <= exc.status < 600:
                                raise
                            try:
                                retry_after = float(exc.headers.get("Retry-After", ""))
                                if retry_after >= 0:
                                    delay = min(10.0, retry_after)
                            except ValueError:
                                pass
                        if self._deadline_monotonic is not None and time.monotonic() + delay >= self._deadline_monotonic:
                            raise TimeoutError("DeepSeek Files upload deadline exceeded") from exc
                        time.sleep(delay)
                stored = {"file_id": result["id"], "expires_at": result["expires_at"],
                          "last_image_turn": self._image_turn}
                self._owned.append((authorization, stored))
                self._cache[key] = stored
            except Exception as exc:
                record["error"] = type(exc).__name__
                raise
        active_keys.add(key)
        record.update(file_id=stored["file_id"], expires_at=stored["expires_at"])
        return stored["file_id"]

    def finish_request(self, exchange: dict | None) -> None:
        if self._broker is not None:
            self._broker.finish_request(exchange)

    def close(self) -> None:
        if self._broker is not None:
            with self._lock:
                self._closed = True
            self._broker.close()
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            owned, self._owned = self._owned, []
            self._cache.clear()
        if not owned:
            return
        # Bound best-effort cleanup so server shutdown is not held by an unavailable API.
        # Expiration covers interrupted processes, upload timeouts and failed deletions.
        deadline = time.monotonic() + 15
        if self._deadline_monotonic is not None:
            deadline = min(deadline, self._deadline_monotonic)

        def delete(item):
            authorization, stored = item
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                response = _request_with_deadline(
                    self._transport,
                    "DELETE",
                    self._url + "/" + stored["file_id"],
                    deadline_monotonic=deadline,
                    timeout_s=min(3.0, remaining),
                    check=False,
                    headers={"Authorization": authorization},
                    error_msg="DeepSeek Files delete deadline exceeded",
                )
                return response.status_code == 404 or (
                    response.is_success and response.json().get("deleted") is True
                )
            except Exception:
                return False

        with ThreadPoolExecutor(max_workers=16) as pool:
            deleted = sum(pool.map(delete, owned))
        if deleted != len(owned):
            logger.warning("DeepSeek Files cleanup: %d/%d deleted; remaining files expire automatically",
                           deleted, len(owned))


class _BrokerFiles:
    """Lease request images while the provider can still read them."""

    def __init__(self, transport, url, state_dir, *, release_state_dir=None,
                 acquire_timeout_s: float = 10800, upload_timeout_s: float = 600,
                 release_timeout_s: float = 15, deadline_monotonic: float | None = None):
        import uuid
        from pathlib import Path
        self.transport, self.url = transport, url.rstrip("/")
        self.state_dir = Path(state_dir)
        release_dirs = [self.state_dir]
        if release_state_dir:
            extra_path = Path(release_state_dir)
            if extra_path != self.state_dir:
                release_dirs.append(extra_path)
        self._release_dirs = tuple(release_dirs)
        self.session = uuid.uuid4().hex
        self.requests = {}
        self.authorization = None
        self._state_lock = Lock()
        self._closed = False
        self._acquire_timeout_s = float(acquire_timeout_s)
        self._upload_timeout_s = float(upload_timeout_s)
        self._release_timeout_s = float(release_timeout_s)
        self._deadline_monotonic = None if deadline_monotonic is None else float(deadline_monotonic)

    def _effective_timeout(self, base_s: float) -> float:
        if self._deadline_monotonic is None:
            return base_s
        remaining = self._deadline_monotonic - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("DeepSeek Files broker deadline exceeded")
        return min(base_s, remaining)

    def _post(self, path, body, authorization, *, timeout_s=30):
        import json
        url = self.url + path
        headers = {"Authorization": authorization, "Content-Type": "application/json"}
        content = json.dumps(body, separators=(",", ":")).encode()
        return _request_with_deadline(
            self.transport,
            "POST",
            url,
            deadline_monotonic=self._deadline_monotonic,
            timeout_s=timeout_s,
            headers=headers,
            content=content,
            error_msg="DeepSeek Files broker deadline exceeded",
        ).json()

    def _bg_post(self, path: str, body: dict, authorization: str, *, timeout_s: float = 5.0) -> None:
        """Non-blocking best-effort cleanup RPC after caller deadline expiration (split-dir safe)."""
        import json
        url = self.url + path
        headers = {"Authorization": authorization, "Content-Type": "application/json"}
        content = json.dumps(body, separators=(",", ":")).encode()
        plain = _is_plain_http_transport(self.transport)
        trust_env = bool(getattr(getattr(self.transport, "client", None), "_trust_env", False)) if plain else False

        def _send() -> None:
            try:
                if plain:
                    connect_s = min(timeout_s, 2.0)
                    with httpx.Client(
                        timeout=httpx.Timeout(timeout_s, connect=connect_s, pool=connect_s),
                        follow_redirects=False,
                        trust_env=trust_env,
                    ) as client:
                        client.request("POST", url, headers=headers, content=content)
                else:
                    try:
                        resp = self.transport.request(
                            "POST", url, headers=headers, content=content, timeout_s=timeout_s
                        )
                        if hasattr(resp, "json"):
                            resp.json()
                    except Exception:
                        if isinstance(self.transport, HttpTransport):
                            connect_s = min(timeout_s, 2.0)
                            t_env = bool(getattr(getattr(self.transport, "client", None), "_trust_env", False))
                            with httpx.Client(
                                timeout=httpx.Timeout(timeout_s, connect=connect_s, pool=connect_s),
                                follow_redirects=False,
                                trust_env=t_env,
                            ) as client:
                                client.request("POST", url, headers=headers, content=content)
            except Exception:
                pass

        threading.Thread(target=_send, name=f"deepseek-files-bg{path}", daemon=True).start()

    def _release_lease(self, request_id: str, authorization: str) -> None:
        import json
        import os
        try:
            self._post("/release", {"request_id": request_id}, authorization,
                       timeout_s=self._effective_timeout(self._release_timeout_s))
        except Exception as error:
            # A unique durable receipt lets the broker finish a failed release RPC.
            wrote = False
            for root in self._release_dirs:
                try:
                    path = root / "releases" / (request_id + ".json")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".json.new")
                    temporary.write_text(json.dumps({"request_id": request_id}))
                    os.replace(temporary, path)
                    wrote = True
                except OSError:
                    pass
            if not wrote:
                logger.warning("DeepSeek image release remains protected: %s", type(error).__name__)
            if isinstance(error, TimeoutError):
                self._bg_post(
                    "/release",
                    {"request_id": request_id},
                    authorization,
                    timeout_s=min(5.0, self._release_timeout_s),
                )

    def prepare_request(self, body, headers, exchange):
        import os
        import uuid
        authorization = next((v for k, v in headers.items() if k.lower() == "authorization"), "")
        with self._state_lock:
            if self._closed:
                raise RuntimeError("DeepSeek Files session is closed")
            self.authorization = authorization
        parts, images = [], {}
        for message in body["messages"]:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for index, part in enumerate(content):
                if part.get("type") != "image_url":
                    continue
                image = part["image_url"]
                url = image["url"]
                if not url.startswith("data:") or image.get("detail") == "low":
                    continue
                if "," not in url:
                    raise ValueError("DeepSeek Files requires base64 JPEG, PNG, GIF or WebP")
                prefix, payload = url.split(",", 1)
                media_type = prefix.removeprefix("data:").removesuffix(";base64")
                data = base64.b64decode(payload, validate=True)
                if media_type not in _FORMATS or not prefix.endswith(";base64"):
                    raise ValueError("DeepSeek Files requires base64 JPEG, PNG, GIF or WebP")
                if len(data) > 64 * 1024 * 1024:
                    raise ValueError("DeepSeek image exceeds the 64 MiB upload limit")
                digest = hashlib.sha256(data).hexdigest()
                images[digest] = {"sha256": digest, "bytes": len(data), "media_type": media_type,
                                  "data_url": url}
                parts.append((content, index, digest))
        if not images:
            return
        acquire_timeout = self._effective_timeout(self._acquire_timeout_s)
        request_id = uuid.uuid4().hex
        import json
        with self._state_lock:
            if self._closed:
                raise RuntimeError("DeepSeek Files session is closed")
            self.requests[request_id] = authorization
            exchange["provider_files_lease"] = request_id
            self.state_dir.mkdir(parents=True,exist_ok=True)
            with (self.state_dir/"requests.jsonl").open("a") as stream:
                print(json.dumps({"provider_files_lease":request_id,"session":self.session}), file=stream)
        try:
            reservation = self._post("/acquire", {
                "request_id": request_id, "session": self.session,
                "images": [{k: x[k] for k in ["sha256", "bytes", "media_type"]}
                           for x in images.values()],
                "owner": {"pod": os.environ.get("HOSTNAME"), "pid": os.getpid()},
            }, authorization, timeout_s=acquire_timeout)
            with self._state_lock:
                closed_now = self._closed
            if closed_now:
                with self._state_lock:
                    self.requests.pop(request_id, None)
                self._release_lease(request_id, authorization)
                raise RuntimeError("DeepSeek Files session is closed")
            exchange["provider_files_wait_s"] = reservation.get("wait_s", 0)
            exchange["provider_files_waited"] = reservation.get("waited",False)
            stored = reservation["files"]

            def ensure(item):
                digest, image = item
                record = stored[digest]
                if record["file_id"]:
                    return digest, {**record, "reused": True}
                result = self._post("/upload", {"request_id": request_id,
                    "digest": digest, "data_url": image["data_url"]}, authorization,
                    timeout_s=self._effective_timeout(self._upload_timeout_s))
                if not result.get("reused"):
                    with self._state_lock:
                        with (self.state_dir/"uploads.jsonl").open("a") as stream:
                            print(json.dumps({"sha256":digest,"file_id":result["file_id"]}),file=stream)
                return digest, {**result, "reused": bool(result.get("reused"))}

            with ThreadPoolExecutor(max_workers=8) as pool:
                records = dict(pool.map(ensure, images.items()))
            with self._state_lock:
                if self._closed or request_id not in self.requests:
                    self.requests.pop(request_id, None)
                    closed_now = True
                else:
                    closed_now = False
                    evidence = exchange.setdefault("provider_files", [])
                    for content, index, digest in parts:
                        record = records[digest]
                        content[index] = {"type": "file", "file_id": record["file_id"]}
                        evidence.append({"sha256": digest, "bytes": images[digest]["bytes"],
                                         "file_id": record["file_id"], "expires_at": record["expires_at"],
                                         "reused": record["reused"]})
            if closed_now:
                self._release_lease(request_id, authorization)
                raise RuntimeError("DeepSeek Files session is closed")
        except BaseException:
            self.finish_request(exchange)
            raise

    def finish_request(self, exchange):
        if not exchange:
            return
        request_id = exchange.get("provider_files_lease")
        with self._state_lock:
            authorization = self.requests.pop(request_id, None)
        if not authorization:
            return
        self._release_lease(request_id, authorization)

    def close(self):
        with self._state_lock:
            self._closed = True
            pending_ids = list(self.requests)
            authorization = self.authorization
        for request_id in pending_ids:
            self.finish_request({"provider_files_lease": request_id})
        if authorization:
            try:
                self._post("/close", {"session": self.session}, authorization,
                           timeout_s=self._effective_timeout(15))
            except Exception as error:
                logger.warning("DeepSeek image session close deferred: %s", type(error).__name__)
                if isinstance(error, TimeoutError):
                    self._bg_post("/close", {"session": self.session}, authorization, timeout_s=5.0)
