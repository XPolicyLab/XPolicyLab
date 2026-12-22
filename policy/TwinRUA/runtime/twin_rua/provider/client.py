"""Upstream model calls, context preparation and bounded exchange retries."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from twin_rua.context import ContextManager, PreparedContext
from twin_rua.context.history import create_context_policy
from twin_rua.provider.contracts import (
    EncodedRequest,
    ModelProtocol,
    ModelResponse,
    ProviderAdapter,
    RequestValidatingAdapter,
    SessionAdapter,
)
from twin_rua.provider.protocols.responses import ResponsesProtocol
from twin_rua.provider.recording.exchanges import response_error_detail
from twin_rua.provider.registry import (
    build_provider_adapter,
    validate_provider_profile,
)
from twin_rua.provider.transport import ModelRequestCancelled, ModelTransport
from twin_rua.services.errors import HttpCallError
from twin_rua.services.http import HttpTransport
from twin_rua.telemetry.logging import get_logger

logger = get_logger("provider.client")


class ModelClient:
    """Request a model without starting an HTTP server or sharing role state."""

    def __init__(
        self,
        base_url: str,
        *,
        adapter: ProviderAdapter | None = None,
        protocol: ModelProtocol | None = None,
        context_manager: ContextManager | None = None,
        request_timeout_s: float = 600,
        max_retries: int = 0,
        retry_backoff_initial_s: float = 2,
        retry_http_errors: bool = True,
        retry_response_errors: bool = True,
        retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
        tracer=None,
        deadline_monotonic: float | None = None,
    ) -> None:
        if request_timeout_s <= 0 or max_retries < 0 or retry_backoff_initial_s < 0:
            raise ValueError("Invalid provider request timeout/retry budget")
        self._deadline_monotonic = None if deadline_monotonic is None else float(deadline_monotonic)
        self.base_url = base_url.rstrip("/")
        self.protocol = protocol or ResponsesProtocol()
        self.adapter = adapter or build_provider_adapter(
            f"passthrough.{self.protocol.name}", client_protocol=self.protocol.name
        )
        profile = validate_provider_profile(
            self.adapter.profile_name, client_protocol=self.protocol.name
        )
        if profile.upstream_protocol == "messages":
            from twin_rua.provider.protocols.messages import response_failure
        elif profile.upstream_protocol == "chat_completions":
            from twin_rua.provider.protocols.chat_completions import (
                response_failure,
            )
        else:
            from twin_rua.provider.protocols.responses import response_failure
        self._response_failure = response_failure
        self.context_manager = context_manager or ContextManager(
            create_context_policy("identity")
        )
        self._transport = HttpTransport(
            timeout_s=request_timeout_s, trust_env=True, tracer=tracer
        )
        self._model_transport = ModelTransport(timeout_s=request_timeout_s, tracer=tracer)
        self._cancelled = threading.Event()
        self._session = (
            self.adapter.open_session(self._transport, self.base_url)
            if isinstance(self.adapter, SessionAdapter)
            else None
        )
        self._max_retries = max_retries
        self._retry_backoff_initial_s = retry_backoff_initial_s
        self._retry_http_errors = retry_http_errors
        self._retry_response_errors = retry_response_errors
        self._retryable_exceptions = retryable_exceptions

    def _remaining_deadline_s(self) -> float | None:
        if self._deadline_monotonic is None:
            return None
        remaining = self._deadline_monotonic - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("Model request deadline exceeded")
        return remaining

    def prepare_request(
        self,
        request: dict[str, Any],
        *,
        preserve_history: bool = False,
    ) -> tuple[PreparedContext, EncodedRequest]:
        if self._cancelled.is_set():
            raise ModelRequestCancelled("Model request cancelled")
        self._remaining_deadline_s()
        self.protocol.validate_context(self.context_manager)
        if isinstance(self.adapter, RequestValidatingAdapter):
            self.adapter.validate_request(request)
        prepared = self.context_manager.prepare(
            request, preserve_history=preserve_history, wire_format=self.protocol.name
        )
        return prepared, self.adapter.encode_request(prepared.effective)

    def request(
        self,
        body: dict[str, Any],
        *,
        headers: dict[str, str],
        request_path: str | None = None,
        on_response: Callable[[ModelResponse], None] | None = None,
    ) -> ModelResponse:
        """Run one direct request with this role's context, adapter, and retry policy."""
        _, encoded = self.prepare_request(body)
        exchange: dict[str, Any] = {"provider_attempts": []}
        self.prepare_wire(encoded.body, headers, exchange)
        try:
            status, response_headers, response = self.send(
                target=self.adapter.target_url(
                    self.base_url, request_path or f"/{self.protocol.name}"
                ),
                request_bytes=_encode_json(encoded.body),
                headers=headers,
                exchange=exchange,
            )
        except HttpCallError as error:
            if on_response is not None:
                on_response(ModelResponse(error.status, {}, error.content,
                                          tuple(exchange["provider_attempts"])))
            raise
        # Observe original bytes before a codec can reject or transform the response.
        if on_response is not None:
            on_response(ModelResponse(status, response_headers, response,
                                      tuple(exchange["provider_attempts"])))
        if 200 <= status < 300 and not exchange.get("response_error"):
            response = self.adapter.decode_response(response, encoded.decode_state).body
        return ModelResponse(
            status, response_headers, response, tuple(exchange["provider_attempts"])
        )

    def prepare_wire(self, body: dict, headers: dict, exchange: dict) -> None:
        if self._cancelled.is_set():
            raise ModelRequestCancelled("Model request cancelled")
        self._remaining_deadline_s()
        if self._session is not None:
            self._session.prepare_request(body, headers, exchange)

    def send(
        self,
        *,
        target: str,
        request_bytes: bytes,
        headers: dict[str, str],
        exchange: dict[str, Any] | None = None,
    ) -> tuple[int, Any, bytes]:
        try:
            return self._send(
                target=target,
                request_bytes=request_bytes,
                headers=headers,
                exchange=exchange,
            )
        finally:
            if self._session is not None:
                self._session.finish_request(exchange)

    def _send(
        self,
        *,
        target: str,
        request_bytes: bytes,
        headers: dict[str, str],
        exchange: dict[str, Any] | None = None,
    ) -> tuple[int, Any, bytes]:
        """Retry one fixed body only before any bytes reach its consumer."""
        attempts = exchange["provider_attempts"] if exchange is not None else []
        for attempt in range(self._max_retries + 1):
            if self._cancelled.is_set():
                raise ModelRequestCancelled("Model request cancelled")
            remaining_s = self._remaining_deadline_s()
            started_at = time.monotonic()
            deadline_timer = None
            deadline_fired = threading.Event()
            if remaining_s is not None:
                def _on_deadline() -> None:
                    deadline_fired.set()
                    self.cancel()

                deadline_timer = threading.Timer(remaining_s, _on_deadline)
                deadline_timer.start()
            try:
                options = {} if self._retry_http_errors else {"raise_http_errors": True}
                status, response_headers, body = _send_provider_request(
                    self._model_transport,
                    target,
                    request_bytes=request_bytes,
                    headers=_headers_for_attempt(headers, attempt),
                    **options,
                )
            except Exception as exc:
                cancelled_response = exc.response if isinstance(exc, ModelRequestCancelled) else None
                attempts.append(
                    {
                        "attempt": attempt + 1, "request_bytes": len(request_bytes),
                        "status": cancelled_response.status_code if cancelled_response is not None else None,
                        "elapsed_s": round(time.monotonic() - started_at, 3),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if deadline_fired.is_set() and isinstance(exc, ModelRequestCancelled):
                    raise TimeoutError("Model request deadline exceeded") from exc
                if (
                    self._cancelled.is_set()
                    or isinstance(exc, ModelRequestCancelled)
                    or attempt >= self._max_retries
                    or isinstance(exc, HttpCallError)
                    and not self._retry_http_errors
                    or not isinstance(exc, self._retryable_exceptions)
                ):
                    raise
                self._wait_before_retry(attempt, "transport error")
                continue
            finally:
                if deadline_timer is not None:
                    deadline_timer.cancel()
            record = {
                "attempt": attempt + 1, "request_bytes": len(request_bytes),
                "status": status,
                "elapsed_s": round(time.monotonic() - started_at, 3),
            }
            if request_id := _header_value(response_headers, "x-request-id"):
                record["request_id"] = request_id
            failure = (
                self._response_failure(body)
                if self._retry_response_errors
                and exchange is not None
                and 200 <= status < 300
                else None
            )
            if failure:
                record["response_error"] = failure
                record["error"] = f"{failure['code']}: {failure['message']}"
            elif not 200 <= status < 300:
                if detail := response_error_detail(body, max_chars=500):
                    record["error"] = detail
            attempts.append(record)
            if deadline_fired.is_set():
                raise TimeoutError("Model request deadline exceeded")
            if self._cancelled.is_set():
                raise ModelRequestCancelled("Model request cancelled")
            succeeded = 200 <= status < 300 and failure is None
            if succeeded or attempt >= self._max_retries:
                if failure and exchange is not None:
                    exchange["response_error"] = failure
                    exchange["error"] = record["error"]
                if attempt:
                    logger.info(
                        "Provider request %s after %d retries",
                        "completed" if succeeded else "failed",
                        attempt,
                    )
                return status, response_headers, body
            self._wait_before_retry(
                attempt, failure["code"] if failure else f"HTTP {status}"
            )
        raise RuntimeError("provider retry loop ended unexpectedly")

    def cancel(self) -> None:
        """Cancel model I/O and retry waits; adapter preparation still drains."""
        self._cancelled.set()
        self._model_transport.cancel()

    def close(self) -> None:
        self.cancel()
        # Retain adapter resources if model shutdown fails, so cleanup can be
        # retried without racing an unfinished request's finish_request callback.
        self._model_transport.close()
        try:
            if self._session is not None:
                self._session.close()
        finally:
            self._transport.close()

    def _wait_before_retry(self, attempt: int, reason: str) -> None:
        delay_s = self._retry_backoff_initial_s * (2**attempt)
        remaining = self._remaining_deadline_s()
        if remaining is not None:
            delay_s = min(delay_s, remaining)
        logger.warning(
            "Provider request failed (%s); retry %d/%d in %.1fs",
            reason,
            attempt + 1,
            self._max_retries,
            delay_s,
        )
        if self._cancelled.wait(delay_s):
            raise ModelRequestCancelled("Model request cancelled")


def _encode_json(value: dict[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _send_provider_request(
    transport: ModelTransport,
    target: str,
    *,
    request_bytes: bytes,
    headers: dict[str, str],
    raise_http_errors: bool = False,
) -> tuple[int, Any, bytes]:
    # HTTPX consumes the complete response and rejects truncated Content-Length bodies.
    response = transport.request(
        "POST",
        target,
        content=request_bytes,
        headers=headers,
        check=raise_http_errors,
    )
    # Keep original casing for persisted provider headers and diagnostics.
    return (
        response.status_code,
        {
            key.decode("latin-1"): value.decode("latin-1")
            for key, value in response.headers.raw
        },
        response.content,
    )


def _headers_for_attempt(headers: dict[str, str], attempt: int) -> dict[str, str]:
    if attempt == 0:
        return headers
    return {
        key: value
        for key, value in headers.items()
        if key.lower() != "x-client-request-id"
    }


def _header_value(headers: Any, name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name:
            return str(value)
    return None
