"""Direct OpenAI Responses API streaming client with prompt_cache_key, retries, and boundary audit."""
from __future__ import annotations

import os
import random
import time
from typing import Any
from uuid import uuid4

from .boundary import require_public
from .config import defaults

_RETRYABLE_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504})


class ModelIdentityError(RuntimeError):
    """The provider did not confirm the configured model in strict mode."""


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (ModelIdentityError, ValueError, TypeError)):
        return False
    status = getattr(exc, "status_code", None)
    if status is not None:
        code = int(status)
        return code in _RETRYABLE_STATUSES or (500 <= code < 600)
    cls_name = type(exc).__name__
    if cls_name in (
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "RemoteProtocolError",
        "ReadError",
        "ReadTimeout",
        "ConnectTimeout",
        "TimeoutError",
        "ConnectionError",
        "OSError",
    ):
        return True
    msg = str(exc).lower()
    if "invalid_prompt" in msg or "invalid_request_error" in msg:
        return False
    return any(
        token in msg
        for token in (
            "rate_limit",
            "429",
            "overloaded",
            "service_unavailable",
            "temporarily unavailable",
            "timed out",
            "timeout",
            "connection reset",
            "broken pipe",
            "incomplete chunked read",
            "non-completed status",
            "502",
            "503",
            "504",
            "520",
            "521",
            "522",
            "523",
            "524",
            "expected to have received",
            "keepalive",
            "didn't receive a",
            "stream ended without",
            "stream error event",
        )
    )


class DirectResponsesClient:
    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        cache_key: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
        max_retries: int | None = None,
        client: Any = None,
    ):
        cfg = defaults()
        self.model = model or cfg["model"]
        self.reasoning_effort = reasoning_effort or cfg["reasoning_effort"]
        self.cache_key = cache_key or f"galbot-rua-{uuid4().hex[:12]}"
        self.timeout_s = float(
            timeout_s if timeout_s is not None else os.environ.get("GALBOT_REQUEST_TIMEOUT_S", "300")
        )
        self.max_retries = max(
            1,
            int(max_retries if max_retries is not None else os.environ.get("GALBOT_API_MAX_RETRIES", "8")),
        )
        self.last_response_model: str | None = None
        self.last_response_id: str | None = None
        self.unidentified_responses = 0
        self.model_drift_detected: bool = False
        self.observed_response_models: list[str] = []
        if client is not None:
            self.client = client
        else:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=api_key or os.environ["OPENAI_API_KEY"],
                base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
                timeout=self.timeout_s,
                max_retries=0,
            )

    def _request_once(self, kwargs: dict[str, Any]) -> Any:
        responses_api = self.client.responses
        if hasattr(responses_api, "create"):
            try:
                resp_or_stream = responses_api.create(**kwargs, stream=True)
            except TypeError:
                return responses_api.create(**kwargs)
            if hasattr(resp_or_stream, "output"):
                return resp_or_stream
            final: Any = None
            try:
                for ev in resp_or_stream:
                    ev_type = getattr(ev, "type", None)
                    if ev_type is None and isinstance(ev, dict):
                        ev_type = ev.get("type")
                    if ev_type in ("response.completed", "response.incomplete", "response.failed"):
                        final = getattr(ev, "response", None)
                        if final is None and isinstance(ev, dict):
                            final = ev.get("response")
                    elif ev_type == "error":
                        raise RuntimeError(f"Responses API stream error event: {ev}")
            finally:
                close_fn = getattr(resp_or_stream, "close", None)
                if callable(close_fn):
                    close_fn()
            if final is None:
                raise RuntimeError("Responses API stream ended without response.completed event")
            return final
        if hasattr(responses_api, "stream"):
            with responses_api.stream(**kwargs) as stream:
                return stream.get_final_response()
        raise AttributeError("OpenAI client responses API has neither create nor stream")

    def decide(
        self,
        *,
        instructions: str,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        prompt_cache_key: str | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        require_public(instructions)
        require_public(tools)
        require_public(history)
        effort = reasoning_effort or self.reasoning_effort
        kwargs: dict[str, Any] = {
            "model": self.model,
            "reasoning": {"effort": effort},
            "instructions": instructions,
            "input": history,
            "tools": tools,
            "parallel_tool_calls": False,
            "store": False,
            "prompt_cache_key": prompt_cache_key or self.cache_key,
            "include": ["reasoning.encrypted_content"],
        }

        response: Any = None
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._request_once(kwargs)
                if getattr(response, "status", None) != "completed":
                    raise RuntimeError(
                        f"Responses API returned non-completed status: {getattr(response, 'status', None)}"
                    )
                break
            except Exception as exc:
                last_err = exc
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                delay = min(2.0 * (1.6 ** (attempt - 1)) + random.uniform(0.25, 1.5), 25.0)
                time.sleep(delay)

        if response is None:
            raise last_err if last_err is not None else RuntimeError("Responses API request failed")

        self.last_response_id = getattr(response, "id", None)
        actual = getattr(response, "model", None) or None
        self.last_response_model = actual
        if actual is None:
            self.unidentified_responses += 1
        elif actual not in self.observed_response_models:
            self.observed_response_models.append(actual)
        self.model_drift_detected = len(self.observed_response_models) > 1
        if os.environ.get("GALBOT_STRICT_MODEL_MATCH", "").lower() in ("1", "true", "yes"):
            if not actual or (actual != self.model and not actual.startswith(self.model + "-")):
                raise ModelIdentityError(f"Expected model {self.model!r}, received {actual!r}")
            if self.model_drift_detected:
                raise ModelIdentityError("Response model changed during this episode")
        output = [
            item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else dict(item)
            for item in response.output
        ]
        usage_obj = getattr(response, "usage", None)
        usage = (
            usage_obj.model_dump() if hasattr(usage_obj, "model_dump") else (dict(usage_obj) if usage_obj else None)
        )
        return output, usage
