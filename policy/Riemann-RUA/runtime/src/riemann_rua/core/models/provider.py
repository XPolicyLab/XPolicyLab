# SPDX-License-Identifier: Apache-2.0
"""Provider selection with OpenAI/Anthropic request and streaming protocols.

Provides SSE reconstruction, signed thinking block handling, durable decoded
response-body evidence, and strict wall-time deadline enforcement.
"""
import hashlib
import os
from pathlib import Path
import time

import httpx

from riemann_rua.core.agent.image_projection import deduplicate_image_messages
from riemann_rua.core.files import save_bytes, save_json
from riemann_rua.core.models.client import ModelClient

from riemann_rua.core.models.protocol import AnthropicGateway
from riemann_rua.core.models.protocol import Gateway
from riemann_rua.core.models.protocol import GatewayError
from riemann_rua.core.models.protocol import _whole
from riemann_rua.core.models.protocol import _lines
from riemann_rua.core.models.protocol import _sse_data


class AuditedProvider:
    """Shared auditing for explicit provider classes; never buffers before parsing."""
    def __init__(self, *args, artifacts, model_config=None, **kwargs):
        self.artifacts = Path(artifacts)
        self.model_config = dict(model_config or {})
        self.number = 0
        self._actor_deadline = None
        retries = self.model_config.get("retries", kwargs.get("retries", 10))
        if type(retries) is not int or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        kwargs["retries"] = retries
        if "stream" in self.model_config:
            kwargs["stream"] = bool(self.model_config["stream"])
        super().__init__(*args, **kwargs)

    def ask(self, messages, tools, *, deadline, stop=lambda: False):
        self._actor_deadline = deadline
        try:
            return super().ask(messages, tools, deadline=deadline, stop=stop)
        finally:
            self._actor_deadline = None

    def _post(self, payload, timeout_s):
        self.number += 1
        folder = self.artifacts/"model"/f"attempt-{self.number:06d}"
        save_bytes(folder/"request.raw.json", payload)
        started = time.monotonic()
        deadline = self._actor_deadline
        if deadline is not None:
            timeout_s = min(timeout_s, max(0., deadline-started))
        if timeout_s <= 0:
            save_json(folder/"request-not-sent.json", {"request_sent": False, "retry": False,
                      "classification": "actor_wall_time_limit"})
            raise GatewayError("Actor deadline expired before request", "time")
        chunks = []
        complete = False
        status = None
        content_type = None
        raw_file = None
        try:
            with self._http.stream("POST", self.url, content=payload, timeout=timeout_s) as response:
                status = response.status_code
                content_type = response.headers.get("content-type", "")
                # request.raw.json is durable before sending. Tee chunks into
                # the archive while parsing; fsync the full response before a
                # usable reply can leave this method (no per-token PFS fsync).
                raw_file = (folder/"response.body.raw").open("xb")
                def observed_chunks():
                    nonlocal complete
                    for chunk in response.iter_bytes():
                        raw_file.write(chunk)
                        chunks.append(chunk)
                        if deadline is not None and time.monotonic() >= deadline:
                            raise GatewayError("Actor deadline expired while reading model stream", "time")
                        if time.monotonic()-started > timeout_s:
                            raise GatewayError("Model stream exceeded the request timeout", "failing")
                        yield chunk
                    complete = True
                if self.stream and status == 200 and "event-stream" in content_type:
                    parts = self.pieces()
                    done = False
                    problem = None
                    for data in _sse_data(_lines(observed_chunks())):
                        if done:
                            continue
                        if data == "[DONE]":
                            done = True
                            continue
                        if parts.first_s is None:
                            parts.first_s = time.monotonic()-started
                        failed = parts.add(data)
                        if failed:
                            problem = failed
                            # Preserve all bytes, including a provider's tail,
                            # before reporting the protocol error to the loop.
                            done = True
                    parsed = problem or parts.answer()
                else:
                    data = b"".join(observed_chunks())
                    parsed = _whole(httpx.Response(status, content=data, headers=response.headers))
            raw_file.flush()
            os.fsync(raw_file.fileno())
            raw_file.close()
            raw_file = None
            raw = b"".join(chunks)
            save_json(folder/"http.json", {"status": status, "content_type": content_type,
                "request_sha256": hashlib.sha256(payload).hexdigest(),
                "response_sha256": hashlib.sha256(raw).hexdigest(), "response_bytes": len(raw),
                "response_complete": complete, "body_content_decoded": True,
                "seconds": time.monotonic()-started})
            save_json(folder/"response.normalized.json", {"status": parsed[0], "data": parsed[1], "problem": parsed[2]})
            return parsed
        except (httpx.HTTPError, GatewayError) as error:
            actor_expired = deadline is not None and time.monotonic() >= deadline
            save_json(folder/"transport-error.json", {"type": type(error).__name__, "message": str(error),
                "seconds": time.monotonic()-started, "response_bytes": sum(map(len, chunks)),
                "response_complete": complete, "response_unknown": not complete,
                "retry": False, "classification": "actor_wall_time_limit" if actor_expired else "infrastructure_transport"})
            if isinstance(error, GatewayError):
                raise
            if not actor_expired:
                return 0, None, f"{type(error).__name__}: {error}"
            raise GatewayError("Model transport failed; response may be partial and will not be replayed",
                               "time") from error
        finally:
            if raw_file is not None:
                raw_file.flush()
                os.fsync(raw_file.fileno())
                raw_file.close()


class AuditedOpenAI(AuditedProvider, Gateway):
    """OpenAI SSE protocol and its reasoning/tool chunks, with durable evidence."""
    def body(self, messages, tools):
        body = super().body(messages, tools)
        body.update(self.model_config.get("extra_body", {}))
        body.pop("deduplicate_images", None)
        if self.model_config.get("deduplicate_images", False):
            body["messages"], _ = deduplicate_image_messages(body["messages"])
        body["stream"] = self.stream
        if "temperature" in self.model_config:
            body["temperature"] = self.model_config["temperature"]
        if tools and "tool_choice" in self.model_config:
            body["tool_choice"] = self.model_config["tool_choice"]
        return body

    def settings(self):
        settings = super().settings()
        if self.model_config.get("deduplicate_images", False):
            settings["deduplicate_images"] = True
        return settings


class AuditedAnthropic(AuditedProvider, AnthropicGateway):
    """Anthropic Messages SSE; signed blocks remain in raw_message['_blocks']."""


def create_model(settings, artifacts, model_config, *, model_factory=ModelClient, log=None):
    """Select one explicit provider; a script gateway is owned by the harness."""
    if settings.api not in {"openai", "anthropic"}:
        raise ValueError(f"Unsupported model API {settings.api!r}; use openai or anthropic")
    if settings.api == "anthropic" and not settings.stream:
        raise ValueError("AnthropicGateway streams its replies (stream=True)")
    deduplicate_images = (model_config or {}).get("deduplicate_images", False)
    if type(deduplicate_images) is not bool:
        raise ValueError("deduplicate_images must be a boolean")
    if deduplicate_images and settings.api != "openai":
        raise ValueError("deduplicate_images requires an OpenAI-compatible model API")
    common = {"reasoning_effort": settings.reasoning_effort,
              "max_tokens": settings.max_tokens, "request_timeout_s": settings.request_timeout_s,
              "stream": settings.stream, "ca_file": settings.ca_file or None, "log": log}
    args = (settings.api_base, settings.api_key(), settings.model)
    evidence = {"artifacts": artifacts, "model_config": model_config}
    if model_factory is not ModelClient:
        return model_factory(*args, **common, **evidence)
    if settings.api == "openai":
        cls = AuditedOpenAI if settings.stream else model_factory
        return cls(*args, **common, **evidence)
    if settings.api == "anthropic":
        # The mature Messages implementation requires streaming. Preserve that
        # explicit contract instead of silently downgrading or discarding blocks.
        return AuditedAnthropic(*args, display=settings.thinking_display, **common, **evidence)
    raise ValueError(f"Unsupported model API {settings.api!r}; use openai or anthropic")
