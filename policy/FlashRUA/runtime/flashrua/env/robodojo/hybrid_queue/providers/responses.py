"""Genuine incremental SSE streaming client for OpenAI Responses API (/v1/responses).

Supports frontier multimodal models such as GPT-6.3-Astra, GPT-6.2-Astra, and GPT-5.4.
Streams `response.output_text.delta` events incrementally, tracks exact monotonic
StreamTiming, bypasses proxy env vars when `bypass_proxy=True`, and closes the HTTP
stream immediately on mid-flight epoch cancellation (`aclose()`).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import httpx

from ..types import Frame
from .base import Message, StreamTiming


def _load_api_key(api_key: str | None, key_file: str | None) -> str:
    if api_key:
        return api_key.strip()
    env_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LA_API_KEY") or ""
    if env_key.strip():
        return env_key.strip()
    if key_file and Path(key_file).is_file():
        return Path(key_file).read_text(encoding="utf-8").strip()
    return ""


def _normalize_responses_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    if u.endswith("/responses"):
        return u
    if u.endswith("/v1"):
        return f"{u}/responses"
    return f"{u}/v1/responses"


def _build_responses_input(messages: list[Message], images: Sequence[Frame]) -> tuple[str, list[dict[str, Any]]]:
    instructions_parts: list[str] = []
    items: list[dict[str, Any]] = []
    non_sys = [m for m in messages if m.role != "system"]
    for m in messages:
        if m.role == "system":
            instructions_parts.append(m.content)
    has_msg_images = any(bool(m.images) for m in non_sys)
    last_user_idx = max((i for i, m in enumerate(non_sys) if m.role == "user"), default=-1)
    for i, m in enumerate(non_sys):
        if m.role == "assistant":
            items.append({"role": "assistant", "content": [{"type": "output_text", "text": m.content}]})
        elif m.images:
            content: list[dict[str, Any]] = [{"type": "input_text", "text": m.content}]
            for png in m.images:
                b64 = base64.b64encode(png).decode("ascii")
                content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
            items.append({"role": m.role, "content": content})
        elif (not has_msg_images) and i == last_user_idx and images:
            content = [{"type": "input_text", "text": m.content}]
            for frame in images:
                av_b64 = base64.b64encode(frame.agentview_png).decode("ascii")
                content.append({"type": "input_image", "image_url": f"data:image/png;base64,{av_b64}"})
                if frame.wrist_png:
                    wr_b64 = base64.b64encode(frame.wrist_png).decode("ascii")
                    content.append({"type": "input_image", "image_url": f"data:image/png;base64,{wr_b64}"})
                for extra_png in frame.extra_pngs:
                    ex_b64 = base64.b64encode(extra_png).decode("ascii")
                    content.append({"type": "input_image", "image_url": f"data:image/png;base64,{ex_b64}"})
            items.append({"role": m.role, "content": content})
        else:
            items.append({"role": m.role, "content": [{"type": "input_text", "text": m.content}]})
    return "\n\n".join(instructions_parts), items


class ResponsesStreamProvider:
    """Async incremental SSE provider for OpenAI Responses API models (e.g. gpt-6.3-astra)."""

    def __init__(
        self,
        *,
        model: str = "gpt-6.3-astra",
        base_url: str | None = None,
        api_key: str | None = None,
        key_file: str | None = None,
        thinking_mode: str = "low",  # "off" -> mapped to "low" if model requires it
        timeout_s: float = 90.0,
        bypass_proxy: bool = True,
        user_agent: str = "FlashRUA/1.0",
    ) -> None:
        resolved_url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.model = model
        self.url = _normalize_responses_url(resolved_url)
        self.api_key = _load_api_key(api_key, key_file or os.environ.get("OPENAI_API_KEY_FILE"))
        self.thinking_mode = thinking_mode
        self.timeout_s = timeout_s
        self.bypass_proxy = bypass_proxy
        self.user_agent = user_agent
        self.name = f"responses:{model}:{thinking_mode}"
        self.timing = StreamTiming()

    def build_payload(
        self,
        messages: list[Message],
        images: Sequence[Frame],
        max_tokens: int,
        thinking_mode: str | None = None,
    ) -> dict[str, Any]:
        instructions, items = _build_responses_input(messages, images)
        mode = (thinking_mode or self.thinking_mode or "low").lower()
        # GPT-6.3-Astra supports low/medium/high/xhigh/max (not none/off)
        effort = mode if mode in ("low", "medium", "high", "xhigh", "max") else "low"
        payload: dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": items,
            "max_output_tokens": max(256, int(max_tokens)),
            "stream": True,
            "reasoning": {"effort": effort},
        }
        return payload

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        max_tokens: int = 512,
        thinking_mode: str | None = None,
    ) -> AsyncIterator[str]:
        timing = StreamTiming(request_start=time.monotonic())
        self.timing = timing
        payload = self.build_payload(messages, images, max_tokens, thinking_mode=thinking_mode)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
        }
        timeout = httpx.Timeout(
            connect=15.0,
            read=min(120.0, max(30.0, float(self.timeout_s))),
            write=30.0,
            pool=15.0,
        )
        client = httpx.AsyncClient(trust_env=not self.bypass_proxy, timeout=timeout)
        retryable_codes = (408, 429, 500, 502, 503, 504, 520, 522, 524)
        max_attempts = 10
        try:
            for attempt in range(max_attempts):
                yielded_any = False
                try:
                    async with client.stream("POST", self.url, headers=headers, json=payload) as resp:
                        timing.headers_at = time.monotonic()
                        if resp.status_code != 200:
                            body = (await resp.aread()).decode("utf-8", "ignore")[:300]
                            if resp.status_code in retryable_codes and attempt + 1 < max_attempts:
                                delay = min(45.0, 2.0 * (2 ** min(attempt, 5))) * random.uniform(0.8, 1.2)
                                await client.aclose()
                                client = httpx.AsyncClient(trust_env=not self.bypass_proxy, timeout=timeout)
                                await asyncio.sleep(delay)
                                continue
                            raise RuntimeError(f"Responses API HTTP {resp.status_code}: {body}")
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if not data or data == "[DONE]":
                                continue
                            try:
                                ev = json.loads(data)
                            except json.JSONDecodeError:
                                continue
                            et = ev.get("type", "")
                            if et in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                                d = ev.get("delta", "")
                                if d:
                                    if timing.first_reasoning_at is None:
                                        timing.first_reasoning_at = time.monotonic()
                                    timing.reasoning_chars += len(d)
                            elif et == "response.output_text.delta":
                                d = ev.get("delta", "")
                                if d:
                                    if timing.first_content_at is None:
                                        timing.first_content_at = time.monotonic()
                                    timing.content_chars += len(d)
                                    timing.chunks += 1
                                    yielded_any = True
                                    yield d
                            elif et in ("response.completed", "response.failed"):
                                break
                    break
                except (httpx.TransportError, httpx.TimeoutException, OSError):
                    if yielded_any or attempt + 1 >= max_attempts:
                        raise
                    delay = min(45.0, 2.0 * (2 ** min(attempt, 5))) * random.uniform(0.8, 1.2)
                    await client.aclose()
                    client = httpx.AsyncClient(trust_env=not self.bypass_proxy, timeout=timeout)
                    await asyncio.sleep(delay)
        except asyncio.CancelledError:
            timing.cancelled = True
            raise
        finally:
            timing.done_at = time.monotonic()
            await client.aclose()
