"""Async streaming VLM provider contract."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from ..types import Frame


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str
    images: tuple[bytes, ...] = ()


@dataclass
class StreamTiming:
    request_start: float | None = None
    headers_at: float | None = None
    first_token_at: float | None = None
    first_content_at: float | None = None
    done_at: float | None = None
    reasoning_chars: int = 0
    content_chars: int = 0
    chunks: int = 0
    cancelled: bool = False


class Provider(Protocol):
    name: str
    timing: StreamTiming

    def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        max_tokens: int = 512,
        thinking_mode: str | None = None,
    ) -> AsyncIterator[str]: ...
