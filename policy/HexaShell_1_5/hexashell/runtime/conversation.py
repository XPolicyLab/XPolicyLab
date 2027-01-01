"""The conversation sent to the model, and its picture window.

Pictures travel as JPEG data URIs inside ``user`` messages (a ``tool`` message cannot carry
them), each after a short caption so the model knows what it is looking at.  The gateway takes
8-10 MB per request, so only a window of pictures stays in the conversation: the task card's
pictures are pinned; when the live ones pass ``images_max`` or their data URIs pass ``bytes_max``
(counted as sent: base64 is 4/3 of the JPEG), sample the unpinned pictures at equal intervals in order,
keeping the latest, down to ``images_low`` and 70% of ``bytes_max``.
Replace the others with placeholders.  Set ``images_max=0`` to disable both limits.  The newest message's
pictures, which no request has carried yet, stay together as the last entry of that order (unless they
alone would pass a limit), so that the model sees every picture it asked for at least once.

Claude's thinking blocks (kept in a reply's ``_blocks``) are bound to everything before them, and
the API refuses one sent back after an earlier message changed.  So when pictures are dropped, the
replies after the first changed message lose their thinking blocks; their text and tool calls stay.

When the conversation nears the model's context window it is compacted (runtime/compaction.py): the
first ``head`` messages (the system prompt and the task card with its pinned pictures) stay, and
:meth:`Conversation.replace` puts the rest in place.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from ..vision.overlay import jpeg

THINKING = ("thinking", "redacted_thinking")


def _jpeg(pixels: bytes, shape: tuple, quality: int) -> bytes:
    return jpeg(np.frombuffer(pixels, dtype=np.uint8).reshape(shape), quality)


def data_url(data: bytes) -> str:
    """JPEG bytes the way a request carries them."""
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def sampled(entries: list[list[int]], slots: int) -> list[int]:
    """The pictures of the last entry of each of ``slots`` equal parts of ``entries``."""
    return [n for i in range(1, slots + 1) for n in entries[(i * len(entries) - 1) // slots]]


@dataclass
class Picture:
    number: int
    caption: str
    data: bytes  # JPEG
    pinned: bool = False
    kind: str = "look"
    file: str | None = None  # where the record keeps it

    @property
    def url(self) -> str:
        return data_url(self.data)

    @property
    def wire_size(self) -> int:
        """len(self.url), without encoding it."""
        return 23 + 4 * ((len(self.data) + 2) // 3)


class Conversation:
    def __init__(self, system: str, *, images_max: int = 20, images_low: int = 10,
                 bytes_max: int = 10_000_000, quality: int = 90):
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self.images_max = images_max
        self.images_low = min(images_low, images_max)
        self.bytes_max = bytes_max
        self.quality = quality
        # Repeated looks can share the encoding, never the picture number or caption. Camera
        # arrays can be overwritten in place, so key on exact RGB bytes. Bound both caches per episode.
        self._jpeg = lru_cache(maxsize=4)(_jpeg)
        self._url = lru_cache(maxsize=20)(data_url)
        self.pictures: dict[int, Picture] = {}  # number -> picture (all, for the record)
        self._live: list[int] = []  # numbers of pictures still in the conversation, oldest first
        self._count = 0
        self.dropped = 0
        self.thinking_cleared = 0  # thinking blocks left out because pictures before them were dropped
        #: the leading messages a compaction keeps: the system prompt, and the task card once the episode set it
        self.head = 1
        self.compacted = 0  # pictures that left with a compaction

    # -- building ----------------------------------------------------------------------------------
    def picture(self, image: np.ndarray | bytes, caption: str, *, pinned: bool = False, kind: str = "look") -> Picture:
        """``image``: RGB, or a JPEG that goes in as it is."""
        self._count += 1
        data = (image if isinstance(image, bytes) else
                self._jpeg(np.asarray(image, dtype=np.uint8).tobytes(), image.shape, self.quality))
        pic = Picture(self._count, caption, data, pinned=pinned, kind=kind)
        self.pictures[pic.number] = pic
        return pic

    def user(self, text: str, pictures: list[Picture] = ()) -> None:
        if not pictures:
            self.messages.append({"role": "user", "content": text})
            return
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for pic in pictures:
            parts.append({"type": "text", "text": f"[picture {pic.number}: {pic.caption}]"})
            parts.append({"type": "image_url", "image_url": {"url": self._url(pic.data)}, "_picture": pic.number})
            self._live.append(pic.number)
        self.messages.append({"role": "user", "content": parts})

    def assistant(self, text: str, calls: list[dict[str, Any]], blocks: list[dict[str, Any]] | None = None,
                  reasoning: str | None = None) -> None:
        """``blocks``: the reply's content blocks from an Anthropic gateway (thinking with its signature,
        text, tool calls), sent back unchanged with every later request.  ``reasoning``: the reply's
        thinking from an OpenAI-compatible gateway, sent back as the message's ``reasoning``."""
        message: dict[str, Any] = {"role": "assistant", "content": text or ""}
        if reasoning:
            message["reasoning"] = reasoning
        if calls:
            message["tool_calls"] = calls
        if blocks is not None:
            message["_blocks"] = blocks
        self.messages.append(message)

    def tool(self, call_id: str, text: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})

    # -- the window --------------------------------------------------------------------------------
    def live_counts(self) -> tuple[int, int]:
        """(pictures, bytes of their data URIs) still in the conversation."""
        return len(self._live), sum(self.pictures[n].wire_size for n in self._live)

    def _newest(self) -> list[int]:
        """The pictures of the latest message that has any."""
        for message in reversed(self.messages):
            if isinstance(message.get("content"), list):
                return [p["_picture"] for p in message["content"] if "_picture" in p]
        return []

    def trim(self) -> list[int]:
        """Sample the live window in order and return the numbers replaced by placeholders."""
        if self.images_max == 0:
            return []
        count, size = self.live_counts()
        if count <= self.images_max and size <= self.bytes_max:
            return []
        candidates = [n for n in self._live if not self.pictures[n].pinned]
        pinned = count - len(candidates)

        def size_of(numbers) -> int:
            return sum(self.pictures[n].wire_size for n in numbers)

        fixed = size - size_of(candidates)
        # The newest message's pictures stay together, whatever that leaves for the ones before them; when
        # they alone would pass a limit, they are sampled one by one like the others.
        new = [n for n in self._newest() if n in candidates]
        whole = bool(new) and pinned + len(new) <= self.images_max and fixed + size_of(new) <= self.bytes_max
        if not whole:
            new = candidates[-1:]
        entries = [[n] for n in candidates if n not in new] + [new]
        # Take the last entry of each equal part of the live history. The latest observation
        # survives even with a single slot. If a byte limit binds, resample with fewer slots.
        slots = min(max(int(whole), self.images_low - pinned - len(new) + 1), len(entries))
        while slots > whole and fixed + size_of(sampled(entries, slots)) > int(0.7 * self.bytes_max):
            slots -= 1
        keep = set(sampled(entries, slots))
        drop = [n for n in candidates if n not in keep]
        if drop:
            gone = set(drop)
            self._live = [n for n in self._live if n not in gone]
            first = len(self.messages)  # the first message that changes
            for i, message in enumerate(self.messages):
                content = message.get("content")
                if isinstance(content, list) and any(p.get("_picture") in gone for p in content):
                    message["content"] = [self._placeholder(p) if p.get("_picture") in gone else p for p in content]
                    first = min(first, i)
            self.thinking_cleared += self._clear_thinking(after=first)
            self.dropped += len(drop)
        return drop

    def replace(self, messages: list[dict[str, Any]]) -> list[int]:
        """Put ``messages`` in place of the conversation (a compaction: the head, then a summary or the newest
        replies); the numbers of the pictures that left with it."""
        live = [p["_picture"] for m in messages if isinstance(m.get("content"), list)
                for p in m["content"] if "_picture" in p]
        kept = set(live)
        gone = [n for n in self._live if n not in kept]
        self.messages = list(messages)
        self._live = live
        self.compacted += len(gone)
        return gone

    def _clear_thinking(self, after: int) -> int:
        """Leave out the thinking blocks of the replies after message ``after``; how many there were."""
        cleared = 0
        for message in self.messages[after + 1:]:
            blocks = message.get("_blocks")
            if blocks:
                kept = [b for b in blocks if b.get("type") not in THINKING]
                cleared += len(blocks) - len(kept)
                message["_blocks"] = kept
        return cleared

    def _placeholder(self, part: dict[str, Any]) -> dict[str, Any]:
        pic = self.pictures[part["_picture"]]
        return {"type": "text", "text": f"[picture {pic.number} removed to keep the conversation small; "
                                        "call look() again for a current one]"}

    def wire(self) -> list[dict[str, Any]]:
        """The messages as the gateway takes them (without our bookkeeping keys)."""
        out = []
        for message in self.messages:
            content = message.get("content")
            if isinstance(content, list):
                message = dict(message)
                message["content"] = [{k: v for k, v in p.items() if not k.startswith("_")} for p in content]
            out.append(message)
        return out

    def for_record(self) -> list[dict[str, Any]]:
        """The messages with pictures replaced by references to their files."""
        out = []
        for message in self.messages:
            content = message.get("content")
            if isinstance(content, list):
                message = dict(message)
                parts = []
                for p in content:
                    if p.get("type") == "image_url":
                        pic = self.pictures[p["_picture"]]
                        parts.append({"type": "picture", "number": pic.number, "file": pic.file})
                    else:
                        parts.append({k: v for k, v in p.items() if not k.startswith("_")})
                message["content"] = parts
            out.append(message)
        return out
