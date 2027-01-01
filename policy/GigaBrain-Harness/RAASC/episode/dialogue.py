"""Message history for the model, including the sliding window of pictures.

Each picture is encoded as a JPEG data URI inside a ``user`` message and preceded by a one-line caption; pictures from the task
card are pinned.  Once the live pictures exceed ``images_max``, or their data URIs exceed ``bytes_max``, unpinned ones are swapped
for placeholders, oldest first, until usage is down to half of each limit.  Swapping alters an early message and so invalidates the
prompt cache from that point on, which is why it is meant to happen rarely.  A placeholder carries the picture's number, which
``recall_pictures`` accepts to show it again.  Thinking blocks from Anthropic replies (``_blocks``) are only valid together with the
exact history before them; after an earlier message is altered they are removed from the later replies.
"""

from __future__ import annotations

import base64
import itertools
import operator
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..sight.drawing import as_jpeg

THINKING = ("thinking", "redacted_thinking")
_PINNED = operator.attrgetter("pinned")
_URI = "data:image/jpeg;base64,"
_LEFT_OUT = ("[picture {0} ({1}) left out: a request may carry only so many pictures; recall_pictures with numbers [{0}] shows it "
             "again]")  #: what stands in for a dropped picture: its number and caption
KEPT_SHARE = 0.5  #: the share of the picture limits left after pictures were dropped


@dataclass
class Picture:
    number: int
    caption: str
    data: bytes  #: JPEG
    pinned: bool = False
    kind: str = "look"
    file: str | None = None  #: where the record keeps it

    @property
    def url(self) -> str:
        return f"{_URI}{base64.b64encode(self.data).decode('ascii')}"

    @property
    def wire_size(self) -> int:
        """Length of ``url``."""
        sizes = [len(_URI)]  # the url's parts: the prefix, then the data in base64 (the last group of three bytes padded)
        sizes.append(4 * ((len(self.data) + 2) // 3))
        return sum(sizes)

    def parts(self) -> list[dict[str, Any]]:
        return [{"type": "text", "text": f"[picture {self.number}: {self.caption}]"},
                {"type": "image_url", "image_url": {"url": self.url}, "_picture": self.number}]

    def placeholder(self) -> dict[str, Any]:
        return dict(type="text", text=_LEFT_OUT.format(self.number, self.caption))


def _unmarked(part: dict[str, Any]) -> dict[str, Any]:
    """Without our own keys."""
    kept = dict(part)
    for key in [key for key in kept if key.startswith("_")]:
        del kept[key]
    return kept


def _converted(message: dict[str, Any], convert) -> dict[str, Any]:
    if not isinstance(message.get("content"), list):
        return message
    return {**message, "content": [convert(part) for part in message["content"]]}


def _drop_thinking(message: dict[str, Any]) -> int:
    """Remove thinking-type entries from message["_blocks"] in place; returns the number removed."""
    blocks = message["_blocks"]
    message["_blocks"] = [block for block in blocks if block.get("type") not in THINKING]
    return len(blocks) - len(message["_blocks"])


class Dialogue:
    dropped = 0  #: pictures swapped for placeholders so far
    thinking_cleared = 0  #: thinking blocks left out because pictures before them were dropped

    def __init__(self, system: str, *, images_max: int, bytes_max: int, quality: int):
        self.images_max, self.bytes_max, self.quality = images_max, bytes_max, quality
        #: every picture by number, and the numbers of those still in the conversation (oldest first)
        self.pictures, self._live = {}, []
        self.messages = [dict(role="system", content=system)]

    @property
    def system(self) -> str:
        return self.messages[0]["content"]

    # -- building ----------------------------------------------------------------------------------
    def picture(self, image: np.ndarray, caption: str, *, pinned: bool = False, kind: str = "look") -> Picture:
        jpeg = as_jpeg(image, self.quality)
        number = len(self.pictures) + 1
        self.pictures[number] = Picture(number=number, caption=caption, data=jpeg, pinned=pinned, kind=kind)
        return self.pictures[number]

    def user(self, text: str, pictures: list[Picture] = ()) -> None:
        content = [{"type": "text", "text": text}, *self._shown(pictures)] if pictures else text
        self.messages.append({"role": "user", "content": content})

    def _shown(self, pictures):
        """Each picture's parts; it counts as live once its parts are out."""
        for picture in pictures:
            yield from picture.parts()
            self._live.append(picture.number)

    def assistant(self, text: str, calls: list[dict[str, Any]], blocks: list[dict[str, Any]] | None = None,
                  reasoning: str | None = None) -> None:
        """Append a model reply.  ``blocks`` holds the content blocks returned by an Anthropic gateway and ``reasoning`` the
        reasoning text of an OpenAI-compatible one; whichever is given is resent on every subsequent request."""
        given = dict(reasoning=reasoning or None, tool_calls=calls or None, _blocks=blocks)
        kept = {key: value for key, value in given.items() if value is not None}
        self.messages.append(dict(role="assistant", content=text or "", **kept))

    def tool(self, call_id: str, text: str) -> None:
        self.messages.append(dict(role="tool", tool_call_id=call_id, content=text))

    # -- the window --------------------------------------------------------------------------------
    def live_counts(self) -> tuple[int, int]:
        """Number of live pictures and the total length of their data URIs."""
        live = [self.pictures[number] for number in self._live]
        return len(live), sum(picture.wire_size for picture in live)

    def pinned_count(self) -> int:
        return sum(map(_PINNED, self.pictures.values()))

    def trim(self) -> list[int]:
        """When the window is over a limit, drop the oldest unpinned pictures until KEPT_SHARE of both limits is left - those of the
        newest message, not sent yet, only until the limits hold; their numbers."""
        count, size = self.live_counts()
        gone: list[int] = []
        if count <= self.images_max and size <= self.bytes_max:
            return gone
        newest = self.messages[-1]["content"]
        unsent = {part.get("_picture") for part in newest} if isinstance(newest, list) else set()
        for picture in (self.pictures[number] for number in self._live):
            share = 1.0 if picture.number in unsent else KEPT_SHARE
            if count <= share * self.images_max and size <= share * self.bytes_max:
                break
            if not picture.pinned:
                gone.append(picture.number)
                count, size = count - 1, size - picture.wire_size
        if gone:
            self._live = [number for number in self._live if number not in gone]
            self.thinking_cleared += self._clear_thinking(self._replace(set(gone)))
            self.dropped += len(gone)
        return gone

    def recall(self, number: int) -> Picture | None:
        """The picture with this number if it was dropped from the window, so it can be shown again (it then counts as live);
        otherwise None."""
        dropped = self.pictures.keys() - self._live
        return self.pictures[number] if number in dropped else None

    def _replace(self, gone: set[int]) -> int:
        """Put placeholders for these pictures; the first message that changed."""
        first = len(self.messages)
        for index, message in enumerate(self.messages):
            content = message.get("content")
            if isinstance(content, list) and any(part.get("_picture") in gone for part in content):
                message["content"] = [self.pictures[part["_picture"]].placeholder() if part.get("_picture") in gone else part
                                      for part in content]
                first = min(first, index)
        return first

    def _clear_thinking(self, after: int) -> int:
        """Strip thinking and redacted-thinking blocks from every message after index ``after``; returns how many were removed."""
        return sum(_drop_thinking(message) for message in self.messages[after + 1:] if message.get("_blocks"))

    # -- out ---------------------------------------------------------------------------------------
    def _with_parts(self, convert) -> list[dict[str, Any]]:
        """Every message; those with a list of parts as a copy whose parts went through ``convert``."""
        return [_converted(message, convert) for message in self.messages]

    def wire(self) -> list[dict[str, Any]]:
        """The history in request form: content parts lose their ``_``-prefixed bookkeeping keys."""
        return list(map(_converted, self.messages, itertools.repeat(_unmarked)))

    def for_record(self) -> list[dict[str, Any]]:
        """The history for transcript.json: each image part becomes a reference to the picture's number and saved file."""
        def filed(part):
            if part.get("type") != "image_url":
                return _unmarked(part)
            return {"type": "picture", "number": part["_picture"], "file": self.pictures[part["_picture"]].file}
        return self._with_parts(filed)
