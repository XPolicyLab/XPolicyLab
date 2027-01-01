"""Server-sent events, and a streamed chat-completions answer put back together."""

from __future__ import annotations

import itertools
import json
from typing import Any, Iterable, Iterator

#: an attempt's outcome: HTTP status (0: no usable answer), the answer as a non-streaming request returns it, what went wrong
Outcome = tuple[int, Any, "str | None"]


def lines_of(chunks: Iterable[bytes]) -> Iterator[str]:
    """Decode a byte stream into text lines, cutting only at newline bytes so that other line separators in the text survive."""
    def text(line: bytes) -> str:
        return line.removesuffix(b"\r").decode("utf-8", "replace")

    rest = b""
    for chunk in chunks:
        *whole, rest = (rest + chunk).split(b"\n")
        yield from map(text, whole)
    if rest:
        yield text(rest)


def events_of(lines: Iterable[str]) -> Iterator[str]:
    """Group ``data:`` lines into one string per server-sent event; lines starting with a colon or naming another field are ignored."""
    pending: list[str] = []
    # a closing blank line ends the last event too
    for name, colon, value in (line.partition(":") for line in itertools.chain(lines, ("",))):
        if name == "data":
            pending.append(value.removeprefix(" "))
        elif pending and not (name or colon):  # a blank line
            yield "\n".join(pending)
            pending.clear()


def json_object(text: str) -> dict[str, Any] | None:
    value = _decoded(text)
    return value if isinstance(value, dict) else None


def _decoded(text: str) -> Any:
    """``json.loads(text)``; None for text that is not JSON."""
    try:
        return json.loads(text)
    except ValueError:
        return None


_NO_CREDIT = ("billing", "balance", "credit", "quota")  #: words of a refusal for want of credit (matched in lower case)


def out_of_credit(problem: str | None) -> bool:
    lowered = (problem or "").lower()
    for word in _NO_CREDIT:
        if word in lowered:
            return True
    return False


class StreamedAnswer:
    """Accumulates the events of one streamed answer.  ``add`` returns an Outcome when the event signals a failure, and
    ``answer`` builds the complete Outcome at the end."""

    def __init__(self):
        self.first_s: float | None = None  #: when the first piece came

    def add(self, data: str) -> Outcome | None:
        event = json_object(data)
        if event is None:
            return 0, None, f"parsing failed on part of the reply: {data[:300]}"
        return self._take(event)

    def answer(self) -> Outcome:
        if self._unfinished():
            return 0, None, "the reply ended early, incomplete"
        message, finish, usage = self._whole()
        return 200, {"choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage,
                     "first_s": round(self.first_s or 0.0, 2)}, None

    def _take(self, event: dict[str, Any]) -> Outcome | None:
        raise NotImplementedError

    def _unfinished(self) -> bool:
        raise NotImplementedError

    def _whole(self) -> tuple[dict[str, Any], Any, Any]:
        """(message, finish reason, usage)."""
        raise NotImplementedError


class ChatAnswer(StreamedAnswer):
    _finish: str | None = None  #: the first choice's finish reason, once one came
    _usage: dict[str, Any] | None = None  #: the latest usage object

    def __init__(self):
        super().__init__()
        #: content and reasoning pieces, and the tool calls by index
        self._text, self._thoughts, self._calls = [], [], {}

    def _take(self, event):
        if event.get("error"):
            problem = json.dumps(event)[:500]
            return 403 if out_of_credit(problem) else 0, event, problem
        self._usage = event.get("usage") or self._usage
        for choice in event.get("choices") or []:
            if not choice.get("index"):
                self._delta(choice.get("delta") or {})
                self._finish = choice.get("finish_reason") or self._finish
        return None

    def _delta(self, delta) -> None:
        for parts, value in ((self._text, delta.get("content")), (self._thoughts, delta.get("reasoning_content") or delta.get("reasoning"))):
            if isinstance(value, str):
                parts.append(value)
        for piece in delta.get("tool_calls") or []:
            call = self._calls.setdefault(self._index_of(piece), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
            given, function = piece.get("function") or {}, call["function"]
            call["id"], call["type"] = piece.get("id") or call["id"], piece.get("type") or call["type"]
            function["name"] = function["name"] or given.get("name") or ""
            if isinstance(given.get("arguments"), str):
                function["arguments"] += given["arguments"]

    def _index_of(self, piece) -> int:
        """Which call a piece belongs to; without an index, an id not seen before starts the next one."""
        index, name = piece.get("index"), piece.get("id")
        if isinstance(index, int):
            return index
        for seen, call in self._calls.items():
            if call["id"] and call["id"] == name:
                return seen
        return len(self._calls) if name or not self._calls else max(self._calls)

    def _unfinished(self):
        return self._finish is None

    def _whole(self):
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self._text) or None}
        if self._calls:
            message["tool_calls"] = [call for _, call in sorted(self._calls.items())]
        if self._thoughts:
            message["reasoning_content"] = "".join(self._thoughts)
        return message, self._finish, self._usage
