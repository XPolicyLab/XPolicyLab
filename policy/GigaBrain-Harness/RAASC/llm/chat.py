"""Client for the ``/chat/completions`` endpoint of an OpenAI-compatible gateway, with tool calling.

HTTP proxy variables are ignored (``trust_env`` is off).  Each failed attempt is classified:

* HTTP 429: the client backs off with growing pauses, and these attempts are not charged against the retry count;
* HTTP 403 carrying a billing/credit message: also backed off, until BILLING_WAIT seconds have gone by since the first such refusal;
* status 0 (nothing usable came back), 408, 409, 425 and all 5xx are retried at most ``retries`` times;
* every other 4xx: treated as a malformed request and raised at once.

``log`` receives one event per attempt, and ``lost_s`` accumulates the time of failed attempts plus the pauses that followed them.
Streaming is on by default; the chunks are reassembled, and a stream that stops before a finish reason counts as a transient failure.
"""

from __future__ import annotations

import itertools
import json
import random
import ssl
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx

from .streaming import ChatAnswer, Outcome, StreamedAnswer, events_of, lines_of, out_of_credit

BILLING_WAIT = 900.0  #: longest wait for credit for one reply (seconds)
TRANSIENT = {0, 408, 409, 425}


@dataclass(frozen=True)
class Pauses:
    """Growing pauses (seconds)."""
    start: float
    factor: float
    ceiling: float

    def after(self, failures: int) -> float:
        grown = self.start * self.factor ** (failures - 1)
        return (grown if grown < self.ceiling else self.ceiling) * random.uniform(0.75, 1.25)


RATE_PAUSES, RETRY_PAUSES, BILLING_PAUSES = Pauses(5.0, 2.0, 120.0), Pauses(2.0, 2.0, 60.0), Pauses(4.0, 1.5, 60.0)


class ModelError(Exception):
    """Raised when the gateway rejects a request, or when retries, time or a stop request end the attempts."""

    kind: str  #: "refused", "failing", "time" or "stopped"
    status: int | None  #: the HTTP status, when there was one

    def __init__(self, message: str, kind: str, status: int | None = None):
        self.kind, self.status = kind, status
        super().__init__(message)


Json = dict[str, Any]  #: a JSON object as the gateway sends it


@dataclass
class _Said:
    """What the model answered: the fields every Reply is built with."""

    text: str
    calls: list[Json]  #: chat-completions tool calls
    finish_reason: str | None
    usage: dict[str, int]  #: read_usage's counts


@dataclass
class Reply(_Said):
    """One answer of the model as the episode loop reads it (its fields in order: text, calls, finish_reason, usage, then these)."""

    reasoning: str | None = None
    attempts: int = 1
    seconds: float = 0.0
    raw_message: Json = field(default_factory=dict)  #: the message as it came, ``_blocks`` included


def read_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}

    def count(where, key):
        return int((where or {}).get(key) or 0)

    return {"prompt": count(usage, "prompt_tokens"), "completion": count(usage, "completion_tokens"),
            "cached": count(usage.get("prompt_tokens_details"), "cached_tokens"),
            "reasoning": count(usage.get("completion_tokens_details"), "reasoning_tokens")}


def whole_answer(response: httpx.Response) -> Outcome:
    """Turn a non-streaming HTTP response into an Outcome triple."""
    try:
        data = response.json()
    except ValueError:
        data = None
    if response.status_code != 200:
        return response.status_code, data, response.text[:500] if data is None else json.dumps(data)[:500]
    return (200, data, None) if data is not None else (0, None, f"unreadable answer: {response.text[:300]}")


def _sleep(seconds: float, stop: Callable[[], bool]) -> None:
    """Sleep in steps of at most a second, looking at ``stop`` before each (None, the sentinel, ends the steps) and stopping once
    no time is left."""
    end = seconds + time.monotonic()
    lefts = iter(lambda: None if stop() else end - time.monotonic(), None)
    for left in itertools.takewhile(lambda left: left > 0, lefts):
        time.sleep(left if left < 1.0 else 1.0)


class _Failures:
    """Failed attempts of one request; ``pause`` is the wait before the next, or an error."""

    def __init__(self, retries: int, out_of_credit: Callable[[str | None], bool]):
        self.retries, self.out_of_credit = retries, out_of_credit
        self.transient = self.limited = self.broke = 0
        self.broke_since: float | None = None

    def pause(self, status: int, problem: str | None, began: float) -> float:
        if status == 429:
            self.limited += 1
            return RATE_PAUSES.after(self.limited)
        if status == 403 and self.out_of_credit(problem):
            self.broke += 1
            self.broke_since = self.broke_since or began
            waited = time.monotonic() - self.broke_since
            if waited > BILLING_WAIT:
                raise ModelError(f"{waited:.0f}s without credit on the gateway account: {problem}", "failing", status)
            return BILLING_PAUSES.after(self.broke)
        if status not in TRANSIENT and status < 500:
            raise ModelError(f"request rejected by the gateway: {status} {problem}", "refused", status)
        self.transient += 1
        if self.transient > self.retries:
            raise ModelError(f"{self.transient} gateway failures; the most recent was {status} {problem}", "failing", status)
        return RETRY_PAUSES.after(self.transient)


def _no_log(event: dict) -> None:
    """The log of a client given none."""


def _client(headers: dict[str, str], ca_file: str | None) -> httpx.Client:
    """The HTTP client of one model client: proxy variables ignored, no overall timeout, and the gateway's certificate checked
    against ``ca_file`` when one is given."""
    trusted = True if not ca_file else ssl.create_default_context(cafile=str(Path(ca_file).expanduser()))
    return httpx.Client(headers=headers, timeout=None, trust_env=False, verify=trusted)


def _broken(exc: httpx.HTTPError) -> Outcome:
    """The Outcome of an attempt that broke off in transport."""
    return 0, None, f"{type(exc).__name__}: {exc}"


class _Reading:
    """The body of one streamed attempt, its events fed to ``answer``.  Once [DONE] came (``done``), the rest is still read, and
    dropped, until the time is up: a gateway logs a stream that the client closes first as failed, complete or not."""

    def __init__(self, answer: StreamedAnswer, timeout_s: float, began: float):
        self.answer, self.timeout_s, self.began = answer, timeout_s, began
        self.done = False

    def elapsed(self) -> float:
        return time.monotonic() - self.began

    def read(self, chunks: Iterable[bytes]) -> Outcome:
        for data in events_of(lines_of(chunks)):
            if self.done:
                if self.elapsed() > self.timeout_s:
                    break
                continue
            stopped = self._event(data)
            if stopped:
                return stopped
        return self.answer.answer()

    def _event(self, data: str) -> Outcome | None:
        """An Outcome that ends the attempt, or None to read on."""
        if data == "[DONE]":
            self.done = True
            return None
        if self.answer.first_s is None:
            self.answer.first_s = self.elapsed()
        failed = self.answer.add(data)
        if not failed and self.elapsed() > self.timeout_s:
            failed = 0, None, f"after {self.timeout_s:.0f}s, the reply was still incomplete"
        return failed


#: the keys of ChatModel.settings in order; tool_choice is always "auto", every other one is the attribute of that name
_RECORDED = ("model", "reasoning_effort", "max_tokens", "tool_choice", "request_timeout_s", "stream")
_FROM_ATTRIBUTES = tuple(key for key in _RECORDED if key != "tool_choice")


class ChatModel:
    path = "/chat/completions"
    streamed: type[StreamedAnswer] = ChatAnswer  #: how a streamed answer is put back together
    out_of_credit = staticmethod(out_of_credit)
    streaming_only: str | None = None  #: for a client that cannot work without streaming: the error raised when stream is off
    _api_record: dict[str, Any] = {}  #: fixed entries the client's API adds to settings
    _api_attributes: tuple[str, ...] = ()  #: attributes it adds after them, by name

    def __init__(self, base_url: str, api_key: str, model: str, *, reasoning_effort: str | None = "high", max_tokens: int | None = 8192,
                 request_timeout_s: float = 900.0, retries: int = 10, stream: bool = True, log: Callable[[dict], None] | None = None,
                 ca_file: str | None = None):
        self._http = _client(self._headers(api_key), ca_file)
        request = dict(model=model, reasoning_effort=reasoning_effort, max_tokens=max_tokens, request_timeout_s=request_timeout_s,
                       retries=retries, stream=stream)
        # lost_s: seconds spent on failed attempts and the pauses after them
        vars(self).update(request, url=f"{base_url.rstrip('/')}{self.path}", log=log or _no_log, lost_s=0.0)
        if self.streaming_only and not self.stream:
            raise ValueError(self.streaming_only)

    def _headers(self, api_key: str) -> dict[str, str]:
        """The headers of every request."""
        return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def close(self) -> None:
        self._http.close()

    def settings(self) -> dict[str, Any]:
        """Request parameters other than the messages, as recorded in the episode files."""
        record = dict.fromkeys(_RECORDED, "auto")  # tool_choice keeps the fixed "auto"; the others are attributes
        for key in _FROM_ATTRIBUTES:
            record[key] = getattr(self, key)
        record |= self._api_record
        for key in self._api_attributes:
            record[key] = getattr(self, key)
        return record | self._api_settings()

    def _api_settings(self) -> dict[str, Any]:
        """Further entries, computed by a client's own method."""
        return {}

    def body(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body |= {"tools": tools, "tool_choice": "auto"}
        body |= {key: value for key in ("max_tokens", "reasoning_effort") if (value := getattr(self, key))}
        return body | {"stream": True, "stream_options": {"include_usage": True}} if self.stream else body

    # -- one reply -----------------------------------------------------------------------------------
    def ask(self, messages: list[dict], tools: list[dict], *, deadline: float, stop: Callable[[], bool] = lambda: False) -> Reply:
        """Request one reply, retrying as needed.  ``deadline`` is an absolute ``time.monotonic()`` value and ``stop`` a callable
        checked between attempts and during pauses; raises ModelError once success is impossible."""
        payload = json.dumps(self.body(messages, tools), ensure_ascii=False).encode("utf-8")
        failures, attempts, first = _Failures(self.retries, self.out_of_credit), 0, time.monotonic()
        while True:
            left = deadline - time.monotonic()
            if stop():
                raise ModelError("the model call was cancelled before it answered", "stopped")
            if left <= 1.0:
                raise ModelError("time ran out with no answer from the model", "time")
            attempts += 1
            began = time.monotonic()
            status, data, problem = self._post(payload, min(self.request_timeout_s, left))
            took = time.monotonic() - began
            event = {"kind": "request", "attempt": attempts, "status": status, "seconds": round(took, 2), "bytes": len(payload)}
            if status == 200 and isinstance(data, dict) and data.get("choices"):
                return self._reply(data, event, attempts, first)
            if status == 200:
                status, problem = 0, f"answer without choices: {str(data)[:300]}"
            self.log({**event, "error": (problem or "")[:500]})
            self.lost_s += took
            pause = failures.pause(status, problem, began)
            pausing = time.monotonic()
            _sleep(min(pause, max(0.0, deadline - pausing - 1.0)), stop)
            self.lost_s += time.monotonic() - pausing

    def _reply(self, data, event, attempts, first) -> Reply:
        choice = data["choices"][0]
        message, usage, finish = choice.get("message") or {}, read_usage(data.get("usage")), choice.get("finish_reason")
        if message.get("model"):  # the model that answered, when the gateway says
            event["model"] = message["model"]
        event |= {"usage": usage, "finish_reason": finish}
        if "first_s" in data:  # streamed: when the first piece came (the model's thinking time)
            event["first_s"] = data["first_s"]
        self.log(event)
        text = message.get("content")
        return Reply(text if isinstance(text, str) else "", list(message.get("tool_calls") or []), finish, usage,
                     message.get("reasoning_content") or message.get("reasoning"), attempts, time.monotonic() - first, message)

    # -- one attempt -----------------------------------------------------------------------------------
    def _post(self, payload: bytes, timeout_s: float) -> Outcome:
        reading = _Reading(self.streamed(), timeout_s, time.monotonic()) if self.stream else None
        try:
            if reading is None:
                return whole_answer(self._http.post(self.url, content=payload, timeout=timeout_s))
            with self._http.stream("POST", self.url, content=payload, timeout=timeout_s) as response:
                if response.status_code == 200 and "event-stream" in response.headers.get("content-type", ""):
                    return reading.read(response.iter_bytes())
                response.read()
                return whole_answer(response)
        except httpx.HTTPError as exc:
            if reading is None or not reading.done:
                return _broken(exc)
        return reading.answer.answer()  # a broken tail after [DONE] leaves the answer whole
