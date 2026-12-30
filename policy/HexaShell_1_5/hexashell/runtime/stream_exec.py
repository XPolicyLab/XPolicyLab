"""Overlap an OpenAI stream with one Python cell, keeping robot calls on the episode thread.

Only the first tool can start early. The reader queues complete top-level statements and
holds the last one for the final answer (only its value is displayed). Once queued, code
cannot be retracted: a broken request must not be retried, even while the worker is busy.
"""

from __future__ import annotations

import ast
import json
import re
import time
from queue import SimpleQueue
from threading import Thread

from .llm import Reply

# Leave time to write the record inside XPolicyLab's 30-second wrap-up window.
TAIL_WAIT_S = 5.0
_HEAD = re.compile(r'\s*\{\s*"code"\s*:\s*(?=")')
_CLAUSES = ("elif", "else", "except", "finally")
_CONTINUATION = re.compile(r"(?:" + "|".join(_CLAUSES) + r")\b")


class StreamCell:
    def __init__(self):
        self.updates = SimpleQueue()
        self.prefix = ""
        self.code = ""
        self.call_id = None
        self.reply = None
        self.error = None
        self.cancelled = False
        self._waiting = False

    def offer(self, call_id: str, pieces: list[str]) -> None:
        """Called by the SSE reader. A newline in a JSON string always starts with a backslash."""
        if self.cancelled or (not self._waiting and "\\" not in pieces[-1]):
            return
        raw = "".join(pieces)
        head = _HEAD.match(raw)
        if not head or raw.rstrip().endswith('"}'):
            return  # other argument shapes and the final code go through normal reply validation
        self._waiting = True
        try:
            # Decode just the first string, provisionally closing it. Incomplete escapes wait.
            code, _ = json.JSONDecoder().raw_decode(raw + '"', head.end())
        except ValueError:
            return
        source, newline, tail = code.rpartition("\n")
        if not tail or any(clause.startswith(tail) for clause in _CLAUSES):
            return  # e.g. "el" might still become "else:"
        self._waiting = False
        prefix = source + newline
        if (not newline or not prefix.startswith(self.prefix) or not prefix[len(self.prefix):].strip()
                or tail[0].isspace() or tail.startswith("#") or _CONTINUATION.match(tail)):
            return
        try:
            if not ast.parse(prefix[len(self.prefix):]).body:
                return  # comment only, or part of a multiline statement
        except (SyntaxError, ValueError, RecursionError):
            return
        self.prefix, self.call_id = prefix, call_id
        # Queue offsets only. The worker may spend minutes on the first movement.
        self.updates.put(len(prefix))

    def take(self) -> tuple[str, bool]:
        end = self.updates.get()
        return (self.prefix[:end], True) if end is not None else (self.code or self.prefix, False)

    def read(self, gateway, messages, tools, **kwargs) -> None:
        """Release the worker even if a malformed event interrupts the stream."""
        try:
            self.reply = gateway.ask(messages, tools, stream_cell=self, **kwargs)
            if not self.prefix:
                return
            calls = self.reply.calls
            first = calls[0] if calls else {}
            fn = first.get("function", {})
            if (first.get("id") != self.call_id or fn.get("name") != "python"
                    or any(c.get("id") == self.call_id for c in calls[1:])):
                return
            whole = json.loads(fn["arguments"]).get("code")
            if isinstance(whole, str) and whole.startswith(self.prefix):
                self.code = whole
        except Exception as exc:
            self.error = exc
        finally:
            self.updates.put(None)


def ask(episode, tools):
    """Read SSE in the background. The ordinary episode loop still records one call and one result."""
    cell = StreamCell()
    started = time.monotonic()
    reader = Thread(target=cell.read, args=(episode.gateway, episode.conv.wire(), tools),
                    kwargs={"deadline": episode.deadline, "stop": lambda: episode.session.over},
                    name="model-stream", daemon=True)
    reader.start()

    prefix, early = cell.take()
    if not early:
        if cell.error is not None:
            raise cell.error
        return cell.reply, None
    before = episode.session.step
    result = None if episode.session.over else episode.kernel.run(prefix, more=cell.take)
    reader.join(TAIL_WAIT_S if episode.session.over else None)
    cell.cancelled = reader.is_alive()
    partial = cell.cancelled or not cell.code
    reply, code = cell.reply, cell.code
    event = {"kind": "stream_exec", "turn": episode.turns + 1, "partial": partial,
             "early_lines": cell.prefix.count("\n")}
    if partial:
        # The prefix may have moved the robot. Keep it in the trajectory exactly once and
        # never run any subsequent tools from a broken or ambiguous reply.
        code = cell.prefix
        call = {"id": cell.call_id, "type": "function",
                "function": {"name": "python", "arguments": json.dumps({"code": code})}}
        if cell.cancelled or reply is None:
            reply = Reply("", [], "broken", {}, seconds=time.monotonic() - started)
        reply.calls = [call]
        if cell.error is not None:
            event["error"] = type(cell.error).__name__
        if cell.cancelled:
            event["error"] = "episode_over_timeout"
    episode.rec.event(event)
    if result is None:
        return reply, None
    if partial:
        note = "The reply broke off. Only the code shown was submitted. Check the state before continuing."
        result.error = f"{result.error}\n{note}" if result.error else note
    elif result.error and any(t in result.error for t in ("SyntaxError", "IndentationError", "TabError")):
        result.error += "\nEarlier statements may already have run. Check the state before continuing."
    return reply, (code, before, result)
