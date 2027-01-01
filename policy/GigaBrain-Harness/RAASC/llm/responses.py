"""Replies over an OpenAI-compatible Responses endpoint (``<base>/responses``).

History is kept in chat-completions form (episode/dialogue.py) and converted to Responses input items for each request.  A
reply's reasoning items come back in ``_blocks`` and are sent back unchanged.  When the gateway cannot read them back (400 naming
``encrypted_content``), they are left out from then on and the request is sent again.

The system prompt goes first in the input as a ``developer`` message by default (``system_in``): the DMX gateway never caches
the ``instructions`` field, while a developer message at the start of the input is cached from the second request on.
"""

from __future__ import annotations

import copy
import json
import uuid
from typing import Any, Callable

from .chat import ChatModel, ModelError, Reply
from .streaming import StreamedAnswer, out_of_credit


def _input_text(text: str) -> dict[str, Any]:
    return dict(type="input_text", text=text)


def _input_part(part: dict[str, Any]) -> dict[str, Any] | None:
    """A chat-completions content part as a Responses one; parts carrying neither text nor an image give None."""
    if part.get("type") == "image_url":
        return {"type": "input_image", "image_url": part["image_url"]["url"]}
    return _input_text(part["text"]) if part.get("text") else None


def _input_parts(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return [_input_text(str(content or "(empty)"))]
    parts = [item for item in map(_input_part, content) if item is not None]
    return parts or [_input_text("(empty)")]


def _function_tool(function: dict[str, Any]) -> dict[str, Any]:
    """A chat-completions function as a Responses tool."""
    return dict(type="function", name=function["name"], description=function.get("description", ""), parameters=function["parameters"],
                strict=False)


def _system_place(system_in: str) -> str:
    if system_in in ("developer", "instructions"):
        return system_in
    raise ValueError(f"system_in must be developer or instructions, not {system_in!r}")


def input_items(messages: list[dict[str, Any]], *, reasoning: bool = True,
                system_in: str = "developer") -> tuple[str, list[dict[str, Any]]]:
    """(instructions, input items) of a chat-completions conversation; system messages go to ``instructions`` or, with
    system_in="developer", into the input as developer messages."""
    instructions, items = [], []
    for message in messages:
        role = message["role"]
        if role == "system" and system_in == "developer":
            items.append({"role": "developer", "content": [{"type": "input_text", "text": str(message.get("content") or "")}]})
        elif role == "system":
            instructions.append(str(message.get("content") or ""))
        elif role == "assistant":
            if reasoning:
                items += [copy.deepcopy(block) for block in message.get("_blocks") or [] if block.get("type") == "reasoning"]
            if message.get("content"):
                items.append({"role": "assistant", "content": message["content"]})
            for call in message.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": call["id"], "name": call["function"]["name"],
                              "arguments": call["function"].get("arguments") or "{}"})
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"],
                          "output": message.get("content") or "(no output)"})
        else:
            items.append({"role": "user", "content": _input_parts(message.get("content"))})
    return "\n\n".join(instructions), items


def as_chat(response: dict[str, Any]) -> dict[str, Any]:
    """A Responses response object as the chat-completions answer the rest of the client reads."""
    texts, calls, blocks, thoughts = [], [], [], []
    for item in response.get("output") or []:
        kind = item.get("type")
        if kind == "message":
            texts += [part.get("text") or "" for part in item.get("content") or [] if part.get("type") in ("output_text", "text")]
        elif kind == "function_call":
            calls.append({"id": item.get("call_id") or item.get("id"), "type": "function",
                          "function": {"name": item.get("name") or "", "arguments": item.get("arguments") or "{}"}})
        elif kind == "reasoning":
            thoughts += [part.get("text") or "" for part in item.get("summary") or [] if part.get("text")]
            if item.get("encrypted_content"):
                blocks.append({"type": "reasoning", "summary": item.get("summary") or [], "encrypted_content": item["encrypted_content"]})
    message: dict[str, Any] = {"role": "assistant", "content": "".join(texts) or None, "_blocks": blocks, "model": response.get("model")}
    if calls:
        message["tool_calls"] = calls
    if thoughts:
        message["reasoning_content"] = "\n\n".join(thoughts)
    incomplete = (response.get("incomplete_details") or {}).get("reason")
    finish = "tool_calls" if calls else "length" if incomplete == "max_output_tokens" else incomplete or "stop"
    usage = response.get("usage") or {}
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": usage.get("input_tokens", 0), "completion_tokens": usage.get("output_tokens", 0),
                      "prompt_tokens_details": usage.get("input_tokens_details") or {},
                      "completion_tokens_details": usage.get("output_tokens_details") or {}}}


class ResponsesAnswer(StreamedAnswer):
    """A streamed Responses answer: only the final ``response.completed`` (or ``.incomplete``) event is used."""

    def __init__(self):
        super().__init__()
        self._done: dict[str, Any] | None = None

    def _take(self, event):
        kind = event.get("type")
        if kind in ("response.completed", "response.incomplete"):
            self._done = event.get("response") or {}
        elif kind in ("response.failed", "error") or (kind is None and event.get("error")):
            response = event.get("response") or {}
            error = response.get("error") or event.get("error")
            # what says why, first: the whole response object would be cut off before it
            detail = {"type": kind, "status": response.get("status"), "error": error,
                      "incomplete_details": response.get("incomplete_details")} if response or error else event
            problem = json.dumps(detail, ensure_ascii=False)[:500]
            code = str(error.get("code") or error.get("type") or "") if isinstance(error, dict) else ""
            return 429 if "rate_limit" in code else 403 if out_of_credit(problem) else 0, event, problem
        return None

    def _unfinished(self):
        return self._done is None

    def answer(self):
        if self._unfinished():
            return 0, None, "the reply ended early, incomplete"
        data = as_chat(self._done)
        data["first_s"] = round(self.first_s or 0.0, 2)
        return 200, data, None


#: the keys ResponsesModel adds to ChatModel.settings after "api", in order
_RECORDED_AFTER_API = ("reasoning_summary", "store", "system_in", "include", "send_reasoning")


class ResponsesModel(ChatModel):
    path = "/responses"
    streamed = ResponsesAnswer

    def __init__(self, base_url: str, api_key: str, model: str, *, summary: str = "auto", cache_key: str | None = None,
                 system_in: str = "developer", **kwargs):
        super().__init__(base_url, api_key, model, **kwargs)
        #: cache_key: one per episode
        self.system_in, self.summary, self.cache_key = _system_place(system_in), summary, cache_key or uuid.uuid4().hex
        self.send_reasoning = True  #: off once the gateway could not read the reasoning back

    _api_record = {"api": "responses"}

    def _api_settings(self) -> dict[str, Any]:
        values = (self.summary, False, self.system_in, ["reasoning.encrypted_content"], self.send_reasoning)
        return dict(zip(_RECORDED_AFTER_API, values))

    def body(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        instructions, items = input_items(messages, reasoning=self.send_reasoning, system_in=self.system_in)
        effort = self.reasoning_effort
        # in this order, each only when it has a value
        optional = {"instructions": instructions,
                    "tools": tools and [_function_tool(tool["function"]) for tool in tools], "tool_choice": tools and "auto",
                    "reasoning": effort and {"effort": effort, "summary": self.summary}, "max_output_tokens": self.max_tokens,
                    "stream": bool(self.stream)}
        fixed = dict(model=self.model, input=items, store=False, include=["reasoning.encrypted_content"], prompt_cache_key=self.cache_key)
        return fixed | {key: value for key, value in optional.items() if value}

    def ask(self, messages: list[dict], tools: list[dict], *, deadline: float, stop: Callable[[], bool] = lambda: False) -> Reply:
        try:
            return super().ask(messages, tools, deadline=deadline, stop=stop)
        except ModelError as exc:
            carried = any(block.get("type") == "reasoning" for m in messages for block in m.get("_blocks") or [])
            if not (exc.status == 400 and "encrypted_content" in str(exc) and self.send_reasoning and carried):
                raise
            self.send_reasoning = False
            self.log({"kind": "reasoning_not_sent_back", "problem": str(exc)[:500]})
            return super().ask(messages, tools, deadline=deadline, stop=stop)

    def _post(self, payload: bytes, timeout_s: float):
        status, data, problem = super()._post(payload, timeout_s)
        if status == 200 and isinstance(data, dict) and "output" in data and "choices" not in data:  # sent whole
            data = as_chat(data)
        return status, data, problem
