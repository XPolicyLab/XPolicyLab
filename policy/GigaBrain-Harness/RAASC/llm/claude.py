"""Messages-API client (``<base>/messages``) used when the model is Claude.

History is kept in chat-completions form and converted to a Messages request every time one is sent.  Adaptive thinking is
requested with the configured display (summarized by default), and ``reasoning_effort`` becomes the output effort.  Content
blocks of each reply are stored under ``_blocks`` and replayed verbatim later, which lets the model retain its earlier
reasoning.  Prompt-cache markers are set on the last system block, on the turn just before the latest reply, and on the final
turn.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from .chat import ChatModel
from .streaming import StreamedAnswer, json_object, out_of_credit

API_VERSION = "2023-06-01"
#: why a reply stopped, in the chat-completions words
FINISH_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls", "max_tokens": "length"}
_CACHED = {"type": "ephemeral"}


def claude_out_of_credit(problem: str | None) -> bool:
    """Relays also report an empty account in Chinese, perhaps escaped (the body is passed on as ASCII JSON)."""
    return out_of_credit(problem) or any(word in (problem or "") for word in ("额度", "\\u989d\\u5ea6"))


def arguments_of(text: Any) -> dict[str, Any]:
    return text if isinstance(text, dict) else json_object(text or "{}") or {}


# -- requests ------------------------------------------------------------------------------------------
def _text_block(text: str) -> dict[str, Any]:
    return dict(type="text", text=text)


def _reply_blocks(message) -> list[dict[str, Any]]:
    blocks = message.get("_blocks")
    if blocks is None:
        blocks = [_text_block(message["content"])] if message.get("content") else []
        blocks += [{"type": "tool_use", "id": call["id"], "name": call["function"]["name"],
                    "input": arguments_of(call["function"].get("arguments"))} for call in message.get("tool_calls") or []]
    return copy.deepcopy(blocks) or [_text_block("(no reply)")]


def _picture_block(url: str) -> dict[str, Any]:
    head, _, data = url.partition(",")
    media = head.removeprefix("data:").partition(";")[0] or "image/jpeg"
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def _user_blocks(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return [_text_block(str(content or "(empty)"))]
    blocks = []
    for part in content:
        if part.get("type") == "image_url":
            blocks.append(_picture_block(part["image_url"]["url"]))
        elif part.get("text"):
            blocks.append(_text_block(part["text"]))
    return blocks or [_text_block("(empty)")]


def messages_request(messages: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """(system blocks, turns): tool results and the pictures after them merge into one user turn."""
    system, turns = [], []
    for message in messages:
        role = message["role"]
        if role == "system":
            system.append(_text_block(message["content"]))
            continue
        if role == "assistant":
            blocks = _reply_blocks(message)
        elif role == "tool":
            blocks = [{"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": message.get("content") or "(no output)"}]
        else:
            blocks = _user_blocks(message.get("content"))
        role = "assistant" if role == "assistant" else "user"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += blocks
        else:
            turns.append({"role": role, "content": blocks})
    if system:
        system[-1]["cache_control"] = _CACHED
    # a breakpoint looks back only 20 blocks for an earlier entry, and a turn with many pictures adds more
    replies = [index for index, turn in enumerate(turns) if turn["role"] == "assistant"]
    for index in {len(turns) - 1, replies[-1] - 1 if replies else -1}:
        if index >= 0 and turns[index]["content"]:
            turns[index]["content"][-1] = {**turns[index]["content"][-1], "cache_control": _CACHED}
    return system, turns


def _tool_spec(function: dict[str, Any]) -> dict[str, Any]:
    """A chat-completions function as a Messages tool."""
    spec = dict(name=function["name"], description=function.get("description", ""))
    spec["input_schema"] = function["parameters"]
    return spec


# -- answers -------------------------------------------------------------------------------------------
class MessagesAnswer(StreamedAnswer):
    _DELTAS = {"text_delta": "text", "thinking_delta": "thinking", "signature_delta": "signature"}
    _stop: str | None = None  #: the stop reason, once message_delta gave one
    _model: str | None = None  #: as message_start names it

    def __init__(self):
        super().__init__()
        #: content blocks by index, tool-call arguments as they stream in (by block index), usage counts
        self._blocks, self._arguments, self._usage = {}, {}, {}

    def _take(self, event):
        kind = event.get("type")
        if kind == "error" or event.get("error"):
            problem = json.dumps(event, ensure_ascii=False)[:500]
            error = event.get("error")
            limited = isinstance(error, dict) and error.get("type") == "rate_limit_error"
            return 429 if limited else 403 if claude_out_of_credit(problem) else 0, event, problem
        if kind == "message_start":
            message = event.get("message") or {}
            self._model = message.get("model")
            self._usage.update(message.get("usage") or {})
        elif kind == "content_block_start":
            index = event.get("index", len(self._blocks))
            block = self._blocks[index] = dict(event.get("content_block") or {})
            if block.get("type") == "tool_use":
                self._arguments[index] = ""
        elif kind == "content_block_delta":
            self._delta(event.get("index", 0), event.get("delta") or {})
        elif kind == "message_delta":
            self._stop = (event.get("delta") or {}).get("stop_reason") or self._stop
            self._usage.update(event.get("usage") or {})
        return None

    def _delta(self, index, delta) -> None:
        block, kind = self._blocks.setdefault(index, _text_block("")), delta.get("type")
        if kind == "input_json_delta":
            self._arguments[index] = self._arguments.get(index, "") + delta.get("partial_json", "")
        elif kind in self._DELTAS:
            key = self._DELTAS[kind]
            block[key] = block.get(key, "") + delta.get(key, "")

    def _unfinished(self):
        return self._stop is None

    def _whole(self):
        blocks, texts, thoughts, calls = [], [], [], []
        for index, block in sorted(self._blocks.items()):
            kind, keep = block.get("type"), True
            if kind == "tool_use":
                arguments = self._arguments.get(index) or "{}"
                block["input"] = arguments_of(arguments)
                calls.append({"id": block.get("id"), "type": "function", "function": {"name": block.get("name", ""), "arguments": arguments}})
            elif kind == "text":
                keep = bool(block.get("text"))  # an empty text block would be refused when sent back
                texts += [block["text"]] if keep else []
            elif kind == "thinking":
                thoughts += [block["thinking"]] if block.get("thinking") else []
                keep = bool(block.get("signature"))  # so would one cut off before it was signed
            if keep:
                blocks.append(block)
        message = {"role": "assistant", "content": "".join(texts) or None, "_blocks": blocks, "model": self._model}
        if calls:
            message["tool_calls"] = calls
        if thoughts:
            message["reasoning_content"] = "\n\n".join(thoughts)
        return message, FINISH_REASONS.get(self._stop, self._stop), self._counts()

    def _counts(self) -> dict[str, Any]:
        def count(key, where=self._usage):
            return int(where.get(key) or 0)

        read, written = count("cache_read_input_tokens"), count("cache_creation_input_tokens")
        return {"prompt_tokens": count("input_tokens") + read + written, "completion_tokens": count("output_tokens"),
                "prompt_tokens_details": {"cached_tokens": read, "cache_write_tokens": written},
                "completion_tokens_details": {"reasoning_tokens": count("thinking_tokens", self._usage.get("output_tokens_details") or {})}}


class ClaudeModel(ChatModel):
    path = "/messages"
    streamed = MessagesAnswer
    out_of_credit = staticmethod(claude_out_of_credit)
    streaming_only = "ClaudeModel only works streaming: stream=True"
    _api_record = {"api": "anthropic-messages"}
    _api_attributes = ("thinking",)

    def __init__(self, base_url: str, api_key: str, model: str, *, display: str = "summarized", **kwargs):
        self.display = display
        super().__init__(base_url, api_key, model, **kwargs)

    def _headers(self, api_key: str) -> dict[str, str]:
        return {**super()._headers(api_key), "x-api-key": api_key, "anthropic-version": API_VERSION}

    @property
    def thinking(self) -> dict[str, Any]:
        """The thinking request (a new dict each time)."""
        return dict(type="adaptive", display=self.display)

    def body(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        system, turns = messages_request(messages)
        request = dict(model=self.model, max_tokens=self.max_tokens or 8192, system=system, messages=turns, thinking=self.thinking,
                       stream=True)
        if tools:
            functions = [tool["function"] for tool in tools]
            request.update(tools=list(map(_tool_spec, functions)), tool_choice={"type": "auto"})
        effort = self.reasoning_effort
        if effort:
            request["output_config"] = {"effort": effort}
        return request
