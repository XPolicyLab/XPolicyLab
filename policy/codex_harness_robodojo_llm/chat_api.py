"""The Chat Completions API of any vendor for Codex, which itself speaks only the Responses API.

``ChatApi`` serves the Responses API on this machine while an episode runs. Each request of Codex
becomes one Chat Completions request, and the answer goes back as Responses events. Codex sends the
whole conversation every time. Only the assistant messages with tool calls are kept here, because
some vendors add fields to them that they want back, such as Gemini's thought signatures.
"""

from __future__ import annotations

import contextlib
import json
import ssl
import threading
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class _AsGiven(urllib.request.HTTPErrorProcessor):
    """Returns every answer as the API gave it. A redirect would take the key to another address."""

    def http_response(self, request: urllib.request.Request, response: Any) -> Any:
        return response

    https_response = http_response


def _certificates() -> ssl.SSLContext:
    """The certificates that Python finds, and those of certifi, which RoboDojo's environment has.

    A conda environment that was moved to another path no longer finds its own.
    """
    context = ssl.create_default_context()
    with contextlib.suppress(ImportError):
        import certifi

        context.load_verify_locations(certifi.where())
    return context


class ChatApi:
    """A context manager that gives the address of a Responses API in front of ``api_base``."""

    def __init__(self, api_base: str, timeout_s: float) -> None:
        self._url, self._timeout_s = api_base.rstrip("/") + "/chat/completions", timeout_s
        self._opener = urllib.request.build_opener(_AsGiven, urllib.request.HTTPSHandler(context=_certificates()))
        self._answers: dict[str, dict[str, Any]] = {}  # the assistant message of each tool call's ID

    def __enter__(self) -> str:
        chat = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                # The key comes from Codex with each request and is only passed on.
                status, kind, body = chat.answer(request, self.headers.get("Authorization", ""))
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except ConnectionError:
                    pass  # Codex was stopped while the model was thinking

            def log_message(self, *_: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_port}/v1"

    def __exit__(self, *_: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

    def answer(self, request: Mapping[str, Any], authorization: str) -> tuple[int, str, bytes]:
        """The HTTP status, content type and body that Codex gets for a Responses ``request``."""
        chat_request = {"model": request["model"], "messages": self._messages(request["input"])}
        if request.get("tools"):
            chat_request["tools"] = [
                {"type": "function", "function": {key: tool[key] for key in ("name", "description", "parameters")}}
                for tool in request["tools"]
            ]
        if (request.get("reasoning") or {}).get("effort"):
            chat_request["reasoning_effort"] = request["reasoning"]["effort"]
        status, body = self._post(chat_request, authorization)
        if status == 200:
            try:
                answer = json.loads(body)
                choice = answer["choices"][0]
                items = self._items(choice["message"])
            except (ValueError, LookupError, TypeError, AttributeError):
                status = 502  # an answer without a message, which Codex may ask for again
            else:
                reason = choice.get("finish_reason")
                if any(item["type"] != "reasoning" for item in items) or reason in ("stop", None):
                    return 200, "text/event-stream", _events(answer, items)
                # Such as content_filter. An empty answer would look like the model's own decision to stop.
                status, body = 400, f"The model gave no answer: {reason}".encode()
        return status, "application/json", _error_body(body)

    def _post(self, chat_request: Mapping[str, Any], authorization: str) -> tuple[int, bytes]:
        headers = {"Authorization": authorization, "Content-Type": "application/json",
                   "User-Agent": "codex_harness_robodojo_llm"}
        post = urllib.request.Request(self._url, json.dumps(chat_request).encode(), headers)
        try:
            with self._opener.open(post, timeout=self._timeout_s) as response:
                return response.status, response.read()
        except (OSError, HTTPException) as error:  # no connection, or no whole answer in time
            return 502, str(error).encode()

    # ---- Responses to Chat Completions -------------------------------------------------------

    def _messages(self, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []  # of the tool results since the last assistant message
        answer = None

        def add(message: dict[str, Any] | None) -> None:
            # A tool message may hold text only, and all of them have to follow their calls.
            if images:
                messages.append({"role": "user", "content": images.copy()})
                images.clear()
            if message is None:
                return
            if message["role"] == "user" and messages and messages[-1]["role"] == "user":
                # Around a summary of the conversation. Some vendors want the roles to alternate.
                messages[-1] = {"role": "user", "content": _parts(messages[-1]) + _parts(message)}
            else:
                messages.append(message)

        for item in items:
            if item["type"] == "message":
                role = "system" if item["role"] == "developer" else item["role"]
                add({"role": role, "content": "\n".join(part["text"] for part in item["content"])})
            elif item["type"] == "function_call":
                if self._answers[item["call_id"]] is answer:
                    continue  # another call of the same message
                answer = self._answers[item["call_id"]]
                # Codex lists the text of that message before its calls.
                if messages and messages[-1] == {"role": "assistant", "content": answer["content"]}:
                    messages.pop()
                add(answer)
            elif item["type"] == "function_call_output":
                text, pictures = _tool_result(item["output"])
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": text})
                images += pictures
        add(None)
        return messages

    # ---- Chat Completions to Responses -------------------------------------------------------

    def _items(self, given: Mapping[str, Any]) -> list[dict[str, Any]]:
        message = {key: value for key, value in given.items() if value is not None}
        message.update(role="assistant", content=given.get("content"))
        items: list[dict[str, Any]] = []
        # The model's thinking, for the record. Its name is not part of the API and differs by vendor.
        thinking = message.get("reasoning_content") or message.get("reasoning")
        if isinstance(thinking, str) and thinking.strip():
            items.append({"type": "reasoning", "id": f"rs_{uuid.uuid4().hex}", "summary": [],
                          "content": [{"type": "reasoning_text", "text": thinking}]})
        text = message["content"] or message.get("refusal")
        if text:
            part = {"type": "output_text", "text": text, "annotations": []}
            items.append({"type": "message", "role": "assistant", "content": [part]})
        for call in message.get("tool_calls") or []:
            if not call.get("id") or call["id"] in self._answers:  # some vendors number them per answer
                call["id"] = f"call_{uuid.uuid4().hex}"
            function = call["function"]
            function["arguments"] = function.get("arguments") or "{}"
            self._answers[call["id"]] = message
            items.append({"type": "function_call", "call_id": call["id"], "name": function["name"],
                          "arguments": function["arguments"]})
        return items


def _events(answer: Mapping[str, Any], items: Sequence[Mapping[str, Any]]) -> bytes:
    """The body of a Responses answer with ``items``, as server-sent events."""
    response: dict[str, Any] = {"id": answer.get("id") or f"resp_{uuid.uuid4().hex}"}
    usage = {"usage": _usage(answer["usage"])} if answer.get("usage") else {}
    events = [
        {"type": "response.created", "response": response},
        *({"type": "response.output_item.done", "output_index": index, "item": item}
          for index, item in enumerate(items)),
        {"type": "response.completed", "response": {**response, **usage}},
    ]
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def _parts(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The content of a user message as a list of texts and images."""
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _tool_result(output: str | Sequence[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """The text of a tool result, and its images, each after the text with its name."""
    if isinstance(output, str):
        return output, []
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for part in output:
        if part["type"] == "input_image":
            images += [{"type": "text", "text": texts.pop()},
                       {"type": "image_url", "image_url": {"url": part["image_url"]}}]
        else:
            texts.append(part["text"])
    return "\n".join(texts), images


def _usage(usage: Mapping[str, Any]) -> dict[str, Any]:
    given, written = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return {
        "input_tokens": given,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": written,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": usage.get("total_tokens") or given + written,
    }


def _error_body(body: bytes) -> bytes:
    """A vendor's error as the JSON object that Codex expects."""
    try:
        error = json.loads(body)
    except ValueError:
        error = None
    if isinstance(error, list) and error:  # as Gemini sends it
        error = error[0]
    if not isinstance(error, dict):
        error = {"error": {"message": body.decode(errors="replace")[:2000]}}
    return json.dumps(error).encode()
