"""Small Responses-to-Chat gateway; runnable on the provider host with stdlib only.

The upstream key stays on that host. Codex still owns retries and tool execution.
"""
from __future__ import annotations

import argparse
import http.server
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.error
import urllib.request
import uuid


class GatewayError(Exception):
    def __init__(self, message, *, status=502, code="upstream_error", details=None):
        super().__init__(message)
        self.status, self.code, self.details = status, code, details


def content_parts(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    parts = []
    for part in content or []:
        if part.get("type") in {"input_text", "output_text", "text"}:
            parts.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "input_image":
            image = {"url": part["image_url"]}
            if part.get("detail"):
                image["detail"] = part["detail"]
            parts.append({"type": "image_url", "image_url": image})
        else:
            raise ValueError(f"Unsupported content type: {part.get('type')}")
    return parts


def to_chat(body):
    """Preserve policy, images, tool namespaces and call/output relationships."""
    tools, names = [], {}
    for tool in body.get("tools", []):
        namespace = tool["name"] if tool["type"] == "namespace" else None
        for function in tool.get("tools", []) if namespace else [tool]:
            if function["type"] not in {"function", "custom"}:
                raise ValueError(f"Unsupported tool type: {function['type']}")
            name = f"{namespace}__{function['name']}" if namespace else function["name"]
            if name in names:
                raise ValueError(f"Duplicate flattened tool name: {name}")
            names[name] = {"name": function["name"], **({"namespace": namespace} if namespace else {})}
            description = function.get("description", "")
            parameters = function.get("parameters", {"type": "object", "properties": {}})
            if function["type"] == "custom":
                names[name]["type"] = "custom"
                description = description.replace("This is a FREEFORM tool, so do not wrap the patch in JSON.",
                                                  "Pass the complete patch as the input string.")
                description += "\nSupply the native tool input verbatim in the input field."
                if function.get("format"):
                    description += "\nNative input format: " + json.dumps(function["format"])
                parameters = {"type": "object", "properties": {"input": {"type": "string"}},
                              "required": ["input"], "additionalProperties": False}
            tools.append({"type": "function", "function": {
                "name": name, "description": description, "parameters": parameters}})

    messages, images = [], []
    assistant: dict[str, Any] | None = None

    def flush_assistant():
        nonlocal assistant
        if assistant is not None:
            messages.append(assistant)
            assistant = None

    def flush_images():
        messages.extend(images)
        images.clear()

    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    inputs: list[dict[str, Any]] | str = body.get("input", [])
    if isinstance(inputs, str):
        inputs = [{"role": "user", "content": inputs}]
    for item in inputs:
        kind = item.get("type", "message")
        if kind == "reasoning":
            reasoning = ''.join(part['text'] for part in item.get('content') or []
                                if part.get('type') in {'reasoning_text', 'text'})
            if reasoning:
                flush_assistant()
                assistant = {'role': 'assistant', 'content': '', 'reasoning_content': reasoning}
            continue  # Opaque encrypted reasoning cannot be translated to Chat.
        if kind not in {"function_call_output", "custom_tool_call_output"}:
            flush_images()
        if kind in {"function_call", "custom_tool_call"}:
            name = f"{item['namespace']}__{item['name']}" if item.get("namespace") else item["name"]
            if assistant is None:
                assistant = {'role': 'assistant', 'content': ''}
            assistant.setdefault('tool_calls', []).append({"id": item["call_id"], "type": "function", "function": {
                "name": name, "arguments": json.dumps({"input": item["input"]}, ensure_ascii=False)
                if kind == "custom_tool_call" else item["arguments"]}})
            continue
        if kind == 'message' and item['role'] == 'assistant':
            if assistant is None:
                assistant = {'role': 'assistant', 'content': []}
            assistant['content'] = (assistant['content'] or []) + content_parts(item['content'])
            continue
        flush_assistant()
        if kind in {"function_call_output", "custom_tool_call_output"}:
            parts = content_parts(item["output"])
            messages.append({"role": "tool", "tool_call_id": item["call_id"],
                             "content": "\n".join(p["text"] for p in parts if p["type"] == "text")})
            if any(p["type"] == "image_url" for p in parts):
                # Finish all parallel tool replies before adding image messages.
                images.append({"role": "user", "content": [
                    {"type": "text", "text": f"Image output from tool call {item['call_id']}:"}, *parts]})
        elif kind == "message":
            role = item["role"]
            messages.append({"role": "system" if role == "developer" else role,
                             "content": content_parts(item["content"])})
        else:
            raise ValueError(f"Unsupported input type: {kind}")
    flush_assistant()
    flush_images()
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        name = f"{choice['namespace']}__{choice['name']}" if choice.get("namespace") else choice["name"]
        choice = {"type": "function", "function": {"name": name}}
    request = {"model": body["model"], "messages": messages, "stream": True,
               "stream_options": {"include_usage": True},
               "max_tokens": body.get("max_output_tokens", 8192)}
    if tools:
        request.update(tools=tools, tool_choice=choice,
                       parallel_tool_calls=body.get('parallel_tool_calls', True))
    # Dropping this field silently selects GLM's provider default (often max).
    if body.get("reasoning", {}).get("effort"):
        request["reasoning_effort"] = body["reasoning"]["effort"]
    # Image tool replies become user messages; retain GLM reasoning across them.
    if body['model'].lower().startswith('glm-'):
        request['thinking'] = {'type': 'enabled', 'clear_thinking': False}
        # Codex can request original detail; GLM's image API requires high instead.
        for message in messages:
            if not isinstance(message.get('content'), list):
                continue
            for part in message['content']:
                if part['type'] == 'image_url' and part['image_url'].get('detail') == 'original':
                    part['image_url']['detail'] = 'high'
    return request, names


def to_response(data, names, model):
    choices = data.get("choices") or []
    choice = choices[0] if choices else {}
    message, finish = choice.get("message", {}), choice.get("finish_reason")
    usage = data.get("usage") or {}
    details = {"finish_reason": finish, "usage": usage}
    if finish == "length":
        raise GatewayError("Model output token limit reached; increase max_output_tokens or lower reasoning_effort",
                           status=400, code="output_token_limit", details=details)
    if message.get("refusal") or finish == "content_filter":
        raise GatewayError("Model declined the request", status=400, code="model_refusal", details=details)
    output = []
    if message.get("content"):
        output.append({"id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant",
                       "status": "completed", "content": [{"type": "output_text", "text": message["content"]}]})
    for call in message.get("tool_calls") or []:
        function = call["function"]
        identity = dict(names.get(function["name"], {"name": function["name"]}))
        custom = identity.pop("type", None) == "custom"
        if custom:
            try:
                arguments = json.loads(function["arguments"])
                if set(arguments) != {"input"} or not isinstance(arguments["input"], str):
                    raise ValueError("Expected one input string")
            except (TypeError, ValueError) as exc:
                raise GatewayError("Invalid native tool input: " + str(exc), status=400,
                                   code="invalid_custom_tool_input") from exc
            payload = {"type": "custom_tool_call", "input": arguments["input"]}
        else:
            payload = {"type": "function_call", "arguments": function["arguments"]}
        output.append({"id": ("ct_" if custom else "fc_") + uuid.uuid4().hex,
                       "status": "completed", "call_id": call["id"], **payload, **identity})
    if not output:
        raise GatewayError("Upstream returned neither assistant content nor tool calls",
                           code="empty_model_response", details=details)
    if message.get('reasoning_content'):
        output.insert(0, {'id': 'rs_' + uuid.uuid4().hex, 'type': 'reasoning', 'summary': [],
                          'content': [{'type': 'reasoning_text', 'text': message['reasoning_content']}]})
    return {"id": "resp_" + uuid.uuid4().hex, "model": data.get("model") or model,
            "status": "completed", "output": output, "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "input_tokens_details": {"cached_tokens": 0, **(usage.get("prompt_tokens_details") or {})},
                "output_tokens": usage.get("completion_tokens", 0),
                "output_tokens_details": {"reasoning_tokens": 0, **(usage.get("completion_tokens_details") or {})},
                "total_tokens": usage.get("total_tokens", 0)}}


def sse_data(stream):
    """Yield SSE data fields; preserve comments as progress while waiting for tokens."""
    parts = []
    for raw in stream:
        line = raw.decode('utf-8') if isinstance(raw, bytes) else raw
        line = line.rstrip('\r\n')
        if line.startswith(':'):
            yield None
        elif line.startswith('data:'):
            parts.append(line[5:].lstrip(' '))
        elif not line and parts:
            yield '\n'.join(parts)
            parts.clear()
    if parts:
        yield '\n'.join(parts)


def collect_chat_stream(stream, progress):
    """Assemble complete tool arguments before exposing any executable tool call."""
    message: dict[str, Any] = {'role': 'assistant', 'content': '', 'reasoning_content': ''}
    choice = {'index': 0, 'message': message, 'finish_reason': None}
    result = {'choices': [choice]}
    calls = {}
    complete = False
    for payload in sse_data(stream):
        if payload is None:
            progress(None)
            continue
        if payload == '[DONE]':
            complete = True
            break
        try:
            chunk = json.loads(payload)
        except ValueError as exc:
            raise GatewayError('Invalid JSON in upstream SSE', code='invalid_upstream_stream') from exc
        if chunk.get('error'):
            error = chunk['error']
            if isinstance(error, dict):
                raise GatewayError(error.get('message') or str(error),
                                   code=error.get('code') or error.get('type') or 'upstream_stream_error')
            raise GatewayError(str(error), code='upstream_stream_error')
        progress(chunk)
        for field in ('id', 'model', 'usage'):
            if chunk.get(field) is not None:
                result[field] = chunk[field]
        for part in chunk.get('choices') or []:
            if part.get('index', 0) != 0:
                continue
            if part.get('finish_reason') is not None:
                choice['finish_reason'] = part['finish_reason']
            delta = part.get('delta') or {}
            for field in ('content', 'refusal'):
                if delta.get(field):
                    message[field] = message.get(field, '') + delta[field]
            reasoning = delta.get('reasoning_content') or delta.get('reasoning')
            if reasoning:
                message['reasoning_content'] += reasoning
            for fragment in delta.get('tool_calls') or []:
                index = fragment.get('index')
                identity = fragment.get('id')
                if index is None:
                    if identity:
                        index = next((i for i, call in calls.items() if call['id'] == identity),
                                     max(calls, default=-1) + 1)
                    elif len(calls) == 1:
                        index = next(iter(calls))
                    else:
                        raise GatewayError('Ambiguous upstream tool fragment without index or identity',
                                           code='invalid_upstream_stream')
                if type(index) is not int or index < 0:
                    raise GatewayError('Invalid upstream tool index', code='invalid_upstream_stream')
                call = calls.setdefault(index, {
                    'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                if identity:
                    if call['id'] and call['id'] != identity:
                        raise GatewayError('Conflicting upstream tool identity', code='invalid_upstream_stream')
                    call['id'] = identity
                for field in ('name', 'arguments'):
                    call['function'][field] += (fragment.get('function') or {}).get(field) or ''
    if not complete or choice['finish_reason'] is None:
        raise GatewayError('Upstream SSE ended before a completed response', code='incomplete_upstream_stream')
    if calls:
        message['tool_calls'] = [calls[index] for index in sorted(calls)]
        for call in message['tool_calls']:
            if not call['id'] or not call['function']['name']:
                raise GatewayError('Incomplete upstream tool-call identity', code='invalid_upstream_stream')
            try:
                json.loads(call['function']['arguments'])
            except ValueError as exc:
                raise GatewayError('Incomplete or invalid upstream tool arguments',
                                   code='invalid_upstream_stream') from exc
    return result


def create_server(address, upstream, key_file, *, timeout=150):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200 if self.path == "/healthz" else 404)
            self.end_headers()

        def event(self, value):
            self.wfile.write(('data: ' + json.dumps(value) + '\n\n').encode())
            self.wfile.flush()

        def do_POST(self):
            started, key = time.monotonic(), ""
            audit = {}
            response_started = False
            response_id = 'resp_' + uuid.uuid4().hex

            def start_response(model):
                nonlocal response_started
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                response_started = True
                self.event({'type': 'response.created', 'response': {
                    'id': response_id, 'model': model, 'status': 'in_progress'}})

            def progress(chunk):
                if chunk is not None:
                    if chunk.get('model'):
                        audit['actual_model'] = chunk['model']
                    if any(any((part.get('delta') or {}).get(field)
                               for field in ('content', 'reasoning_content', 'tool_calls'))
                           for part in chunk.get('choices') or []):
                        audit.setdefault('first_delta_s', round(time.monotonic() - started, 3))
                # Codex receives liveness now, and complete validated tool arguments later.
                self.wfile.write(b': upstream-progress\n\n')
                self.wfile.flush()

            try:
                if self.path not in {"/responses", "/v1/responses"}:
                    raise GatewayError("Unknown endpoint", status=404)
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length))
                request, names = to_chat(body)
                audit["model"] = body["model"]
                audit["reasoning_effort"] = request.get("reasoning_effort")
                key = Path(key_file).read_text().strip()
                if not key:
                    raise ValueError("Upstream key file is empty")
                req = urllib.request.Request(upstream, json.dumps(request).encode(), {
                    "Content-Type": "application/json", "Authorization": "Bearer " + key})
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as response:
                        audit.update(upstream_headers_s=round(time.monotonic() - started, 3),
                                     upstream_content_type=response.headers.get('Content-Type'),
                                     upstream_request_id=response.headers.get('x-request-id'))
                        if 'text/event-stream' in response.headers.get('Content-Type', ''):
                            start_response(body['model'])
                            data = collect_chat_stream(response, progress)
                        else:
                            # Some compatible providers ignore the requested streaming mode.
                            data = json.load(response)
                except urllib.error.HTTPError as exc:
                    raise GatewayError(exc.read().decode()[:2000].replace(key, "[REDACTED]"), status=exc.code) from exc
                audit.update(finish_reason=(data.get("choices") or [{}])[0].get("finish_reason"),
                             usage=data.get("usage"))
                result = to_response(data, names, body["model"])
                result['id'] = response_id
                if not response_started:
                    start_response(result['model'])
                for item in result['output']:
                    self.event({'type': 'response.output_item.done', 'item': item})
                self.event({'type': 'response.completed', 'response': result})
                audit["status"] = 200
            except (BrokenPipeError, ConnectionResetError):
                audit["status"] = "client_disconnected"
            except Exception as exc:
                status = exc.status if isinstance(exc, GatewayError) else 400 if isinstance(exc, (ValueError, KeyError)) else 502
                message = str(exc).replace(key, "[REDACTED]") if key else str(exc)
                error = {"message": message, "code": getattr(exc, "code", "gateway_error"),
                         "details": getattr(exc, "details", None)}
                if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                    status, error["code"] = 504, "upstream_timeout"
                error = json.loads(json.dumps(error).replace(key, '[REDACTED]')) if key else error
                audit.update(status=status, error=error)
                try:
                    if response_started:
                        self.event({'type': 'error', **error})
                        self.event({'type': 'response.failed', 'response': {
                            'id': response_id, 'status': 'failed', 'error': error}})
                    else:
                        self.send_response(status)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({"error": error}).encode())
                except OSError:
                    pass
            finally:
                audit["elapsed_s"] = round(time.monotonic() - started, 3)
                print(json.dumps(audit), file=sys.stderr, flush=True)

    return http.server.ThreadingHTTPServer(address, Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, help="Full Chat Completions endpoint URL")
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19154)
    parser.add_argument("--timeout", type=float, default=150)
    args = parser.parse_args()
    server = create_server(("127.0.0.1", args.port), args.upstream, args.key_file,
                           timeout=args.timeout)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
