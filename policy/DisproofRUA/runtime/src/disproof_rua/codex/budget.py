"""Per-run request limits and a traced Responses HTTP relay."""
from __future__ import annotations

from contextlib import contextmanager
import http.server
import json
import socket
import threading
import time

import httpx

from disproof_rua.settings import Settings
from disproof_rua.utils import Tracer
from .credentials import CredentialsExhausted, EXHAUSTION_CODES, KeyPool, usage_cost


class BudgetExceeded(RuntimeError):
    pass


def relocate_tool_images(inputs: list[dict]) -> list[dict]:
    """Expose tool images to providers that only decode user-message images.

    Keep parallel tool replies together, then attach their images with call IDs.
    Text replies, image bytes, and the original input history remain unchanged.
    """
    messages, pending_images = [], []
    for item in inputs:
        is_reply = item.get('type') in {'function_call_output', 'custom_tool_call_output'}
        if not is_reply:
            messages.extend(pending_images)
            pending_images.clear()
        output = item.get('output')
        if is_reply and isinstance(output, list):
            images = [part for part in output if part.get('type') == 'input_image']
            if images:
                remaining = [part for part in output if part.get('type') != 'input_image']
                messages.append({**item, 'output': remaining or 'Image attached in the following message.'})
                pending_images.append({'role': 'user', 'content': [
                    {'type': 'input_text', 'text': f"Image output from tool call {item['call_id']} (tool data):"},
                    *images,
                ]})
                continue
        messages.append(item)
    return messages + pending_images


class BudgetGateway:
    def __init__(self, settings: Settings, *, trace: Tracer | None = None):
        if not settings.enabled:
            raise RuntimeError("This provider is disabled; explicit re-enablement is required before inference")
        self.settings = settings
        self.native_auth = settings.codex_auth_file is not None
        # Native login tokens stay local and are forwarded only to OpenAI.
        self.upstream = 'https://chatgpt.com/backend-api/codex' if self.native_auth else settings.base_url.rstrip('/')
        self.trace = trace or Tracer(settings.api_key)
        self.pool = KeyPool(settings.api_key_pool) if settings.api_key_pool else None
        if self.pool:
            self.trace.secret = self.pool.secrets
        self._usage_ids: set[str] = set()
        self.requests = 0
        self.model_time_s = 0.0
        self._request_starts: dict[int, float] = {}
        self.exhausted = False
        self._lock = threading.Lock()
        self._closed = False
        self._clients: set[httpx.Client] = set()
        self._connections: set[socket.socket] = set()
        self.rejections = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                request_id, response_started = None, False
                payload = None
                with owner._lock:
                    if owner._closed:
                        return
                    owner._connections.add(self.connection)
                try:
                    body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    payload = json.loads(body)
                    if settings.max_output_tokens is not None:
                        payload["max_output_tokens"] = settings.max_output_tokens
                    if settings.tool_images_as_user_messages and isinstance(payload.get('input'), list):
                        payload['input'] = relocate_tool_images(payload['input'])
                    with owner.client() as client:
                        attempts = len(owner.pool.order) if owner.pool else 1
                        for _ in range(attempts):
                            key_id, key = owner.pool.current() if owner.pool else ('single', settings.api_key)
                            headers = {"Authorization": "Bearer " + key}
                            if owner.native_auth:
                                key_id = 'local_chatgpt'
                                if not self.headers.get('Authorization', '').startswith('Bearer '):
                                    raise ValueError('The local Codex request has no native bearer token')
                                headers = {name: value for name, value in self.headers.items()
                                           if name.lower() not in {'host', 'content-length', 'connection',
                                                                   'transfer-encoding', 'proxy-authorization'}}
                            suffix = self.path.removeprefix('/v1') if owner.native_auth else '/responses'
                            if suffix.split('?', 1)[0] not in {'/responses', '/responses/compact'}:
                                raise ValueError('Unsupported model request endpoint')
                            request_id = owner.reserve_request()
                            owner.trace.write("provider", "request", {
                                "model": payload.get("model"), "max_output_tokens": settings.max_output_tokens,
                                "path": self.path}, request_id=request_id)
                            if owner.pool:
                                owner.trace.write('provider', 'key_selected', {'key_id': key_id}, request_id=request_id)
                            with client.stream("POST", owner.upstream + suffix,
                                               headers=headers, content=body if owner.native_auth else None,
                                               json=None if owner.native_auth else payload) as response:
                                if owner._closed:
                                    return
                                if owner.pool and response.status_code in (402, 429):
                                    response.read()
                                    try:
                                        error = response.json().get('error') or {}
                                    except ValueError:
                                        error = {}
                                    code = error.get('code') if isinstance(error, dict) else None
                                    if code in EXHAUSTION_CODES:
                                        owner.pool.exhaust(key_id, code)
                                        owner.trace.write('provider', 'key_exhausted', {
                                            'key_id': key_id, 'code': code}, request_id=request_id)
                                        owner.finish_request(request_id)
                                        request_id = None
                                        continue  # No response bytes or robot actions have been replayed.
                                self.send_response(response.status_code)
                                self.send_header("Content-Type", response.headers.get("content-type", "application/json"))
                                if "retry-after" in response.headers:
                                    self.send_header("Retry-After", response.headers["retry-after"])
                                self.end_headers()
                                response_started = True
                                owner.trace.write("provider", "response_start", {"status": response.status_code},
                                                  request_id=request_id)
                                for line in response.iter_lines():
                                    if owner._closed:
                                        return
                                    owner.process_stream_event(line, payload, key_id, request_id)
                                    forwarded = owner.trace.redact(line) if response.status_code >= 400 else line
                                    self.wfile.write((forwarded + "\n").encode())
                                    self.wfile.flush()
                                return
                        raise CredentialsExhausted('api_key_pool_exhausted: every configured account is exhausted')
                except CredentialsExhausted as exc:
                    if owner._closed:
                        return
                    owner.rejections.append('api_key_pool_exhausted')
                    owner.trace.write('provider', 'pool_exhausted', {'error': str(exc)})
                    self.send_response(503)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({'error': {'code': 'api_key_pool_exhausted',
                        'type': 'provider_unavailable', 'message': str(exc)}}).encode())
                except (BudgetExceeded, ValueError) as exc:
                    if owner._closed:
                        return
                    owner.rejections.append(str(exc))
                    owner.trace.write("provider", "rejected_request", {"error": str(exc)},
                                      request_id=request_id)
                    self.send_response(429 if isinstance(exc, BudgetExceeded) else 400)
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": {"message": str(exc)}}).encode())
                except Exception as exc:
                    if owner._closed:
                        return
                    owner.rejections.append(type(exc).__name__)
                    error = {"error": {"code": "provider_transport_error",
                                       "message": owner.trace.redact(f"{type(exc).__name__}: {exc}")}}
                    owner.trace.write("provider", "transport_error", error,
                                      request_id=request_id)
                    if response_started:
                        return  # Preserve partial SSE; do not append a second HTTP status line.
                    try:
                        self.send_response(502)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps(error).encode())
                    except OSError:
                        pass
                finally:
                    owner.finish_request(request_id)
                    with owner._lock:
                        owner._connections.discard(self.connection)

        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @contextmanager
    def client(self):
        with httpx.Client(timeout=httpx.Timeout(self.settings.provider_read_timeout_s, connect=20)) as client:
            with self._lock:
                if self._closed:
                    raise RuntimeError('Case relay is closed')
                self._clients.add(client)
            try:
                yield client
            finally:
                with self._lock:
                    self._clients.discard(client)

    def reserve_request(self) -> int:
        # Count attempts before forwarding, including failed provider requests.
        with self._lock:
            if self._closed:
                raise BudgetExceeded('Case relay is closed')
            limit = self.settings.max_requests
            if limit is not None and self.requests >= limit:
                self.exhausted = True
                raise BudgetExceeded(f"Request budget reached: case={self.requests}/{self.settings.max_requests}")
            self.requests += 1
            self._request_starts[self.requests] = time.monotonic()
            return self.requests

    def finish_request(self, request_id: int | None):
        if request_id is None:
            return
        with self._lock:
            started = self._request_starts.pop(request_id, None)
            if started is not None:
                ended = time.monotonic()
                self.model_time_s += ended - started
                self.trace.write('provider', 'request_timing',
                    {'started_s': started, 'ended_s': ended}, request_id=request_id)

    def process_stream_event(self, line: str, payload: dict, key_id: str, request_id: int):
        if not line.startswith('data:') or not any(marker in line for marker in ('"usage"', '"error"', '"response.failed"')):
            return
        try:
            event = json.loads(line[5:].strip())
        except ValueError:
            return
        response = event.get('response') or {}
        error = event.get('error') or response.get('error')
        if event.get('type') == 'error' and not error:
            error = event
        if isinstance(error, dict):
            code = error.get('code') or error.get('type')
            self.trace.write('provider', 'stream_error', {
                'key_id': key_id, 'code': code, 'message': error.get('message')}, request_id=request_id)
            if self.pool and code in EXHAUSTION_CODES:
                self.pool.exhaust(key_id, code)
                self.trace.write('provider', 'key_exhausted', {
                    'key_id': key_id, 'code': code, 'source': 'sse'}, request_id=request_id)
                # Do not splice a second response into a partially delivered stream.
                # The client's existing same-thread recovery retries using the new key.
                raise httpx.ReadError('API account exhausted; recover this same episode with the next key')
            if code in {'rate_limit_exceeded', 'rate_limit_error', 'slow_down'}:
                raise httpx.ReadError('Temporary API rate limit; retry this same account without resetting the episode')
        usage, response_id = response.get('usage'), response.get('id')
        if not isinstance(usage, dict) or not response_id:
            return
        with self._lock:
            if self._closed or response_id in self._usage_ids:
                return
            self._usage_ids.add(response_id)
            cost = None if self.native_auth else usage_cost(response.get('model', payload.get('model', '')), usage,
                                                           payload, response.get('service_tier'))
            if self.pool:
                self.pool.record_usage(key_id, response_id, usage, cost)
            self.trace.write('provider', 'usage', {'key_id': key_id,
                'response_id': response_id, 'model': response.get('model'),
                'service_tier': response.get('service_tier'), 'usage': usage,
                'estimated_usd': cost,
                'pricing': 'chatgpt_subscription' if self.native_auth else 'openai_public_20261030'}, request_id=request_id)

    def __enter__(self):
        try:
            self.thread.start()
        except Exception:
            self.server.server_close()
            raise
        return self

    @property
    def url(self) -> str:
        return f'http://127.0.0.1:{self.server.server_address[1]}/v1'

    def __exit__(self, *args):
        # Closing a case also cancels in-flight upstream streams.
        with self._lock:
            self._closed = True
            stopped = time.monotonic()
            self.model_time_s += sum(stopped - started for started in self._request_starts.values())
            for request_id, started in self._request_starts.items():
                self.trace.write('provider', 'request_timing',
                                 {'started_s': started, 'ended_s': stopped}, request_id=request_id)
            self._request_starts.clear()
            clients = list(self._clients)
            connections = list(self._connections)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for client in clients:
            client.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.trace.write("provider", "summary", {"rejections": self.rejections,
            "requests": self.requests, "outgoing_overrides": {
                "max_output_tokens": self.settings.max_output_tokens}})
