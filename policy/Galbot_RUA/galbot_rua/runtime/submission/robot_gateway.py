"""Experimental per-episode backend transport; not yet an exploration launcher.

The trusted side receives one preconnected socket, never a listening address.
Its explicit allowlists are mandatory. Responses still require an independent
RGB/observation audit before this transport can be used for exploration.
"""
from __future__ import annotations

import base64
import json
import queue
import socket
import struct
import threading
from typing import Any

MAX_FRAME = 64 * 1024 * 1024


def _read_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        data = sock.recv(size - len(chunks))
        if not data:
            raise EOFError('gateway closed')
        chunks.extend(data)
    return bytes(chunks)


def _recv(sock: socket.socket) -> Any:
    size = struct.unpack('!I', _read_exact(sock, 4))[0]
    if not 0 < size <= MAX_FRAME:
        raise ValueError('invalid frame size')
    return json.loads(_read_exact(sock, size))


def _send(sock: socket.socket, value: Any) -> None:
    data = json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
    if not 0 < len(data) <= MAX_FRAME:
        raise ValueError('invalid frame size')
    sock.sendall(struct.pack('!I', len(data)) + data)


def _read_replies(sock: socket.socket, replies: queue.SimpleQueue[Any]) -> None:
    """Keep frame reads off the main thread so a cell timeout cannot discard a partial frame."""
    try:
        while True:
            replies.put(_recv(sock))
    except Exception as exc:
        replies.put(exc)


class BackendProxy:
    """Backend interface on a connected socket owned by one worker."""
    def __init__(self, sock: socket.socket):
        self._socket = sock
        self._lock = threading.Lock()
        self._seq = 0
        self._replies: queue.SimpleQueue[Any] = queue.SimpleQueue()
        threading.Thread(
            target=_read_replies, args=(sock, self._replies), daemon=True,
            name='galbot-gateway-reader',
        ).start()

    def _disconnect(self) -> None:
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._socket.close()

    def _call(self, op: str, **kwargs: Any) -> Any:
        with self._lock:
            self._seq += 1
            req_id = self._seq
            try:
                _send(self._socket, {'req_id': req_id, 'op': op, **kwargs})
            except OSError:
                # An interrupted write may have sent part or all of a motion. Never retry it.
                self._disconnect()
                raise
            while True:
                response = self._replies.get()
                if isinstance(response, Exception):
                    self._disconnect()
                    raise response
                if (not isinstance(response, dict) or set(response) != {'ok', 'value', 'req_id'}
                        or type(response['ok']) is not bool or type(response['req_id']) is not int
                        or response['req_id'] < 1):
                    self._disconnect()
                    raise RuntimeError('invalid gateway response')
                if response['req_id'] < req_id:
                    # A previous cell stopped waiting while its tool was still running.
                    continue
                if response['req_id'] != req_id:
                    self._disconnect()
                    raise RuntimeError('gateway response out of order')
                break
        if response['ok'] is not True:
            if op == 'execute_tool' and response['value'] == 'native_episode_ended':
                from galbot_rua.runtime._backend import EpisodeFinished
                raise EpisodeFinished('native_episode_ended')
            raise RuntimeError('robot gateway refused or failed')
        return response['value']

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        return self._call('execute_tool', name=name, arguments=input_dict)

    def artifact(self, name: str, step: int = -1) -> bytes:
        return base64.b64decode(self._call('artifact', name=name, step=step), validate=True)

    def solved(self) -> bool:
        return self._call('solved')

    def env_steps(self) -> int | None:
        return self._call('env_steps')

    def cancel(self) -> None:
        self._call('cancel')


def serve(sock: socket.socket, backend: Any, *, tools: frozenset[str],
          artifacts: frozenset[str]) -> None:
    """Serve a single connection until EOF; never expose exception details."""
    if not tools or not artifacts or any(not isinstance(x, str) or not x or '/' in x
                                         for x in tools | artifacts):
        raise ValueError('explicit nonempty tool and artifact allowlists required')
    last_req_id = 0
    while True:
        try:
            request = _recv(sock)
        except EOFError:
            return
        authorized_tool = False
        tag: dict[str, int] = {}
        try:
            if not isinstance(request, dict):
                raise ValueError('invalid request')
            # Legacy clients omit IDs. Once a connection uses IDs, do not permit
            # unnumbered calls or a repeated request to dispatch another motion.
            if 'req_id' in request:
                req_id = request.pop('req_id')
                if type(req_id) is not int or req_id < 1:
                    raise ValueError('invalid request ID')
                tag['req_id'] = req_id
                if req_id <= last_req_id:
                    raise ValueError('duplicate or out-of-order request')
                last_req_id = req_id
            elif last_req_id:
                raise ValueError('missing request ID')
            op = request.get('op')
            if op == 'execute_tool' and set(request) == {'op', 'name', 'arguments'}:
                if request['name'] not in tools or not isinstance(request['arguments'], dict):
                    raise ValueError('tool denied')
                authorized_tool = True
                value = backend.execute_tool(request['name'], request['arguments'])
                value = getattr(value, 'result', value)
            elif op == 'artifact' and set(request) == {'op', 'name', 'step'}:
                if request['name'] not in artifacts or type(request['step']) is not int:
                    raise ValueError('artifact denied')
                value = base64.b64encode(backend.artifact(request['name'], step=request['step'])).decode('ascii')
            elif op in ('solved', 'env_steps', 'cancel') and set(request) == {'op'}:
                value = getattr(backend, op)()
            else:
                raise ValueError('operation denied')
            reply = {**tag, 'ok': True, 'value': value}
        except Exception:
            # Motion can cross the native terminal condition during a
            # primitive. Preserve that terminal signal, never exception details.
            ended = False
            if authorized_tool:
                try: ended = backend.solved() is True
                except Exception: pass
            reply = {**tag, 'ok': False, 'value': 'native_episode_ended' if ended else None}
        try:
            _send(sock, reply)
        except (TypeError, ValueError, OverflowError):
            # Payload encoding failed before writing any bytes.
            _send(sock, {**tag, 'ok': False, 'value': None})
