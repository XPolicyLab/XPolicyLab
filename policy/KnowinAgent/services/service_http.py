"""ASGI middleware enforcing a hard upper bound on HTTP request body sizes."""

from __future__ import annotations


class BoundedRequestBody:
    """Rejects requests whose Content-Length or streamed body exceeds ``max_bytes`` with HTTP 413."""

    def __init__(self, app, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = int(max_bytes)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        raw_len = headers.get(b"content-length")
        if raw_len is not None:
            try:
                if int(raw_len.decode("ascii")) > self.max_bytes:
                    await self._send_413(send)
                    return
            except ValueError:
                pass

        seen = 0
        exceeded = False

        async def bounded_receive():
            nonlocal seen, exceeded
            msg = await receive()
            if msg.get("type") == "http.request":
                chunk = msg.get("body", b"")
                seen += len(chunk)
                if seen > self.max_bytes:
                    exceeded = True
                    raise _BodyTooLarge()
            return msg

        try:
            await self.app(scope, bounded_receive, send)
        except _BodyTooLarge:
            if exceeded:
                await self._send_413(send)

    @staticmethod
    async def _send_413(send) -> None:
        body = b'{"detail":"request body exceeds byte limit"}'
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class _BodyTooLarge(Exception):
    pass
