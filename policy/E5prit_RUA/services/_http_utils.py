"""Stdlib HTTP helpers for local perception and 4D-WAM services."""

from __future__ import annotations

from email.parser import BytesParser
from email.policy import default as default_email_policy
import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def send_json(handler: Any, status: int, data: dict[str, Any]) -> None:
    raw = json.dumps(data, allow_nan=False).encode("utf-8")
    handler.send_response(int(status))
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def send_bytes(
    handler: Any,
    status: int,
    payload: bytes,
    *,
    content_type: str = "application/octet-stream",
    extra_headers: dict[str, str] | None = None,
) -> None:
    handler.send_response(int(status))
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(payload)))
    if extra_headers:
        for key, value in extra_headers.items():
            handler.send_header(key, str(value))
    handler.end_headers()
    handler.wfile.write(payload)


def read_bounded_body(handler: Any, max_bytes: int) -> bytes:
    raw_len = handler.headers.get("Content-Length")
    try:
        length = int(raw_len) if raw_len is not None else 0
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid Content-Length header") from exc
    if length <= 0:
        raise ValueError("empty request body")
    if length > max_bytes:
        raise OverflowError(f"request body {length} exceeds limit {max_bytes}")
    body = handler.rfile.read(length)
    if len(body) != length:
        raise ValueError("truncated request body")
    return body


def parse_multipart_form(content_type: str, raw_body: bytes) -> tuple[dict[str, str], dict[str, bytes]]:
    """Parse multipart/form-data using stdlib email parser without third-party dependencies."""
    ctype = str(content_type or "")
    if not ctype.lower().startswith("multipart/form-data"):
        raise ValueError("expected multipart/form-data Content-Type")
    header = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=default_email_policy).parsebytes(header + raw_body)
    if not msg.is_multipart():
        raise ValueError("malformed multipart/form-data body")
    fields: dict[str, str] = {}
    files: dict[str, bytes] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="Content-Disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True)
        if payload is None:
            payload = b""
        if filename is not None:
            if name in files:
                raise ValueError(f"duplicated file field {name!r}")
            files[name] = payload
        else:
            if name in fields:
                raise ValueError(f"duplicated form field {name!r}")
            fields[name] = payload.decode("utf-8")
    return fields, files
