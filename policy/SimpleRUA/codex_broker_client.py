"""Client helper for delegating SimpleRUA MCP episodes to the local Codex CLI Broker."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any
import urllib.error
import urllib.request


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_json_retry(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
    max_wait_s: float = 90.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + max_wait_s
    last_exc: Exception | None = None
    attempt = 0
    while True:
        attempt += 1
        try:
            return _http_json(url, method=method, payload=payload, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404):
                raise
            last_exc = exc
        except Exception as exc:
            last_exc = exc
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Codex broker request failed after {attempt} attempts ({url}): {last_exc}") from last_exc
        time.sleep(min(3.0, 0.5 * attempt))


def run_codex_broker_episode(
    *,
    broker_url: str,
    mcp_url: str,
    prompt: str,
    system_prompt: str,
    output_dir: Path,
    model: str,
    reasoning_effort: str,
    max_wall_seconds: float,
    task_name: str,
    stop_event: threading.Event,
) -> dict[str, Any]:
    base = broker_url.rstrip("/")
    host = socket.gethostname()
    gpu_id = os.environ.get("RUI_ENV_GPU_ID", "0")
    episode_id = f"{host}_gpu{gpu_id}_{output_dir.name}"
    start_payload = {
        "episode_id": episode_id,
        "mcp_url": mcp_url,
        "system_prompt": system_prompt,
        "user_prompt": prompt,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_wall_seconds": max_wall_seconds,
        "task_name": task_name,
        "host": host,
        "gpu_id": gpu_id,
    }
    started = _http_json_retry(f"{base}/start_episode", method="POST", payload=start_payload, timeout=30.0, max_wait_s=90.0)
    job_id = str(started["job_id"])

    cancel_sent = False
    stop_seen_at: float | None = None
    t0 = time.monotonic()
    while True:
        st = _http_json_retry(f"{base}/status/{job_id}", method="GET", timeout=20.0, max_wait_s=90.0)
        status = str(st.get("status") or "")
        if status != "running":
            break
        if stop_event.is_set():
            if stop_seen_at is None:
                stop_seen_at = time.monotonic()
            # Give Codex up to 8s to read episode_over=true and emit final turn.completed naturally
            if not cancel_sent and (time.monotonic() - stop_seen_at >= 25.0):
                cancel_sent = True
                try:
                    _http_json_retry(f"{base}/cancel/{job_id}", method="POST", payload={}, timeout=15.0, max_wait_s=20.0)
                except Exception:
                    pass
            elif cancel_sent and (time.monotonic() - stop_seen_at >= 40.0):
                break
        elif time.monotonic() - t0 > max_wall_seconds + 30.0:
            if not cancel_sent:
                cancel_sent = True
                try:
                    _http_json_retry(f"{base}/cancel/{job_id}", method="POST", payload={}, timeout=15.0, max_wait_s=20.0)
                except Exception:
                    pass
            break
        time.sleep(1.5)

    res = _http_json_retry(f"{base}/result/{job_id}", method="GET", timeout=60.0, max_wait_s=90.0)
    events = res.get("events") or []

    # Persist sanitized codex-events.jsonl, messages.json, and raw_api_qa.v1 api-raw-qa.jsonl
    with (output_dir / "codex-events.jsonl").open("w", encoding="utf-8") as ef:
        for ev in events:
            ef.write(json.dumps(ev, ensure_ascii=False) + "\n")

    qa_record = {
        "schema": "raw_api_qa.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "transport": "local_codex_cli_mcp",
        "job_id": job_id,
        "episode_id": episode_id,
        "task_name": task_name,
        "ok": res.get("status") in ("done", "cancelled"),
        "status": res.get("status"),
        "latency_s": res.get("elapsed_s"),
        "request": {
            "model": model,
            "reasoning_effort": reasoning_effort,
            "mcp_url": mcp_url,
            "system_prompt": system_prompt,
            "user_prompt": prompt,
        },
        "response": {
            "final_text": res.get("final_text", ""),
            "turns": res.get("turns", 0),
            "tool_calls": res.get("tool_calls", 0),
            "usage": res.get("usage", {}),
            "returncode": res.get("returncode"),
            "events_count": len(events),
        },
        "error": res.get("error"),
    }
    with (output_dir / "api-raw-qa.jsonl").open("a", encoding="utf-8") as qf:
        qf.write(json.dumps(qa_record, ensure_ascii=False) + "\n")

    (output_dir / "messages.json").write_text(
        json.dumps(
            {
                "transport": "local_codex_cli_mcp",
                "job_id": job_id,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "system_prompt": system_prompt,
                "user_prompt": prompt,
                "final_text": res.get("final_text", ""),
                "events": events,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if res.get("status") == "error" and not stop_event.is_set():
        raise RuntimeError(str(res.get("error") or f"Codex broker failed (rc={res.get('returncode')})"))

    return {
        "harness": "local_codex_cli_mcp",
        "job_id": job_id,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "turns": res.get("turns", 0),
        "tool_calls": res.get("tool_calls", 0),
        "usage": res.get("usage", {}),
        "wall_seconds": res.get("elapsed_s"),
        "final_text": res.get("final_text", ""),
        "status": res.get("status"),
    }
