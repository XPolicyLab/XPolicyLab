"""Shared serialization, session files and thread-safe JSONL tracing."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, TextIO
import json
import re
import threading
import time

import numpy as np


def public_value(value: Any) -> Any:
    """Model-facing values omit pixel arrays; images are sent separately."""
    if isinstance(value, Path):
        return str(value)
    if callable(getattr(value, "to_dict", None)):
        return value.to_dict()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: public_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): public_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [public_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path: Path, value: Any) -> None:
    """Write a complete JSON value before replacing its destination."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(public_value(value), indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


class Tracer:
    def __init__(self, secret: str | tuple[str, ...] = "", *, stream: TextIO | None = None,
                 journal: TextIO | None = None, compact: bool = False):
        self.secret = secret
        self.stream = stream
        self.journal = journal
        self.records: list[str] = []
        self.compact = compact
        self.action_counts: Counter[str] = Counter()
        self.action_statuses: Counter[str] = Counter()
        self.provider_statuses: Counter[str] = Counter()
        self.usage: Counter[str] = Counter()
        self.errors: list[dict] = []
        self.episode: dict | None = None
        self.robotics_time_s = 0.0
        self.request_limit_reached = False
        self.agent_commands: Counter[str] = Counter()
        self.recovery_wait_s = 0.0
        self._lock = threading.Lock()

    def summary(self) -> dict:
        """Small counters and the final native result, without observations or code."""
        with self._lock:
            return {'episode': self.episode, 'action_counts': dict(self.action_counts),
                    'action_statuses': dict(self.action_statuses),
                    'provider_statuses': dict(self.provider_statuses), 'usage': dict(self.usage),
                    'robotics_time_s': self.robotics_time_s, 'errors': list(self.errors),
                    'request_limit_reached': self.request_limit_reached,
                    'agent_commands': dict(self.agent_commands), 'recovery_wait_s': self.recovery_wait_s}

    def redact(self, value: str) -> str:
        secrets = (self.secret,) if isinstance(self.secret, str) else self.secret
        for secret in secrets:
            if secret:
                value = value.replace(secret, '[REDACTED]')
        return value

    def write(self, source: str, kind: str, payload: Any, *, request_id: int | None = None) -> None:
        record = {"source": source, "kind": kind, "time": time.time(), "payload": payload}
        if request_id is not None:
            record["request_id"] = request_id
        self.record(record)

    @contextmanager
    def span(self, source: str, kind: str):
        """Time a synchronous operation, including failed or interrupted work."""
        started = time.monotonic()
        try:
            yield
        finally:
            self.write(source, kind, {'started_s': started, 'ended_s': time.monotonic()})

    def timings(self) -> dict[str, float | None]:
        """Partition the active task using same-host monotonic intervals."""
        spans: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for line in self.records:
            event = json.loads(line)
            if event.get('clock_domain') is not None:
                continue  # Preserve remote intervals, but never combine unrelated monotonic clocks.
            if event['kind'] in {'task_timing', 'request_timing', 'robotics_timing'}:
                payload = event['payload']
                spans.setdefault((event['source'], event['kind']), []).append(
                    (payload['started_s'], payload['ended_s']))
        tasks = spans.get(('harness', 'task_timing'))
        if not tasks:
            return {}
        start, end = tasks[-1]
        model = spans.get(('provider', 'request_timing'), [])
        robotics = spans.get(('runtime', 'robotics_timing'), [])

        def covered(intervals):
            total, cursor = 0.0, start
            for left, right in sorted(intervals):
                left, right = max(start, left), min(end, right)
                total += max(0.0, right - max(cursor, left))
                cursor = max(cursor, right)
            return total

        model_s, robotics_s = covered(model), covered(robotics)
        occupied_s = covered(model + robotics)
        return {'task_time_s': end - start, 'model_time_s': model_s,
                'robotics_time_s': robotics_s,
                'agent_tools_time_s': max(0.0, end - start - occupied_s),
                'model_robotics_overlap_s': max(0.0, model_s + robotics_s - occupied_s)}

    def record(self, record: dict) -> None:
        """Freeze an event in memory, or send it to the parent's pipe."""
        def redacted(value):
            if isinstance(value, str):
                return self.redact(value)
            if isinstance(value, dict):
                return {redacted(key): redacted(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [redacted(item) for item in value]
            return value
        with self._lock:
            source, kind = record['source'], record['kind']
            payload: Any = record.get('payload')
            if source == 'app_server' and kind == 'event' and payload.get('method') == 'item/completed':
                item = payload['params']['item']
                if item.get('type') == 'imageView':
                    self.agent_commands['image_views'] += 1
                if item.get('type') == 'commandExecution':
                    self.agent_commands['completed'] += 1
                    if re.search(r'\b(?:pip|uv\s+pip|conda)\s+install\b', item.get('command', '')):
                        self.agent_commands['dependency_install'] += 1
                    if 'ModuleNotFoundError' in (item.get('aggregatedOutput') or ''):
                        self.agent_commands['missing_module'] += 1
            if source == 'harness' and kind == 'model_recovery':
                self.recovery_wait_s += payload.get('delay_s', 0.)
            if source == 'runtime' and kind == 'episode':
                self.episode = redacted(payload)
            if source == 'runtime' and kind == 'action':
                if payload.get('device') and payload.get('name'):
                    self.action_counts[payload['device'] + '.' + payload['name']] += 1
                result = payload.get('result')
                if isinstance(result, dict) and result.get('status'):
                    self.action_statuses[result['status']] += 1
            if source == 'runtime' and kind == 'robotics_timing':
                self.robotics_time_s += max(0., payload['ended_s'] - payload['started_s'])
            if source == 'provider' and kind == 'response_start':
                self.provider_statuses[str(payload['status'])] += 1
            if source == 'provider' and kind == 'usage':
                usage = payload.get('usage') or {}
                for name in ('input_tokens', 'output_tokens', 'total_tokens'):
                    value = usage.get(name)
                    if isinstance(value, int):
                        self.usage[name] += value
                cached = (usage.get('input_tokens_details') or {}).get('cached_tokens', 0)
                if isinstance(cached, int):
                    self.usage['cached_input_tokens'] += cached
            error = payload.get('error') if isinstance(payload, dict) else None
            if source == 'provider' and kind == 'rejected_request' and str(error).startswith('Request budget reached:'):
                self.request_limit_reached = True
            if error or kind in {'transport_error', 'rejected_request', 'stream_error'}:
                self.errors.append({'source': source, 'kind': kind,
                                    'error': redacted(error or payload)})
                self.errors = self.errors[-10:]
            if self.compact:
                if source == 'runtime' and kind == 'action' and self.stream is not None:
                    # Keep live action counters correct on the parent without
                    # serializing point clouds, masks, poses or arguments.
                    result = payload.get('result')
                    record = {**record, 'payload': {
                        'device': payload.get('device'), 'name': payload.get('name'),
                        'kind': payload.get('kind'), 'error': error,
                        'result': {'status': result.get('status')} if isinstance(result, dict) else None}}
                elif kind not in {'episode', 'native_score', 'task_timing', 'request_timing', 'robotics_timing', 'remote_summary'}:
                    return
            encoded = json.dumps(redacted(record), ensure_ascii=False, allow_nan=False)
            if self.journal is not None:
                self.journal.write(encoded + '\n')
                self.journal.flush()
            if self.stream is None:
                self.records.append(encoded)
            else:
                try:
                    self.stream.write(encoded + "\n")
                    self.stream.flush()
                except (BrokenPipeError, ConnectionResetError):
                    if self.journal is None:
                        raise
                    self.stream = None  # The journal survives a disconnected relay.

    def save(self, path: Path) -> None:
        """Called by the launcher only after the case has ended."""
        with self._lock:
            path.write_text(''.join(line + '\n' for line in self.records), encoding='utf-8')
