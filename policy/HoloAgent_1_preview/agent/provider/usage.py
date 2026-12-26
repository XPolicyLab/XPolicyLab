"""Planner token accounting from upstream attempts, before wire conversion."""
from __future__ import annotations

import json
from collections.abc import Iterable

from .protocols.sse import decode_events


FIELDS = ('input_tokens', 'output_tokens', 'total_tokens', 'cache_write_tokens',
          'cache_read_tokens', 'reasoning_tokens')


def _count(mapping: dict, *keys: str) -> int | None:
    for key in keys:
        value = mapping.get(key)
        if type(value) is int and value >= 0:
            return value
    return None


def attempt_usage(body: bytes, protocol: str) -> dict[str, int]:
    try:
        packets = [json.loads(body)]
    except (ValueError, UnicodeError):
        packets, _ = decode_events(body) or ([], False)
    usage = {}
    for packet in packets:
        if not isinstance(packet, dict):
            continue
        for item in (packet, packet.get('response'), packet.get('message')):
            if isinstance(item, dict) and isinstance(item.get('usage'), dict):
                usage.update(item['usage'])
    if not usage:
        return {}
    details = usage.get('input_tokens_details') or usage.get('prompt_tokens_details')
    output_details = usage.get('output_tokens_details') or usage.get('completion_tokens_details')
    details = details if isinstance(details, dict) else {}
    output_details = output_details if isinstance(output_details, dict) else {}
    read = _count(details, 'cached_tokens')
    if read is None:
        read = _count(usage, 'cache_read_input_tokens', 'prompt_cache_hit_tokens', 'cached_tokens')
    write = _count(details, 'cache_write_tokens')
    if write is None:
        write = _count(usage, 'cache_creation_input_tokens')
    inputs = _count(usage, 'input_tokens', 'prompt_tokens')
    if protocol == 'messages' and inputs is not None:
        inputs += (read or 0) + (write or 0)
    outputs = _count(usage, 'output_tokens', 'completion_tokens')
    total = _count(usage, 'total_tokens')
    if total is None and inputs is not None and outputs is not None:
        total = inputs + outputs
    counts = dict(input_tokens=inputs, output_tokens=outputs, total_tokens=total,
                  cache_read_tokens=read, cache_write_tokens=write,
                  reasoning_tokens=_count(output_details, 'reasoning_tokens'))
    return {key: value for key, value in counts.items() if value is not None}


def summarize_usage(records: Iterable[dict]) -> dict:
    attempts = [attempt.get('token_usage') or {} for record in records
                for attempt in record.get('provider_attempts', ())]
    reported = {key: sum(key in attempt for attempt in attempts) for key in FIELDS}
    return {**{key: sum(attempt.get(key, 0) for attempt in attempts) if reported[key] else None
               for key in FIELDS}, 'attempts': len(attempts), 'reported_attempts': reported}
