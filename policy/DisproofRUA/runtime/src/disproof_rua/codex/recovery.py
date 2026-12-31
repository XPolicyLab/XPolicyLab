"""Shared error classification; recovery never grants a new episode budget."""
import json
from typing import Any


TRANSIENT_UPSTREAM_STATUSES = {429, 500, 502, 503, 504, 520, 522, 524}
TRANSIENT_RETRY_DELAYS_S = (5., 15., 30., 60., 60., 60.)


def recovery_delays(error: Any) -> tuple[float, ...]:
    """Return the permitted consecutive retry delays, or no recovery schedule."""
    pending, messages, codes, statuses = [error], [], set(), set()
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            codes.add(str(value.get('code', '')))
            codes.add(str(value.get('codexErrorInfo', '')))
            statuses.add(str(value.get('httpStatusCode', '')))
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, str):
            messages.append(value)
            try:
                nested = json.loads(value)
            except ValueError:
                continue
            if isinstance(nested, (dict, list)):
                pending.append(nested)
    text = ' '.join(messages).lower()
    if (statuses.intersection({'401', '403', '404'}) or codes.intersection({'401', '403'})
            or any(marker in text for marker in (
                'request budget reached:', 'insufficient_quota', 'quota_exceeded',
                'invalid_api_key', 'authentication_error', 'permission_denied', 'billing_hard_limit'))):
        return ()
    if 'api_key_pool_exhausted' in text or 'credit_balance_exhausted' in text:
        return ()
    if ('output_token_limit' in text or '1210' in codes
            or ('1210' in text and 'invalid api parameter' in text)):
        return (0., 0.)
    if statuses.intersection({'400', '422'}):
        return ()
    if (codes.intersection({'serverOverloaded', 'internalServerError'})
            or statuses.intersection(str(status) for status in TRANSIENT_UPSTREAM_STATUSES)):
        return TRANSIENT_RETRY_DELAYS_S
    if any(marker in text for marker in (
        'stream disconnected before completion', 'stream closed before response.completed',
        'provider_transport_error', 'connecterror:', 'connecttimeout:', 'readtimeout:',
        *(f'unexpected status {status}' for status in TRANSIENT_UPSTREAM_STATUSES),
        *(f'last status: {status}' for status in TRANSIENT_UPSTREAM_STATUSES),
    )):
        return TRANSIENT_RETRY_DELAYS_S
    return ()
