"""Private API credentials and process-shared exhaustion/usage state."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time


EXHAUSTION_CODES = {
    'credit_balance_exhausted', 'insufficient_quota', 'billing_hard_limit_reached',
    'billing_hard_limit', 'organization_spend_limit_exceeded',
    'project_spend_limit_exceeded', 'organization_usage_limit_exceeded',
}


class CredentialsExhausted(RuntimeError):
    pass


class KeyPool:
    """Choose credentials under a file lock; never store secrets in usage state."""
    def __init__(self, path: Path):
        self.path = path
        config = json.loads(path.read_text())
        self._keys = {str(row['id']): row['api_key'] for row in config['keys']}
        self.order = [str(key) for key in config['activation_order']]
        if (len(self.order) != len(self._keys) or set(self.order) != set(self._keys)
                or any(not isinstance(key, str) or not key for key in self._keys.values())):
            raise ValueError('API key pool needs unique IDs and a complete activation order')
        self.state_path = Path(config.get('state_file', str(path.with_suffix('.state.json'))))

    @property
    def secrets(self) -> tuple[str, ...]:
        return tuple(self._keys.values())

    @contextmanager
    def state(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            value = (json.loads(self.state_path.read_text()) if self.state_path.exists()
                     else {'exhausted': {}, 'usage_by_key': {}, 'response_ids': [], 'events': []})
            yield value
            temporary = self.state_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(value, indent=2) + '\n')
            os.chmod(temporary, 0o600)
            temporary.replace(self.state_path)

    def current(self) -> tuple[str, str]:
        with self.state() as state:
            for key_id in self.order:
                if key_id not in state['exhausted']:
                    return key_id, self._keys[key_id]
        raise CredentialsExhausted('api_key_pool_exhausted: every configured account is exhausted')

    def depleted(self) -> bool:
        with self.state() as state:
            return all(key in state['exhausted'] for key in self.order)

    def exhaust(self, key_id: str, code: str) -> bool:
        with self.state() as state:
            if key_id in state['exhausted']:
                return False
            event = {'key_id': key_id, 'code': code, 'time': time.time()}
            state['exhausted'][key_id] = event
            state['events'].append(event)
            return True

    def record_usage(self, key_id: str, response_id: str, usage: dict, cost: float | None):
        with self.state() as state:
            if response_id in state['response_ids']:
                return
            state['response_ids'].append(response_id)
            total = state['usage_by_key'].setdefault(key_id, {
                'responses': 0, 'input_tokens': 0, 'output_tokens': 0,
                'cached_tokens': 0, 'cache_write_tokens': 0, 'estimated_usd': 0.,
            })
            total['responses'] += 1
            for name in ('input_tokens', 'output_tokens'):
                total[name] += usage.get(name, 0)
            details = usage.get('input_tokens_details') or {}
            for name in ('cached_tokens', 'cache_write_tokens'):
                total[name] += details.get(name, 0)
            if cost is not None:
                total['estimated_usd'] = round(total['estimated_usd'] + cost, 9)


def usage_cost(model: str, usage: dict, payload: dict, service_tier: str | None) -> float | None:
    """2026-10-30 public Astra rates; estimate only, never a balance query."""
    if not model.startswith('gpt-6-astra'):
        return None
    inputs, outputs = usage.get('input_tokens', 0), usage.get('output_tokens', 0)
    details = usage.get('input_tokens_details') or {}
    cached, writes = details.get('cached_tokens', 0), details.get('cache_write_tokens', 0)
    breakdown = details.get('cache_write_tokens_details') or {}
    long_writes = breakdown.get('ttl_12h_tokens', 0)
    if not breakdown and (payload.get('prompt_cache_options') or {}).get('ttl') == '12h':
        long_writes = writes
    normal = max(0, inputs - cached - writes)
    context_multiplier = 2 if inputs > 272000 else 1
    output_multiplier = 1.5 if inputs > 272000 else 1
    tier = {'default': 1, 'auto': 1, None: 1, 'priority': 2, 'fast': 2,
            'flex': .5, 'batch': .5, 'ultrafast': 6}.get(service_tier)
    if tier is None:
        return None
    amount = ((normal * 10 + cached + (writes - long_writes) * 12.5 + long_writes * 25)
              * context_multiplier + outputs * 50 * output_multiplier)
    return amount * tier / 1e6
