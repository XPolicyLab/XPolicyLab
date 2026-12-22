"""Read the API key from stdin and run the supervised TwinRUA planner."""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path


_RUNTIME = Path(__file__).resolve().parent / "runtime"
if str(_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_RUNTIME))


def _strip_credentials() -> None:
    for name in list(os.environ):
        upper = name.upper()
        if "KEY" in upper or "TOKEN" in upper or "SECRET" in upper:
            os.environ.pop(name, None)


def main() -> None:
    key = sys.stdin.read().strip()
    if not key:
        raise RuntimeError("TwinRUA planner received no API key on stdin")
    _strip_credentials()
    os.environ["TWIN_RUA_METRICS_ONLY"] = "1"
    from twin_rua import cli
    from twin_rua.provider import gateway
    gateway.set_episode_upstream_key(key)
    os.environ["TWIN_RUA_SESSION_TOKEN"] = secrets.token_hex(32)
    resolve = cli.resolve_config

    def with_credential(args, *rest):
        args._api_key = key
        return resolve(args, *rest)

    cli.resolve_config = with_credential
    cli.main(_supervised=True)


if __name__ == "__main__":
    main()
