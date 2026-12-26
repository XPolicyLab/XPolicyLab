"""Check health and optional checkpoint identity of local E5prit_RUA services."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.parse
import urllib.request

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _open_url(url: str, timeout_s: float):
    host = (urllib.parse.urlsplit(url).hostname or "").strip().lower()
    if host in _LOOPBACK_HOSTS:
        return _DIRECT_OPENER.open(url, timeout=timeout_s)
    return urllib.request.urlopen(url, timeout=timeout_s)


def _fetch_json(url: str, timeout_s: float) -> dict:
    with _open_url(url, timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _ensure_repo_on_path() -> None:
    here = Path(__file__).resolve()
    for idx in (1, 3):
        if idx < len(here.parents):
            root = here.parents[idx]
            if (root / "e5prit_rua" / "__init__.py").is_file():
                root_str = str(root)
                if root_str not in sys.path:
                    sys.path.insert(0, root_str)
                return


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local SAM3, MoGe-3, and 4D-WAM services")
    parser.add_argument("--sam3-url", default=os.environ.get("E5PRIT_RUA_SAM3_URL", "http://127.0.0.1:8035"))
    parser.add_argument("--depth-url", default=os.environ.get("E5PRIT_RUA_DEPTH_URL", "http://127.0.0.1:8034"))
    parser.add_argument("--wam-url", default=os.environ.get("E5PRIT_RUA_WAM_URL", "http://127.0.0.1:8036"))
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--strict-identity", action="store_true")
    args = parser.parse_args()

    sam3_url = args.sam3_url.rstrip("/")
    depth_url = args.depth_url.rstrip("/")
    wam_url = args.wam_url.rstrip("/")

    report: dict = {"ok": True}
    errors: list[str] = []
    try:
        report["moge3"] = _fetch_json(f"{depth_url}/health", args.timeout)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"moge3: {type(exc).__name__}: {exc}")
    try:
        report["sam3_ready"] = _fetch_json(f"{sam3_url}/health/ready", args.timeout)
        report["sam3_model"] = _fetch_json(f"{sam3_url}/v1/model", args.timeout)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"sam3: {type(exc).__name__}: {exc}")
    try:
        report["wam4d"] = _fetch_json(f"{wam_url}/health", args.timeout)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"wam4d: {type(exc).__name__}: {exc}")

    if args.strict_identity and not errors:
        _ensure_repo_on_path()
        from e5prit_rua.core.vision.http_clients import EndpointGuard

        try:
            report["identity_check"] = EndpointGuard(
                depth_url=depth_url,
                sam_url=sam3_url,
                wam_url=wam_url,
                timeout=args.timeout,
            ).verify_identity(depth_enabled=True, wam_enabled=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"strict_identity: {type(exc).__name__}: {exc}")

    report["ok"] = not errors
    report["errors"] = errors
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
