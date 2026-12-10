"""Checkpoint SHA-256 verification and depth-mode resolver for local perception services."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Optional


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_digest(path: Path, expected_sha256: str) -> str:
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint file missing: {resolved}")
    actual = sha256_file(resolved)
    if not hmac.compare_digest(actual.lower(), expected_sha256.lower()):
        raise RuntimeError(f"checkpoint SHA-256 mismatch for {resolved}: got {actual}, expected {expected_sha256}")
    return actual


def resolve_depth_mode(config_path: Optional[Path] = None) -> str:
    env_mode = (os.environ.get("KNOWIN_AGENT_DEPTH_MODE") or "").strip().lower()
    if env_mode in ("service", "none"):
        return env_mode
    cfg_file = config_path or (Path(__file__).resolve().parents[1] / "test_config.json")
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        mode = str((cfg.get("perception") or {}).get("depth") or "service").strip().lower()
        if mode in ("service", "none"):
            return mode
    return "service"


if __name__ == "__main__":
    print(resolve_depth_mode())
