"""Resolve the adapter directory and the bundled runtime package."""

from __future__ import annotations

from pathlib import Path

ADAPTER_ROOT = Path(__file__).resolve().parent
CONFIG = ADAPTER_ROOT / "test_config.json"
PACKAGE_ROOT = ADAPTER_ROOT / "runtime"

if not (PACKAGE_ROOT / "knowin_agent" / "__init__.py").is_file():
    raise FileNotFoundError(f"cannot locate knowin_agent package under {PACKAGE_ROOT}")


if __name__ == "__main__":
    print(PACKAGE_ROOT)
