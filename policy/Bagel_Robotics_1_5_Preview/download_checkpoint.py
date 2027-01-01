"""Download and SHA-256-verify Bagel-Robotics-1.5-Preview policy and Wan2.1-I2V-14B-480P encoder assets."""
from __future__ import annotations

from pathlib import Path
import sys

_POLICY_DIR = Path(__file__).resolve().parent
_RUNTIME_DIR = _POLICY_DIR / "runtime"
if str(_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_DIR))

from bagel_robotics.inference.download import main  # noqa: E402


if __name__ == "__main__":
    main(policy_dir=_POLICY_DIR)
