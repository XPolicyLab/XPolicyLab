#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --strict ) ]]; then
    echo "usage: bash install.sh [--strict]" >&2
    exit 2
fi
python - <<'PY'
import platform, sys
if sys.version_info[:2] != (3, 12) or sys.platform != "linux" or platform.machine() != "x86_64":
    raise SystemExit("Use CPython 3.12 on Linux x86-64.")
PY
python -m pip install -r <(grep -v '^causal-conv1d==' requirements.txt)
python -m pip install --no-build-isolation "$(grep '^causal-conv1d==' requirements.txt)"
python -m pip install --no-build-isolation --no-deps -e "$here/../.."
python -m pip check
python - "${1:-}" <<'PY'
from importlib import metadata
from pathlib import Path
import sys
from packaging.utils import canonicalize_name

pins = dict(line.split("==") for line in Path("requirements.txt").read_text().splitlines() if line)
expected = {canonicalize_name(k): v for k, v in pins.items()}
expected["xpolicylab"] = "0.0.1"
actual = {canonicalize_name(d.name): d.version for d in metadata.distributions()}
mismatch = {k: (v, actual.get(k)) for k, v in expected.items() if actual.get(k) != v}
if mismatch:
    raise SystemExit(f"Version mismatch (required, installed) {mismatch}")
if sys.argv[1] == "--strict":
    expected["pip"] = "25.0.1"
    if actual != expected or sys.version_info[:3] != (3, 12, 16):
        raise SystemExit(f"Reference is CPython 3.12.16 with pip 25.0.1. Found {sys.version.split()[0]}, "
                         f"pip {actual.get('pip')}, extra packages {sorted(actual.keys()-expected.keys())}")
import torch, torchvision, causal_conv1d, fla, cv2, h5py, huggingface_hub
from transformers import Qwen3_5ForConditionalGeneration
if torch.version.cuda != "12.6":
    raise SystemExit(f"Expected PyTorch CUDA 12.6, found {torch.version.cuda}")
print(f"Verified all {len(pins)} dependency pins, XPolicyLab {actual['xpolicylab']}, "
      f"Python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {torch.version.cuda}")
PY
