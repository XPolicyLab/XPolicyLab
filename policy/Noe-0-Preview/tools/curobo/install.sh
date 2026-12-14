#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
revision=d64c4b005459db10c5dd867d8b30a87d5bda9bdb
python_bin="${PYTHON:-python}"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
git clone --quiet --depth 1 --branch v0.7.8 https://github.com/NVlabs/curobo.git "$tmp/curobo"
test "$(git -C "$tmp/curobo" rev-parse HEAD)" = "$revision"
git -C "$tmp/curobo" apply --check "$here/robotwin.patch"
git -C "$tmp/curobo" apply "$here/robotwin.patch"

# Compile against the active simulator environment's PyTorch and CUDA.
SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8+robotwin.1 "$python_bin" -m pip install \
    --no-build-isolation --no-deps --no-cache-dir --force-reinstall "$tmp/curobo"

"$python_bin" - <<'PY'
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path

import torch
import curobo

dist = distribution("nvidia-curobo")
root = Path(dist.locate_file("curobo")).resolve()
if dist.version != "0.7.8+robotwin.1" or curobo.__version__ != dist.version or Path(curobo.__file__).resolve().parent != root:
    raise SystemExit(f"Unexpected cuRobo import at {curobo.__file__}. Check PYTHONPATH and editable installs.")
for extension in ("geom_cu", "kinematics_fused_cu", "lbfgs_step_cu", "line_search_cu", "tensor_step_cu"):
    module = import_module(f"curobo.curobolib.{extension}")
    if Path(module.__file__).resolve().parent != root / "curobolib":
        raise SystemExit(f"Unexpected extension path: {module.__file__}")
print(f"cuRobo {dist.version} loaded from {root} with torch {torch.__version__}")
PY
