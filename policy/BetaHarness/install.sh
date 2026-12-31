#!/usr/bin/env bash
# Install only in a new, dedicated policy environment. Never install into the simulator.
set -euo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
xpl_root="$(cd "$here/../.." && pwd -P)"
wheelhouse="${1:-${BETAHARNESS_WHEELHOUSE:-}}"
frozen="$here/frozen"
if [[ $# -gt 1 ]]; then echo "usage: bash install.sh [verified-wheel-directory]" >&2; exit 2; fi

python -I - "$xpl_root" <<'PY'
import importlib.metadata as meta
from pathlib import Path
import platform
import sys

if sys.version_info[:2] != (3, 11) or platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("Requires Linux x86_64 and CPython 3.11")
root = Path(sys.argv[1]).resolve()
if root.name != "XPolicyLab" or not (root.parent / "env_cfg/arx_x5.yml").is_file():
    raise SystemExit("Expected <benchmark>/XPolicyLab alongside the official env_cfg/ directory")
for name in ("opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless"):
    try:
        meta.version(name)
    except meta.PackageNotFoundError:
        continue
    raise SystemExit("Use a clean policy environment. Conflicting OpenCV distribution: " + name)
PY

(cd "$frozen" && sha256sum --strict --check policy.sha256)
read -r digest policy_wheel < "$frozen/policy.sha256"
options=(--only-binary=:all: --require-hashes --no-deps --force-reinstall)
if [[ -n "$wheelhouse" ]]; then
    wheelhouse="$(cd "$wheelhouse" && pwd -P)"
    (cd "$wheelhouse" && sha256sum --strict --check "$frozen/dependencies.sha256")
    options+=(--no-index --find-links "$wheelhouse")
fi
python -m pip --isolated --disable-pip-version-check install "${options[@]}" -r "$here/requirements.txt"
python -m pip --isolated --disable-pip-version-check install --no-index --no-deps --force-reinstall "$frozen/$policy_wheel"
python -m pip --disable-pip-version-check check
python -I - "$xpl_root" <<'PY'
from pathlib import Path
import sys
import sysconfig

root = Path(sys.argv[1]).resolve()
if "\n" in str(root):
    raise ValueError("invalid XPolicyLab root")
path = Path(sysconfig.get_path("purelib")) / "betaharness_xpolicylab.pth"
path.write_text(f"{root.parent}\n{root}\n", encoding="utf-8")
PY
if [[ -z "${BETAHARNESS_CODEX_BIN:-}" ]]; then
    if [[ -n "$wheelhouse" && -x "$wheelhouse/../bin/codex" ]]; then
        mkdir -p "$here/.local/bin"
        python - "$here" "$wheelhouse/../bin/codex" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from release_check import CLI_DIGEST, digest
src = Path(sys.argv[2])
dst = Path(sys.argv[1]) / ".local/bin/codex"
if digest(src) != CLI_DIGEST:
    raise SystemExit("Offline CLI checksum mismatch")
if not dst.exists():
    import shutil
    with src.open("rb") as r, dst.open("xb") as w:
        shutil.copyfileobj(r, w)
    dst.chmod(0o700)
if digest(dst) != CLI_DIGEST:
    raise SystemExit("Different CLI already present")
PY
    elif [[ -z "$wheelhouse" ]]; then
        python "$here/download_codex.py" "$here/.local/bin/codex"
    fi
fi
python -I - <<'PY'
from client_server.ws.model_client import WsModelClient
from client_server.ws.model_server import PolicyServer
from XPolicyLab.policy.BetaHarness import Model
from XPolicyLab.policy.BetaHarness.release_check import check_policy, policy_cli
from betaharness.staged_runtime import MODEL
from XPolicyLab.utils.process_data import get_robot_action_dim_info
import subprocess

print("Installed BetaHarness", MODEL, check_policy("codex"))
print("Robot", get_robot_action_dim_info("arx_x5"))
subprocess.run([policy_cli(), "--version"], check=True)
PY
