#!/usr/bin/env bash
# Install into an active Python 3.11 Linux x86_64 policy environment.
set -euo pipefail

policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="${BETAHARNESS_XPL_ROOT:-$(cd "$policy_dir/../.." && pwd)}"
wheelhouse="${1:-${BETAHARNESS_WHEELHOUSE:-}}"
frozen="$policy_dir/frozen"

python - <<'PY'
import platform
import sys
if sys.version_info[:2] != (3, 11) or platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("BetaHarness's qualified installation requires Linux x86_64 and Python 3.11")
PY
(cd "$frozen" && sha256sum --strict --check policy.sha256)
python "$policy_dir/host_check.py" "$xpl_root"

read -r digest policy_wheel < "$frozen/policy.sha256"
if [[ -n "$wheelhouse" ]]; then
    wheelhouse="$(cd "$wheelhouse" && pwd)"
    (cd "$wheelhouse" && sha256sum --strict --check "$frozen/dependencies.sha256")
    wheels=()
    while read -r digest file; do
        wheels+=("$wheelhouse/$file")
    done < "$frozen/dependencies.sha256"
    python -m pip --isolated --disable-pip-version-check install --no-index --no-deps \
        --force-reinstall "${wheels[@]}" "$frozen/$policy_wheel"
else
    python -m pip --disable-pip-version-check install -r "$policy_dir/requirements.txt"
    python -m pip --isolated --disable-pip-version-check install --no-index --no-deps \
        --force-reinstall "$frozen/$policy_wheel"
fi
python -m pip --disable-pip-version-check check

python - "$xpl_root" <<'PY'
from pathlib import Path
import sys
import sysconfig

root = Path(sys.argv[1]).resolve()
if "\n" in str(root):
    raise ValueError("invalid XPolicyLab root")
path = Path(sysconfig.get_path("purelib")) / "betaharness_xpolicylab.pth"
path.write_text(str(root) + "\n", encoding="utf-8")
PY
python -I - <<'PY'
from client_server.ws.model_client import WsModelClient
from client_server.ws.model_server import PolicyServer
from XPolicyLab.model_template import ModelTemplate
from betaharness.staged_runtime import MODEL
print("Verified staged imports:", MODEL)
PY
