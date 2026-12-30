#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SAM3_SOURCE="${SAM3_SOURCE:-git+https://github.com/facebookresearch/sam3.git@31cb7e624e4fe95301b1be1d4e809111593d2e45}"

if [[ -f "${XPL_ROOT}/pyproject.toml" || -f "${XPL_ROOT}/setup.py" ]]; then
    python -m pip install -e "${XPL_ROOT}"
fi

python -m pip install \
    "numpy>=1.24" \
    "scipy>=1.10" \
    "Pillow>=9" \
    "jsonschema>=4" \
    "PyYAML>=6" \
    "openai>=1.99,<3" \
    "pyarrow>=14" \
    "opencv-python-headless>=4.8" \
    "huggingface_hub>=0.24"

python -m pip install "sam3 @ ${SAM3_SOURCE}" "einops" "pycocotools" "psutil"

PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}" python - <<'PY'
import galbot_rua
from galbot_rua.driver import run_direct_episode  # noqa: F401
from galbot_rua.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot  # noqa: F401
print("[install] Galbot-RUA package verified:", galbot_rua.__file__)
PY

BWRAP_BIN="${GALBOT_BWRAP_BIN:-$(command -v bwrap || true)}"
if [[ -z "${BWRAP_BIN}" ]]; then
    echo "[install] WARNING: bubblewrap (bwrap) not found in PATH." >&2
    echo "[install] Install it (e.g. 'sudo apt-get install -y bubblewrap') or set GALBOT_BWRAP_BIN." >&2
elif ! "${BWRAP_BIN}" --unshare-user --ro-bind /usr /usr -- /usr/bin/true 2>/dev/null; then
    echo "[install] WARNING: '${BWRAP_BIN} --unshare-user' failed in this environment." >&2
    echo "[install] Ensure unprivileged user namespaces are enabled for the policy host/container." >&2
else
    echo "[install] bubblewrap sandbox verified: ${BWRAP_BIN}"
fi

echo "[install] done. Download SAM 3.1 checkpoint via: bash ${SCRIPT_DIR}/download_assets.sh"
