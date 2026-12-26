#!/usr/bin/env bash
# Adapter-side deps for the policy server process. Simulator / Isaac / cuRobo
# come from the RoboDojo eval environment (document in README). SAM3 weights:
# bash download_checkpoint.sh
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "[INSTALL][ERROR] usage: bash install.sh /path/to/python" >&2
  exit 1
fi
python_bin=$1
if [[ ! -x "${python_bin}" ]]; then
  if ! command -v "${python_bin}" >/dev/null 2>&1; then
    echo "[INSTALL][ERROR] Python not found: ${python_bin}" >&2
    exit 1
  fi
  python_bin="$(command -v "${python_bin}")"
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Policy-server third-party imports used by skill programs / perception helpers:
#   numpy, cv2 (opencv), PIL (pillow), scipy (ndimage + linear_sum_assignment).
# torch + sam3 stay in the separate SAM3 service env (see README Model Assets).
DEPS=(
  "pillow>=10"
  "numpy>=1.24"
  "opencv-python-headless>=4.8"
  "scipy>=1.10"
)

# Editable XPolicyLab so XPolicyLab.policy.HarnessTree imports resolve.
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "${python_bin}" -e "${XPL_ROOT}"
  uv pip install --python "${python_bin}" "${DEPS[@]}"
else
  "${python_bin}" -m pip install -e "${XPL_ROOT}"
  "${python_bin}" -m pip install "${DEPS[@]}"
fi

"${python_bin}" - <<'PY'
import importlib.util
missing = [name for name in ("numpy", "cv2", "PIL", "scipy") if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"[INSTALL][ERROR] missing after install: {', '.join(missing)}")
print("[INSTALL] import check ok: numpy, cv2, PIL, scipy")
PY

echo "[INSTALL] HarnessTree client deps installed into ${python_bin}."
echo "[INSTALL] For sim eval: use the RoboDojo/Isaac eval env as arg 10 of eval.sh."
echo "[INSTALL] For SAM3 (absolute paths; service env needs torch + sam3 package):"
echo "[INSTALL]   bash ${SCRIPT_DIR}/download_checkpoint.sh ${python_bin}"
echo "[INSTALL]   /path/to/sam3-env/bin/python -u ${SCRIPT_DIR}/scripts/serve_sam3.py \\"
echo "[INSTALL]     --checkpoint ${SCRIPT_DIR}/checkpoints/sam3/sam3.pt --host 127.0.0.1 --port 8810"
echo "[INSTALL]   export HARNESS_SAM3_URL=http://127.0.0.1:8810   # in the policy/eval shell"
echo "[INSTALL]   (RLinf/sam3 @ c1f6b1e83967c912f675d8975d437ccdc41e17d8 recommended)."
