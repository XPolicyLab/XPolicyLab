# XPolicyLab deploy: policy server env=uv; run setup_eval_policy_server.sh with this env.
#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPI_ROOT="${POLICY_DIR}/openpi"
XPOLICYLAB_ROOT="$(cd "${POLICY_DIR}/../.." && pwd)"
VENV_PYTHON="${OPENPI_ROOT}/.venv/bin/python"

echo "[pbvr_policy] OPENPI_ROOT=${OPENPI_ROOT}"

if [[ -x "${VENV_PYTHON}" ]] && "${VENV_PYTHON}" -c "import openpi, XPolicyLab" >/dev/null 2>&1; then
  echo "[pbvr_policy] OpenPI environment already ready: ${OPENPI_ROOT}/.venv"
  echo "[pbvr_policy] Activate: source ${OPENPI_ROOT}/.venv/bin/activate"
  exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

cd "${OPENPI_ROOT}"
UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 uv sync --group lerobot
UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

uv pip install -e "${XPOLICYLAB_ROOT}"
uv run python -c "import XPolicyLab; print('XPolicyLab ok')"

echo "[pbvr_policy] Installation finished."
echo "[pbvr_policy] Activate: source ${OPENPI_ROOT}/.venv/bin/activate"
