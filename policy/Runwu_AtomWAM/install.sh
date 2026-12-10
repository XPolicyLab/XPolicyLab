#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ENV_NAME="${RUNWU_CONDA_ENV:-runwu-atomwam}"
REPO_URL="${RUNWU_ATOMWAM_GIT_URL:-https://github.com/saltedfisssh/Runwu-AtomWAM.git}"

# shellcheck disable=SC1090
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -Fx "${ENV_NAME}" >/dev/null; then
    conda create -n "${ENV_NAME}" python=3.11 -y
fi
conda activate "${ENV_NAME}"

python -m pip install -e "${XPL_ROOT}"
if [[ -n "${RUNWU_ATOMWAM_REPO:-}" && -d "${RUNWU_ATOMWAM_REPO}" ]]; then
    python -m pip install -r "${RUNWU_ATOMWAM_REPO}/requirements.txt"
    python -m pip install --no-deps -e "${RUNWU_ATOMWAM_REPO}"
else
    python -m pip install "git+${REPO_URL}"
fi

echo "Installed Runwu_AtomWAM environment: ${ENV_NAME}"
