#!/bin/bash
# Policy-side environment for RoboActualizer (inference only).
# Usage: bash install.sh [env_name]     (conda; default env name: roboactualizer)
set -euo pipefail

ENV_NAME="${1:-roboactualizer}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -n "${ENV_NAME}" python=3.10 -y
conda activate "${ENV_NAME}"

pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e "${SCRIPT_DIR}/RoboActualizer"        # vendored RoboActualizer (pinned dependencies in pyproject.toml)
pip install -e "${XPL_ROOT}"                          # XPolicyLab serving / data utilities

echo "Installed ${ENV_NAME}. Next: bash download_checkpoints.sh"
