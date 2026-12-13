#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TVWLA_ROOT="${TVWLA_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"

echo "[TVWLA_Harness] Training 463,634-param Mini-TWM + Residual PPO in independent Dual ARX X5A MuJoCo DR env..."
PYTHONPATH="${TVWLA_ROOT}/src:${TVWLA_ROOT}" python "${TVWLA_ROOT}/RoboDojo/scripts/train_arx_x5a_tactile_orl.py"
