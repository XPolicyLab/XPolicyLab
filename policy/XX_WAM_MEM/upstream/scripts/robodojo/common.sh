#!/usr/bin/env bash
set -euo pipefail
xx_wam_mem_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$xx_wam_mem_repo"
export PYTHONPATH="${xx_wam_mem_repo}/src${PYTHONPATH:+:${PYTHONPATH}}"
python_bin="${PYTHON_BIN:-python}"
