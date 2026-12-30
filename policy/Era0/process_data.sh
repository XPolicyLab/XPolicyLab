#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ $# -ge 4 && "$1" == RoboDojo && "$3" == arx_x5 && "$4" == ee ]] || { echo 'Usage: process_data.sh RoboDojo NAME arx_x5 ee [--run] [converter options]' >&2; exit 2; }
[[ "$2" =~ ^[A-Za-z0-9_.-]+$ && "$2" != . && "$2" != .. ]] || { echo 'Invalid data name' >&2; exit 2; }
name=$2; shift 4
resolve_python "${POLICY_ENV:-${POLICY_DIR}/.venv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PYTHON_BIN" -m XPolicyLab.policy.Era0.training.convert_hdf5 \
    --input-dir "${ERA0_HDF5_ROOT:-${POLICY_DIR}/data/raw/data/RoboDojo}" \
    --output-dir "${ERA0_DATASET_ROOT:-${POLICY_DIR}/data/RoboDojo-${name}-arx_x5-ee}" "$@"
