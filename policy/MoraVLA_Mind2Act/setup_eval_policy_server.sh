#!/usr/bin/env bash
# The simulator runs in its own environment with its own pinned RPC client.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
export PYTHONPATH="$repo/..:$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
exec "${MORA_PYTHON:-python3}" -u -m XPolicyLab.policy.MoraVLA_Mind2Act.mind2act.serve "$@"
