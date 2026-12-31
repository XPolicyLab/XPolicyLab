#!/usr/bin/env bash
set -euo pipefail

policy_env=${1:?Pass a conda environment or - for the active interpreter}
policy_gpus=${2:?Pass the GPU IDs}
checkpoint=${WAX_CHECKPOINT:-${3:?Pass the checkpoint directory}}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bench_root=$(cd "${script_dir}/../../.." && pwd)

if [[ "${policy_env}" != "-" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_env}"
fi
export CUDA_VISIBLE_DEVICES="${policy_gpus}"
export PYTHONPATH="${bench_root}:${bench_root}/XPolicyLab${PYTHONPATH:+:${PYTHONPATH}}"
exec python -m XPolicyLab.policy.WAX.backend \
    --checkpoint "${checkpoint}" --port "${WAX_BACKEND_PORT:-5694}" \
    --host "${WAX_BACKEND_HOST:-127.0.0.1}" --device "${WAX_DEVICE:-cuda:0,cuda:1}"
