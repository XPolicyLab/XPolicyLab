#!/bin/bash
set -euo pipefail

# Usage:
#   bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num]
# Optional environment overrides:
#   INPUT_DATA_DIR : input HDF5 directory (defaults to <BENCH_ROOT>/data)
#   OUTPUT_DATA_DIR: path to output LeRobot v3.0 dataset (defaults to policy/AlphaBrain2_0/data/<bench>-<ckpt>-<env>-<action>)

bench_name=${1:?Usage: bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num]}
ckpt_name=${2:?Missing ckpt_name}
env_cfg_type=${3:?Missing env_cfg_type}
action_type=${4:?Missing action_type}
expert_data_num=${5:-}

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${POLICY_DIR}/../.." && pwd)"
BENCH_ROOT="${BENCH_ROOT:-$(cd "${XPL_ROOT}/.." && pwd)}"

data_setting="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}"
input_dir="${INPUT_DATA_DIR:-${BENCH_ROOT}/data}"
output_dir="${OUTPUT_DATA_DIR:-${POLICY_DIR}/data/${data_setting}}"
task_config="${TASK_CONFIG-demo_clean}"

extra_args=()
if [[ -n "${task_config}" ]]; then
    extra_args+=(--task-config "${task_config}")
fi
if [[ -n "${expert_data_num}" ]]; then
    extra_args+=(--max-episodes "${expert_data_num}")
fi

python_bin="${PYTHON_BIN:-python}"

echo "[AlphaBrain2_0] Converting HDF5 (${input_dir}) -> LeRobot v3.0 joint+EEF (${output_dir})"
"${python_bin}" "${POLICY_DIR}/train/convert_lerobot.py" \
    --input "${input_dir}" \
    --output "${output_dir}" \
    "${extra_args[@]}"
