#!/bin/bash
set -euo pipefail

# Usage: bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num]
if [[ $# -lt 4 ]]; then
    echo "Usage: bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num]" >&2
    exit 1
fi

bench_name=${1}
ckpt_name=${2}
env_cfg_type=${3}
action_type=${4}
expert_data_num=${5:-50}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
WEBVLA_ROOT="${WEBVLA_REPO_ROOT:-${SCRIPT_DIR}/source_webvla}"
if [[ ! -d "${WEBVLA_ROOT}/scripts" ]]; then
    WEBVLA_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
fi
if [[ ! -d "${WEBVLA_ROOT}/scripts" ]]; then
    WEBVLA_ROOT="$(python -c 'import os, starVLA; print(os.path.dirname(os.path.dirname(os.path.abspath(starVLA.__file__))))' 2>/dev/null || true)"
fi

OUT_TAG="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}"
OUT_DIR="${SCRIPT_DIR}/data/${OUT_TAG}"

# Support both 50-task RoboTwin demo_clean co-training (`ckpt_name` = clean50 / cotrain / all)
# and single-task conversion (`ckpt_name` = task name such as adjust_bottle).
if [[ "${ckpt_name}" == "clean50" || "${ckpt_name}" == "cotrain" || "${ckpt_name}" == "all" ]]; then
    DATA_RAW="${RAW_DATA_ROOT:-${BENCH_ROOT}/data}"
    PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}:${WEBVLA_ROOT}:${PYTHONPATH:-}" \
        python "${WEBVLA_ROOT}/scripts/convert_robotwin_clean_to_lerobot.py" \
            --raw-root "${DATA_RAW}" \
            --output-root "${OUT_DIR}" \
            --task-config "${WEBVLA_TASK_CONFIG:-demo_clean}" \
            --embodiment "${env_cfg_type}" \
            --tasks all \
            --max-episodes "${expert_data_num}"
else
    if [[ -n "${RAW_DATA_ROOT:-}" ]]; then
        DATA_RAW="${RAW_DATA_ROOT}"
    elif [[ -d "${BENCH_ROOT}/data/demo_clean/${ckpt_name}/${env_cfg_type}" ]]; then
        DATA_RAW="${BENCH_ROOT}/data/demo_clean/${ckpt_name}/${env_cfg_type}"
    elif [[ -d "${BENCH_ROOT}/data/demo_clean/${ckpt_name}" ]]; then
        DATA_RAW="${BENCH_ROOT}/data/demo_clean/${ckpt_name}"
    else
        DATA_RAW="${BENCH_ROOT}/data/${bench_name}/${ckpt_name}/${env_cfg_type}"
    fi
    PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}:${WEBVLA_ROOT}:${PYTHONPATH:-}" \
        python "${WEBVLA_ROOT}/scripts/convert_robotwin_clean_to_lerobot.py" \
            --raw-root "${DATA_RAW}" \
            --output-root "${OUT_DIR}" \
            --embodiment "${env_cfg_type}" \
            --tasks single \
            --max-episodes "${expert_data_num}"
fi
