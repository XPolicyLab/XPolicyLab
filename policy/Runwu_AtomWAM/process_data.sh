#!/usr/bin/env bash
set -euo pipefail

# Standard XPolicyLab data conversion entrypoint for Runwu_AtomWAM.
#
# Reads RoboDojo / XPolicyLab HDF5 trajectories (using XPolicyLab.utils.process_data.decode_image_bit)
# and writes:
#   - dataset_stats.json
#   - wam_index.pt
#   - processing_manifest.json
# into:
#   policy/Runwu_AtomWAM/data/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>/
#
# Usage:
#   bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num] [raw_task_dirs]
#
# Environment variables (no personal paths hard-coded):
#   RUNWU_RAW_INPUT_DIR   : direct directory passed to --input-dir (bypasses task staging)
#   RUNWU_RAW_DATA_ROOT   : root containing <bench_name>/<task>/<env_cfg_type>/data/*.hdf5
#                           (default: <workspace_root>/final_data)
#   RUNWU_RAW_TASK_DIRS   : comma-separated task dirs under <raw_root>/<bench_name> (default: <ckpt_name>;
#                           use "all" to process all tasks under <raw_root>/<bench_name>)
#   RUNWU_DATA_DIR        : override output directory
#   RUNWU_PYTHON          : Python executable override (default: python3 / active conda python)

usage() {
    cat <<'EOF'
Usage:
  bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num] [raw_task_dirs]

Environment variables:
  RUNWU_RAW_INPUT_DIR          Direct input directory containing HDF5 trajectories
  RUNWU_RAW_DATA_ROOT          Raw benchmark data root (default: <workspace_root>/final_data)
  RUNWU_RAW_TASK_DIRS          Comma-separated task directory names or "all" (default: <ckpt_name>)
  RUNWU_DATA_DIR               Override output directory (default: data/<bench>-<ckpt>-<env>-<action>)
  RUNWU_WINDOW_STRIDE          WAM start-frame stride (default: 1)
  RUNWU_PYTHON                 Python executable (default: python3)
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -lt 4 ]]; then
    usage >&2
    exit 1
fi

bench_name=$1
ckpt_name=$2
env_cfg_type=$3
action_type=$4
expert_data_num=${5:-${RUNWU_DATA_LIMIT:-}}
raw_task_dirs=${6:-${RUNWU_RAW_TASK_DIRS:-${ckpt_name}}}

if [[ "${action_type}" != "joint" ]]; then
    echo "[Runwu_AtomWAM] ERROR: action_type must be 'joint', got '${action_type}'." >&2
    exit 1
fi

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${POLICY_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"

data_key="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}"
output_dir="${RUNWU_DATA_DIR:-${POLICY_DIR}/data/${data_key}}"
raw_bench_root="${RUNWU_RAW_DATA_ROOT:-${BENCH_ROOT}/final_data}/${bench_name}"

PYTHON_BIN="${RUNWU_PYTHON:-python3}"
EXTRA_PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}"
if [[ -n "${RUNWU_ATOMWAM_REPO:-}" ]]; then
    EXTRA_PYTHONPATH="${RUNWU_ATOMWAM_REPO}:${EXTRA_PYTHONPATH}"
fi
export PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"

staging_dir=""
cleanup() {
    if [[ -n "${staging_dir}" && -d "${staging_dir}" ]]; then
        rm -rf "${staging_dir}"
    fi
}
trap cleanup EXIT

if [[ -n "${RUNWU_RAW_INPUT_DIR:-}" ]]; then
    input_dir="${RUNWU_RAW_INPUT_DIR}"
elif [[ "${raw_task_dirs}" == "all" ]]; then
    if [[ ! -d "${raw_bench_root}" ]]; then
        echo "[Runwu_AtomWAM] ERROR: raw bench root not found: ${raw_bench_root}" >&2
        echo "[Runwu_AtomWAM] Set RUNWU_RAW_DATA_ROOT or RUNWU_RAW_INPUT_DIR." >&2
        exit 1
    fi
    input_dir="${raw_bench_root}"
else
    if [[ ! -d "${raw_bench_root}" ]]; then
        echo "[Runwu_AtomWAM] ERROR: raw bench root not found: ${raw_bench_root}" >&2
        echo "[Runwu_AtomWAM] Set RUNWU_RAW_DATA_ROOT (default \${BENCH_ROOT}/final_data) or RUNWU_RAW_INPUT_DIR." >&2
        exit 1
    fi
    staging_dir="$(mktemp -d "${TMPDIR:-/tmp}/runwu_raw_XXXXXX")"
    input_dir="${staging_dir}"
    IFS=',' read -r -a task_arr <<< "${raw_task_dirs}"
    for task in "${task_arr[@]}"; do
        src="${raw_bench_root}/${task}"
        if [[ ! -d "${src}/${env_cfg_type}/data" ]]; then
            echo "[Runwu_AtomWAM] ERROR: missing episodes directory: ${src}/${env_cfg_type}/data" >&2
            exit 1
        fi
        ln -s "${src}" "${staging_dir}/${task}"
    done
fi

cmd=(
    "${PYTHON_BIN}" -m runwu_atomwam.data_processing
    --input-dir "${input_dir}"
    --output-dir "${output_dir}"
    --env-cfg-type "${env_cfg_type}"
    --action-type "${action_type}"
    --window-stride "${RUNWU_WINDOW_STRIDE:-1}"
)
if [[ -n "${expert_data_num}" ]]; then
    cmd+=(--limit "${expert_data_num}")
fi

echo "[Runwu_AtomWAM] data_key=${data_key}"
echo "[Runwu_AtomWAM] input_dir=${input_dir}"
echo "[Runwu_AtomWAM] output_dir=${output_dir}"

"${cmd[@]}"

echo "[Runwu_AtomWAM] Data processing finished: ${output_dir}"
echo "[Runwu_AtomWAM] Next step:"
echo "  bash ${POLICY_DIR}/train.sh ${bench_name} ${ckpt_name} ${env_cfg_type} ${action_type} <seed> <gpu_id>"
