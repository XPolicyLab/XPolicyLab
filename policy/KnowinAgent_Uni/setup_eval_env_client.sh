#!/usr/bin/env bash
# Launch the RoboDojo simulator client calling KnowinAgent over standard XPolicyLab WebSocket RPC.
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
env_gpu_id=$7
eval_env=$8
additional_info=$9
policy_server_port=${10}
policy_server_ip=${11:-localhost}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${XPOLICYLAB_ROOT:-${SCRIPT_DIR}/../..}" && pwd)"
if [[ ! -f "${XPL_ROOT}/setup_policy_server.py" || ! -d "${XPL_ROOT}/utils" ]]; then
    echo "[KnowinAgent][ERROR] set XPOLICYLAB_ROOT to the XPolicyLab checkout" >&2
    exit 2
fi
case "${EVAL_ENV_TYPE:-sim}" in
    sim|"")
        if [[ "${KNOWIN_AGENT_DRY_RUN:-0}" == "1" ]]; then
            echo "[KnowinAgent][ERROR] KNOWIN_AGENT_DRY_RUN=1 requires EVAL_ENV_TYPE=debug" >&2
            exit 2
        fi
        ;;
    debug) export KNOWIN_AGENT_DRY_RUN=1 ;;
    *) echo "[KnowinAgent][ERROR] supported EVAL_ENV_TYPE values: sim, debug" >&2; exit 2 ;;
esac

BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${SCRIPT_DIR}/deploy.yml"
ROBODOJO_EVAL_ROOT="${ROBODOJO_ROOT:-${BENCH_ROOT}}"

echo "[KnowinAgent][CLIENT] task=${task_name}, server=${policy_server_ip}:${policy_server_port}"
cd "${XPL_ROOT}"

eval_env_path="${eval_env}"
if [[ "${eval_env_path}" == "uv" ]]; then
    eval_env_path="${ROBODOJO_EVAL_ROOT}/.venv"
fi

# Unified interpreter/environment resolution for both debug and sim modes:
#   1. Executable Python path (e.g. /path/to/env/bin/python or .../bin/python3)
#   2. Environment directory containing bin/python or bin/python3 (including "uv" -> .venv)
#   3. Conda environment name
resolved_kind=""
resolved_python=""
resolved_env_dir=""
resolved_bin_dir=""

if [[ -x "${eval_env_path}" && ! -d "${eval_env_path}" ]]; then
    resolved_kind="path"
    resolved_bin_dir="$(cd "$(dirname "${eval_env_path}")" && pwd)"
    resolved_python="${resolved_bin_dir}/$(basename "${eval_env_path}")"
    resolved_env_dir="$(cd "${resolved_bin_dir}/.." && pwd)"
elif [[ -x "${eval_env_path}/bin/python" ]]; then
    resolved_kind="path"
    resolved_env_dir="$(cd "${eval_env_path}" && pwd)"
    resolved_bin_dir="${resolved_env_dir}/bin"
    resolved_python="${resolved_bin_dir}/python"
elif [[ -x "${eval_env_path}/bin/python3" ]]; then
    resolved_kind="path"
    resolved_env_dir="$(cd "${eval_env_path}" && pwd)"
    resolved_bin_dir="${resolved_env_dir}/bin"
    resolved_python="${resolved_bin_dir}/python3"
elif [[ "${eval_env_path}" == /* || "${eval_env_path}" == ./* || "${eval_env_path}" == ../* ]]; then
    echo "[KnowinAgent][ERROR] evaluation Python/environment path not found: ${eval_env_path}" >&2
    exit 2
else
    resolved_kind="conda"
fi

if [[ "${EVAL_ENV_TYPE:-sim}" == "debug" ]]; then
    if [[ "${resolved_kind}" == "path" ]]; then
        python_bin="${resolved_python}"
    else
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "${eval_env}"
        python_bin="$(command -v python)"
    fi
    exec env PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${python_bin}" "${UTILS_DIR}/debug_env_client.py" \
        --bench_name "${bench_name}" --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" --policy_name "${policy_name}" \
        --protocol ws --host "${policy_server_ip}" --port "${policy_server_port}" \
        --eval_batch false --eval_episode_num "${KNOWIN_AGENT_DEBUG_EPISODES:-1}"
fi

if [[ "${resolved_kind}" == "path" ]]; then
    if [[ -f "${resolved_env_dir}/bin/activate" ]]; then
        # shellcheck disable=SC1090
        source "${resolved_env_dir}/bin/activate"
    elif [[ -d "${resolved_env_dir}/conda-meta" ]]; then
        export CONDA_PREFIX="${resolved_env_dir}"
    fi
    export PATH="${resolved_bin_dir}:${PATH}"
    export OMNI_KIT_ACCEPT_EULA=YES
    export KNOWIN_AGENT_PYTHON="${KNOWIN_AGENT_PYTHON:-${resolved_python}}"
    export PYTHONPATH="${BENCH_ROOT}:${ROBODOJO_EVAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    exec bash "${ROBODOJO_EVAL_ROOT}/scripts/eval_policy.sh" \
        --root_dir "${ROBODOJO_EVAL_ROOT}" \
        --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" \
        --device_id "${env_gpu_id}" \
        --policy_name "${policy_name}" \
        --host "${policy_server_ip}" \
        --port "${policy_server_port}" \
        --protocol ws \
        --eval_batch false \
        --additional_info "${additional_info}" \
        --seed "${seed}"
fi

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" "${yaml_file}" "${eval_env}" "${policy_server_port}" "${bench_name}" "${task_name}" \
    "${env_cfg_type}" "${policy_name}" "${additional_info}" "${ROBODOJO_EVAL_ROOT}" "${seed}" "${env_gpu_id}" \
    "${policy_server_ip}"
