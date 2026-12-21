#!/usr/bin/env bash
# Official XPolicyLab 11-argument simulator/debug client launcher for SimpleRUA.
# Mirrors official XPolicyLab mode resolution (`utils/resolve_eval_env_type.sh` & `utils/setup_env_client.sh`).
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
env_gpu_id=$7
eval_env_conda_env=$8
additional_info=$9
policy_server_port=${10}
policy_server_ip=${11:-localhost}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="${XPL_POLICY_NAME:-$(basename "${SCRIPT_DIR}")}"
yaml_file="${XPL_DEPLOY_YML:-${SCRIPT_DIR}/deploy.yml}"

# Merge both NO_PROXY and no_proxy, adding loopback and the target policy server host.
_merged_no_proxy="127.0.0.1,localhost,${policy_server_ip}"
[[ -n "${NO_PROXY:-}" ]] && _merged_no_proxy="${_merged_no_proxy},${NO_PROXY}"
[[ -n "${no_proxy:-}" ]] && _merged_no_proxy="${_merged_no_proxy},${no_proxy}"
export NO_PROXY="${_merged_no_proxy}"
export no_proxy="${_merged_no_proxy}"

# Validate and normalize EVAL_ENV_TYPE via official XPolicyLab helper BEFORE dispatching.
# shellcheck source=/dev/null
source "${UTILS_DIR}/resolve_eval_env_type.sh"
eval_env_mode="$(resolve_eval_env_type)" || exit 1
case "${eval_env_mode}" in
    sim|debug) ;;
    *)
        echo "[CLIENT][ERROR] SimpleRUA supports only EVAL_ENV_TYPE=sim or debug; got: ${eval_env_mode}" >&2
        exit 1
        ;;
esac

export ROBODOJO_TASK_NAME="${ROBODOJO_TASK_NAME:-${task_name}}"
export RUI_ENV_GPU_ID="${RUI_ENV_GPU_ID:-${env_gpu_id}}"

# Fail fast before Isaac Sim starts when Codex CLI or credentials are absent.
if [[ "${eval_env_mode}" == "sim" ]]; then
    codex_bin="${RUI_CODEX_BIN:-${CODEX_BIN:-codex}}"
    if ! command -v "${codex_bin}" >/dev/null 2>&1 && [[ ! -x "${codex_bin}" ]]; then
        echo "[CLIENT][ERROR] Codex CLI (${codex_bin}) not found; install @openai/codex or set RUI_CODEX_BIN." >&2
        exit 1
    fi
    api_key_env="$(sed -n 's/^api_key_env:[[:space:]]*//p' "${yaml_file}" | head -n 1 | tr -d "\"' ")"
    api_key_env="${api_key_env:-OPENAI_API_KEY}"
    codex_home="${RUI_CODEX_HOME:-${CODEX_HOME:-${HOME}/.codex}}"
    if [[ -z "${!api_key_env:-}" && ! -f "${codex_home}/auth.json" ]]; then
        echo "[CLIENT][ERROR] Neither ${api_key_env} nor ${codex_home}/auth.json is available; refusing to start a scored evaluation." >&2
        exit 1
    fi
fi

_abs_no_deref() {
    local p=$1
    echo "$(cd "$(dirname "$p")" && pwd)/$(basename "$p")"
}

resolve_direct_python() {
    local eval_env=$1
    if [[ "${eval_env}" == "uv" ]]; then
        if [[ -x "${BENCH_ROOT}/.venv/bin/python" ]]; then
            _abs_no_deref "${BENCH_ROOT}/.venv/bin/python"
            return 0
        fi
        if [[ -x "${BENCH_ROOT}/venv/bin/python" ]]; then
            _abs_no_deref "${BENCH_ROOT}/venv/bin/python"
            return 0
        fi
        return 1
    fi
    local candidate="${eval_env}"
    if [[ "${candidate}" != /* ]]; then
        candidate="${SCRIPT_DIR}/${candidate}"
    fi
    if [[ -x "${candidate}/bin/python" ]]; then
        _abs_no_deref "${candidate}/bin/python"
        return 0
    fi
    if [[ -x "${candidate}" && ! -d "${candidate}" ]]; then
        _abs_no_deref "${candidate}"
        return 0
    fi
    return 1
}

cd "${XPL_ROOT}"
echo "[CLIENT] policy=${policy_name}, task=${task_name}, mode=${eval_env_mode}, server=${policy_server_ip}:${policy_server_port}"

# Direct venv/python path support (for non-conda RoboDojo deployments); conda envs use official setup_env_client.sh.
if client_python="$(resolve_direct_python "${eval_env_conda_env}")"; then
    export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    if [[ "${eval_env_mode}" == "debug" ]]; then
        export PATH="$(dirname "${client_python}"):${PATH}"
        debug_client="${XPL_ROOT}/utils/debug_env_client.py"
        if [[ ! -f "${debug_client}" ]]; then
            debug_client="${XPL_ROOT}/debug_env_client.py"
        fi
        exec "${client_python}" "${debug_client}" \
            --bench_name "${bench_name}" \
            --task_name "${task_name}" \
            --env_cfg_type "${env_cfg_type}" \
            --policy_name "${policy_name}" \
            --protocol ws \
            --host "${policy_server_ip}" \
            --port "${policy_server_port}" \
            --eval_batch false
    fi
    # Use executable wrapper scripts (not symlinks!) so python/python3 invoke the exact
    # client_python path and preserve virtualenv sys.prefix / pyvenv.cfg discovery.
    _py_shim_dir="$(mktemp -d "${TMPDIR:-/tmp}/rui_py_shim.XXXXXX")"
    trap 'rm -rf "${_py_shim_dir}"' EXIT
    _quoted_py="$(printf '%q' "${client_python}")"
    printf '#!/usr/bin/env bash\nexec %s "$@"\n' "${_quoted_py}" > "${_py_shim_dir}/python"
    chmod +x "${_py_shim_dir}/python"
    cp -p "${_py_shim_dir}/python" "${_py_shim_dir}/python3"
    export PATH="${_py_shim_dir}:$(dirname "${client_python}"):${PATH}"
    bash "${BENCH_ROOT}/scripts/eval_policy.sh" \
        --root_dir "${BENCH_ROOT}" \
        --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" \
        --device_id "${env_gpu_id}" \
        --policy_name "${policy_name}" \
        --port "${policy_server_port}" \
        --eval_batch false \
        --additional_info "${additional_info}" \
        --seed "${seed}" \
        --host "${policy_server_ip}" \
        --protocol ws
    exit $?
fi

exec bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
