#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_conda_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

if [[ -x "${policy_conda_env}" ]]; then
    POLICY_PYTHON="${policy_conda_env}"
elif [[ "${policy_conda_env}" == "system" ]]; then
    POLICY_PYTHON="${RUNWU_PYTHON:-python3}"
else
    # shellcheck disable=SC1090
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_conda_env}"
    POLICY_PYTHON="${RUNWU_PYTHON:-python}"
fi
PLANNER_PYTHON="${RUNWU_PLANNER_PYTHON:-${POLICY_PYTHON}}"

EXTRA_PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}"
if [[ -n "${RUNWU_ATOMWAM_REPO:-}" ]]; then
    EXTRA_PYTHONPATH="${RUNWU_ATOMWAM_REPO}:${EXTRA_PYTHONPATH}"
fi
export PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"

# Read defaults from deploy.yml (env vars take precedence; trained run planner_adapter auto-detected)
read -r cfg_planner_url cfg_base_model cfg_adapter cfg_bias cfg_max_tokens < <(
"${POLICY_PYTHON}" - "${yaml_file}" "${SCRIPT_DIR}" "${bench_name}" "${ckpt_name}" "${env_cfg_type}" "${action_type}" "${seed}" <<'PY'
from pathlib import Path
import sys
import yaml

from XPolicyLab.utils.checkpoint_resolver import candidate_checkpoint_roots

yaml_path = Path(sys.argv[1])
plugin_dir = Path(sys.argv[2])
cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}

def _resolve(val, fallback):
    raw = str(val).strip() if val is not None and str(val).strip() else fallback
    p = Path(raw).expanduser()
    if not p.is_absolute() and "/" in raw:
        cand = (plugin_dir / p).resolve()
        if cand.exists() or not raw.count("/") == 1:
            return str(cand)
    return raw

run_cfg = dict(cfg)
run_cfg.update(
    {
        "bench_name": sys.argv[3],
        "ckpt_name": sys.argv[4],
        "env_cfg_type": sys.argv[5],
        "action_type": sys.argv[6],
        "seed": sys.argv[7],
    }
)

url = str(cfg.get("planner_url") or "").strip() or "-"
base = _resolve(cfg.get("planner_base_model_path"), "weights/RynnBrain1.1-9B")
adapter = _resolve(cfg.get("planner_adapter_path"), "weights/planner_adapter")
for root in candidate_checkpoint_roots(run_cfg, plugin_dir / "checkpoints", policy_dir=plugin_dir):
    directory = root.parent if root.is_file() else root
    for sub in (directory / "planner_adapter", directory):
        if (sub / "adapter_config.json").is_file():
            adapter = str(sub.resolve())
            break
    else:
        continue
    break
bias = str(cfg.get("planner_update_bias", -1.6))
max_tok = str(cfg.get("planner_max_new_tokens", 128))
print(url, base, adapter, bias, max_tok)
PY
)

planner_url="${RUNWU_PLANNER_URL:-}"
if [[ -z "${planner_url}" && "${cfg_planner_url}" != "-" ]]; then
    planner_url="${cfg_planner_url}"
fi
planner_base_model="${RUNWU_PLANNER_BASE_MODEL:-${cfg_base_model}}"
planner_adapter="${RUNWU_PLANNER_ADAPTER:-${cfg_adapter}}"
planner_bias="${RUNWU_PLANNER_BIAS:-${cfg_bias}}"
planner_max_tokens="${RUNWU_PLANNER_MAX_TOKENS:-${cfg_max_tokens}}"

# Support single-GPU (e.g. policy_gpu_id=0) and dual-GPU (e.g. policy_gpu_id=0,1 or VLM_GPU_ID/WAM_GPU_ID)
planner_gpu_id="${VLM_GPU_ID:-${policy_gpu_id%%,*}}"
wam_gpu_id="${WAM_GPU_ID:-${policy_gpu_id##*,}}"

PLANNER_PID=""
WAM_PID=""

cleanup() {
    if [[ -n "${WAM_PID}" ]] && kill -0 "${WAM_PID}" 2>/dev/null; then
        echo "[SERVER] stopping WAM policy server (PID=${WAM_PID})"
        kill "${WAM_PID}" 2>/dev/null || true
        wait "${WAM_PID}" 2>/dev/null || true
    fi
    if [[ -n "${PLANNER_PID}" ]] && kill -0 "${PLANNER_PID}" 2>/dev/null; then
        echo "[SERVER] stopping planner server (PID=${PLANNER_PID})"
        kill "${PLANNER_PID}" 2>/dev/null || true
        wait "${PLANNER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ -z "${planner_url}" ]]; then
    planner_port="$(bash "${UTILS_DIR}/get_free_port.sh")"
    planner_url="http://127.0.0.1:${planner_port}"
    echo "[SERVER] starting planner server on GPU=${planner_gpu_id}, url=${planner_url}"
    planner_cmd=(
        "${PLANNER_PYTHON}" -u -m runwu_atomwam.planner_server
        --base-model "${planner_base_model}"
        --adapter-dir "${planner_adapter}"
        --host 127.0.0.1
        --port "${planner_port}"
        --device cuda:0
        --update-logit-bias "${planner_bias}"
        --max-new-tokens "${planner_max_tokens}"
    )
    if [[ -n "${RUNWU_PLANNER_LOG_JSONL:-}" ]]; then
        planner_cmd+=(--log-jsonl "${RUNWU_PLANNER_LOG_JSONL}")
    fi
    env PYTHONWARNINGS=ignore::UserWarning \
        CUDA_VISIBLE_DEVICES="${planner_gpu_id}" \
        "${planner_cmd[@]}" &
    PLANNER_PID=$!

    "${POLICY_PYTHON}" - "${planner_url}/health" "${PLANNER_PID}" 600 <<'PY'
import os
import sys
import time
import urllib.request

url = sys.argv[1]
pid = int(sys.argv[2])
timeout = float(sys.argv[3])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
deadline = time.monotonic() + timeout
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        print(f"[SERVER] Planner server (PID={pid}) exited before becoming healthy.", file=sys.stderr)
        sys.exit(1)
    try:
        with opener.open(url, timeout=2.0) as resp:
            if resp.status == 200:
                print(f"[SERVER] Planner server ready at {url} (PID={pid})", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(1.0)
print(f"[SERVER] Timed out waiting for planner server at {url}", file=sys.stderr)
sys.exit(1)
PY
fi

overrides=(
    "port=${policy_server_port}"
    "host=${policy_server_host}"
    "bench_name=${bench_name}"
    "task_name=${task_name}"
    "ckpt_name=${ckpt_name}"
    "env_cfg_type=${env_cfg_type}"
    "seed=${seed}"
    "policy_name=${policy_name}"
    "action_type=${action_type}"
    "planner_url=${planner_url}"
)

echo "[SERVER] starting WAM policy server on GPU=${wam_gpu_id}, port=${policy_server_port}"
env PYTHONWARNINGS=ignore::UserWarning \
    CUDA_VISIBLE_DEVICES="${wam_gpu_id}" \
    "${POLICY_PYTHON}" -u "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides "${overrides[@]}" &
WAM_PID=$!

wait "${WAM_PID}"
