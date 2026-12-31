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
policy_server_host=${10:-localhost}

if [[ "$bench_name:$ckpt_name:$env_cfg_type:$action_type" != RoboDojo:default:arx_x5:joint ]]; then
    echo "[SERVER] Expected RoboDojo, checkpoint default, arx_x5 and joint." >&2
    exit 2
fi

policy_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
xpl_root=$(cd "$policy_dir/../.." && pwd)
bench_root=$(cd "$xpl_root/.." && pwd)
source_root=$(cd "${LEAP_OS_ROOT:?Set LEAP_OS_ROOT to the evaluated runtime checkout.}" && pwd)
skill_python=${LEAP_SKILL_PYTHON:?Set LEAP_SKILL_PYTHON to the CUDA environment Python.}
sam3=${RDSK_SAM3:?Set RDSK_SAM3 to the SAM 3 snapshot.}
weights=${RDSK_WEIGHTS:?Set RDSK_WEIGHTS to the perception-weights directory.}
source_revision=308beb012b2e8157932cb98020ce62025f581a2d

actual_revision=$(git -C "$source_root" rev-parse HEAD)
changes=$(git -C "$source_root" status --porcelain -- code_policy)
if [[ "$actual_revision" != "$source_revision" || -n "$changes" ]]; then
    echo "[SERVER] Expected a clean code_policy checkout at $source_revision." >&2
    exit 2
fi

runtime_dir=$(awk -F '\t' -v task="$task_name" '$1 == task { print $2; exit }' "$policy_dir/tasks.tsv")
if [[ -z "$runtime_dir" || ! -f "$source_root/$runtime_dir/FROZEN" ]]; then
    echo "[SERVER] No frozen runtime for $task_name." >&2
    exit 2
fi
runtime_dir="$source_root/$runtime_dir"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$policy_conda_env"
skill_port=$(bash "$xpl_root/utils/get_free_port.sh")
while [[ "$skill_port" == "$policy_server_port" ]]; do
    skill_port=$(bash "$xpl_root/utils/get_free_port.sh")
done

log_file=$(mktemp "${TMPDIR:-/tmp}/leap-os-skill.XXXXXX")
child_pids=()
cleanup() {
    if (( ${#child_pids[@]} )); then
        kill "${child_pids[@]}" 2>/dev/null || true
        wait "${child_pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
echo "[SERVER] Skill server log: $log_file"

(
    cd "$runtime_dir"
    while IFS= read -r variable; do unset "$variable"; done < <(compgen -A export RDSK_ || true)
    skill_path="$bench_root:$xpl_root:$runtime_dir"
    if [[ -n "${LEAP_SERVER_LIBS:-}" ]]; then skill_path="$LEAP_SERVER_LIBS:$skill_path"; fi
    exec env ROBODOJO_ROOT="$bench_root" PYTHONPATH="$skill_path" CUDA_VISIBLE_DEVICES="$policy_gpu_id" \
        RDSK_SAM3="$sam3" RDSK_WEIGHTS="$weights" "$skill_python" -u tools/server.py \
        --port "$skill_port" --env_cfg_type "$env_cfg_type" --action_type "$action_type" --seed "$seed" --warm
) >"$log_file" 2>&1 &
skill_pid=$!
child_pids+=("$skill_pid")
deadline=$((SECONDS + 600))
until grep -Fxq "[rd_server] serving on $skill_port" "$log_file"; do
    if ! kill -0 "$skill_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "[SERVER] Skill server startup failed. See $log_file." >&2
        tail -20 "$log_file" >&2
        exit 1
    fi
    sleep 1
done

PYTHONPATH="$bench_root:$xpl_root" python -u "$xpl_root/setup_policy_server.py" \
    --config_path "$policy_dir/deploy.yml" --overrides \
    "port=$policy_server_port" "host=$policy_server_host" "bench_name=$bench_name" "task_name=$task_name" \
    "ckpt_name=$ckpt_name" "env_cfg_type=$env_cfg_type" "seed=$seed" "action_type=$action_type" \
    "gpu_id=$policy_gpu_id" "rd_port=$skill_port" &
bridge_pid=$!
child_pids+=("$bridge_pid")
while kill -0 "$skill_pid" 2>/dev/null && kill -0 "$bridge_pid" 2>/dev/null; do
    sleep 1
done
if kill -0 "$bridge_pid" 2>/dev/null; then
    wait "$skill_pid"
else
    wait "$bridge_pid"
fi
