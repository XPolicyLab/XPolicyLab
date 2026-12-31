#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
policy_env=${1:?Usage: benchmark.sh POLICY_ENV SIM_ENV [GPU_IDS] [--dry-run]}
sim_env=${2:?Missing simulator Conda environment}
gpus=${3:-0}
extra=()
if [[ $# -gt 4 || ( $# -eq 4 && "$4" != --dry-run ) ]]; then exit 2; fi
if [[ ${4:-} == --dry-run ]]; then extra+=(--dry-run); fi
unset EVAL_NUM ROBODOJO_EVAL_ROOT ROBODOJO_RUN_ID
export EVAL_ENV_TYPE=sim
if (( ! ${#extra[@]} )); then
    if [[ -d eval_result/RoboDojo ]] && [[ -n $(find -L eval_result/RoboDojo -name _result.json -print -quit) ]]; then
        echo "Use a clean RoboDojo result directory to avoid mixing submissions." >&2
        exit 1
    fi
    if [[ -x "$policy_env/bin/python" ]]; then
        "$policy_env/bin/python" "$here/download_checkpoint.py" --verify "$here/checkpoints/MoraVLA"
    else
        conda run -n "$policy_env" python "$here/download_checkpoint.py" --verify "$here/checkpoints/MoraVLA"
    fi
fi
for seed in 0 1 2; do
    bash scripts/robodojo.sh benchmark --all --eval-num native --seed "$seed" \
        --policy-dir "$here" --ckpt MoraVLA --policy-env "$policy_env" --eval-env "$sim_env" \
        --env-cfg arx_x5 --action-type joint --gpu-ids "$gpus" --fail-fast \
        --run-id "$(date +%Y-%m-%d_%H-%M-%S)_MoraVLA_s${seed}" "${extra[@]}"
done
if (( ! ${#extra[@]} )); then
    log=eval_result/RoboDojo/MoraVLA-summary.log
    bash scripts/robodojo.sh summarize 2>&1 | tee "$log"
    grep -Fq '126 filled cells, 1 in overview, 1 complete' "$log"
    grep -Fq 'Result/video check: 162 latest timestamp folders, 0 mismatches' "$log"
    grep -Fq '| MoraVLA (arx_x5) | 100% |' eval_result/RoboDojo/_summary.md
fi
