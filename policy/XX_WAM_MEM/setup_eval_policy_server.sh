#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/paths.sh"
if [[ $# -lt 9 || $1 != RoboDojo || $3 != s020000 || $4 != arx_x5 || $5 != ee ]]; then
    echo "Usage: $0 RoboDojo TASK s020000 arx_x5 ee SEED GPU POLICY_ENV PORT [HOST]" >&2
    exit 2
fi
if [[ -x "$8/bin/python" ]]; then
    policy_python="$8/bin/python"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$8"
    policy_python="$CONDA_PREFIX/bin/python"
fi
export CUDA_VISIBLE_DEVICES="$7"
export XX_WAM_MEM_TORCH_LOAD_MMAP=1
export PYTHONPATH="$vl_deps:$source_root/src:$(dirname "$xpl_root"):$xpl_root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
"$policy_python" -c 'import sys; from xx_wam_mem.robodojo import validate_bundle; validate_bundle(sys.argv[1], 20000)' "$bundle"
# The seed in arg 6 selects simulator layouts. The action sampler uses seed 1 in deploy.yml.
exec "$policy_python" -u "$xpl_root/setup_policy_server.py" --config_path "$policy_dir/deploy.yml" --overrides \
    "port=${9}" "host=${10:-localhost}" "task_name=$2" \
    "checkpoint_path=$bundle/action_expert.pt" "action_grounding_checkpoint_path=$bundle/action_grounding.pt" \
    "dataset_stats_path=$bundle/dataset_stats.json" "wan_model_dir=$asset_root/weights/checkpoints/Wan2.1-I2V-14B-480P" \
    "rynnbrain_vl_model_dir=$asset_root/weights/checkpoints/RynnBrain-8B"
