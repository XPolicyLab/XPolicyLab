#!/usr/bin/env bash
set -euo pipefail
bench_name=$1
ckpt_name=$2
env_cfg_type=$3
action_type=$4
seed=$5
gpu_id=$6
num_gpus=${7:-}
if [[ "$action_type" != "ee" ]]; then
    echo "Noe-0-Preview requires action_type=ee" >&2
    exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
config="${NOE_CONFIG_PATH:-${SCRIPT_DIR}/configs/spaceaug_global.yaml}"
configured_output_root="$(python -c 'import sys; from noe_robotwin.config import load_config; c=load_config(sys.argv[1]); print(c.get("training", {}).get("output_root") or "")' "$config")"
output_root="${NOE_OUTPUT_ROOT:-${configured_output_root:-${SCRIPT_DIR}/checkpoints}}"
output="${output_root}/${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}-${seed}"
upstream="$(python -c 'import sys; from noe_robotwin.config import load_config; print(load_config(sys.argv[1])["runtime"]["parent_checkpoint"])' "$config")"
if [[ -z "$num_gpus" ]]; then
    IFS=',' read -ra gpu_list <<< "$gpu_id"
    num_gpus=${#gpu_list[@]}
fi
python - "$config" "$bench_name" "$env_cfg_type" "$seed" <<'CHECK'
import sys
from noe_robotwin.config import load_config, require_contract
config = load_config(sys.argv[1])
require_contract(config)
if sys.argv[2] != "RoboTwin" or sys.argv[3] not in ("agilex", "aloha_agilex"):
    raise SystemExit("This recipe supports RoboTwin Aloha-AgileX only")
if int(sys.argv[4]) != config["training"]["seed"]:
    raise SystemExit("CLI seed must match training.seed in YAML")
CHECK
export CUDA_VISIBLE_DEVICES="$gpu_id"
exec torchrun \
    --nnodes="${NOE_NNODES:-1}" \
    --node_rank="${NOE_NODE_RANK:-0}" \
    --nproc_per_node="$num_gpus" \
    --master_addr="${NOE_MASTER_ADDR:-127.0.0.1}" \
    --master_port="${NOE_MASTER_PORT:-29500}" \
    -m noe_robotwin.train --config "$config" --checkpoint "$upstream" --output "$output"
