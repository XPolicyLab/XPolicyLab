#!/usr/bin/env bash
set -euo pipefail

bench_name=$1
ckpt_name=$2
env_cfg_type=$3
action_type=$4
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="${NOE_CONFIG_PATH:-${SCRIPT_DIR}/configs/spaceaug_global.yaml}"

if [[ "$bench_name" != "RoboTwin" || "$action_type" != "ee" ]]; then
    echo "Noe-0-Preview supports bench_name=RoboTwin and action_type=ee" >&2
    exit 2
fi

[[ "$env_cfg_type" == agilex || "$env_cfg_type" == aloha_agilex ]] || {
    echo "Expected AgileX EEF16 dataset" >&2
    exit 2
}
echo "Verifying the prepared LeRobot v2.1 export for ${bench_name}/${ckpt_name}; no conversion is performed."
python "$SCRIPT_DIR/tools/verify_dataset.py" --config "$config" --full
