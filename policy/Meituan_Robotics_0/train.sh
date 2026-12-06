#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 6 || $1 != RoboDojo || $3 != arx_x5 || $4 != joint || ! $2 =~ ^[[:alnum:]][[:alnum:]_.-]*$ || ! $5 =~ ^[0-9]+$ ]]; then
    echo 'Usage: train.sh RoboDojo <label> arx_x5 joint <seed> <gpu_ids> [trainer options]' >&2
    exit 2
fi
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$policy_dir/../../.." && pwd)"
index="$policy_dir/data/$1-$2-$3-$4.h5"
label=$2
seed=$5
action_dim=$(bash "$policy_dir/../../utils/get_action_dim.sh" "$workspace" "$3" "$4")
export CUDA_VISIBLE_DEVICES="$6"
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
export PYTHONPATH="$workspace${PYTHONPATH:+:$PYTHONPATH}"
shift 6
launcher=(python -m)
if (( ${#gpus[@]} > 1 )); then
    launcher=(python -m torch.distributed.run --standalone --nproc_per_node="${#gpus[@]}" --module)
fi
exec "${launcher[@]}" XPolicyLab.policy.Meituan_Robotics_0.train --label "$label" --seed "$seed" \
    --index "$index" --action-dim "$action_dim" \
    --assets "${ROBODOJO_ASSET_ROOT:-$policy_dir/checkpoints/mr0_width_130k}" "$@"
