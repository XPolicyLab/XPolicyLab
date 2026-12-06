#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 || $1 != RoboDojo || $3 != arx_x5 || $4 != joint || ! $2 =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
    echo 'Usage: process_data.sh RoboDojo <label> arx_x5 joint [episode_limit] [--task task_name]' >&2
    exit 2
fi
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
index="$policy_dir/data/$1-$2-$3-$4.h5"
export PYTHONPATH="$policy_dir/../../..${PYTHONPATH:+:$PYTHONPATH}"
shift 4
limit=()
if [[ $# -gt 0 && $1 != --* ]]; then
    if [[ -n $1 ]]; then limit=(--limit "$1"); fi
    shift
fi
exec python -m XPolicyLab.policy.Meituan_Robotics_0.training_data \
    --data-root "${MR0_DATA_ROOT:?Set MR0_DATA_ROOT to the RoboDojo HDF5 root}" \
    --assets "${ROBODOJO_ASSET_ROOT:-$policy_dir/checkpoints/mr0_width_130k}" \
    --output "$index" ${limit[@]+"${limit[@]}"} "$@"
