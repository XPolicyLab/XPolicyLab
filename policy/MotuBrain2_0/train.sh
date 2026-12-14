#!/usr/bin/env bash
set -euo pipefail
if (( $# < 6 )); then
    echo "Usage: $0 <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id> [extra_args...]" >&2
    exit 2
fi
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${policy_dir}/sft_paths.sh"
motubrain_paths "$1" "$2" "$3" "$4"
data_name="${run_name}"
seed="$5"
gpu_id="$6"
motubrain_paths "$1" "$2" "$3" "$4" "${seed}"
shift 6
export CUDA_VISIBLE_DEVICES="${gpu_id}"
launch=(python -m)
if [[ -n "${MOTUBRAIN_NPROC_PER_NODE:-}" && "${WORLD_SIZE:-1}" == 1 ]]; then
    launch=(torchrun --standalone --nproc-per-node "${MOTUBRAIN_NPROC_PER_NODE}" --module)
fi
exec "${launch[@]}" motubrain_sft.cli train --recipe "${recipe}" \
    --manifest "${policy_dir}/checkpoints/.prepared/${data_name}/dataset.json" --seed "${seed}" \
    --output "${policy_dir}/checkpoints/${run_name}" "$@"
