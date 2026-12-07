#!/usr/bin/env bash
set -euo pipefail
if (( $# < 4 )); then
    echo "Usage: $0 <bench_name> <ckpt_name> <env_cfg_type> <action_type> --data ROOT [extra_args...]" >&2
    exit 2
fi
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${policy_dir}/sft_paths.sh"
motubrain_paths "$1" "$2" "$3" "$4"
shift 4
exec python -m motubrain_sft.cli prepare --recipe "${recipe}" --format xpolicylab-hdf5 \
    --output "${policy_dir}/checkpoints/.prepared/${run_name}" "$@"
