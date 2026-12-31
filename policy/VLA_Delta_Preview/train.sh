#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == RoboDojo ]]; then
    source "$here/training/standard.sh"
    if [[ $# -lt 6 || ! "$5" =~ ^[0-9]+$ || ! "$6" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "Expected RoboDojo <ckpt_name> arx_x5 ee <seed> <gpu_id[,gpu_id...]>" >&2
        exit 2
    fi
    setting=$(run_name "$1" "$2" "$3" "$4")
    run=$(run_name "$1" "$2" "$3" "$4" "$5")
    seed=$5
    export CUDA_VISIBLE_DEVICES="$6"
    IFS=, read -ra devices <<< "$6"
    export NPROC_PER_NODE="${#devices[@]}"
    shift 6
    set -- --action-only --seed "$seed" --base "${BASE:-$here/checkpoints/Xiaomi-Robotics-1-5B/model_states.pt}" \
        --downstream "${DOWNSTREAM:-$here/data/$setting}" --output "$here/checkpoints/$run" "$@"
fi
export PYTHONPATH="$here/../Rex_M1_preview/rex_m1${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${LOCAL_RANK:-}" || "${1:-}" == --help ]]; then
    exec python "$here/training/train.py" "$@"
fi

nodes=${NNODES:-1}
if [[ ! "$nodes" =~ ^[1-9][0-9]*$ ]]; then
    echo "NNODES must be a positive integer" >&2
    exit 2
fi
if [[ -z "${NPROC_PER_NODE:-}" ]]; then
    if (( 32 % nodes != 0 )); then
        echo "Set NPROC_PER_NODE explicitly when NNODES does not divide 32" >&2
        exit 2
    fi
    NPROC_PER_NODE=$((32 / nodes))
fi
if [[ ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "NPROC_PER_NODE must be a positive integer" >&2
    exit 2
fi
if (( nodes > 1 )); then
    : "${MASTER_ADDR:?Set MASTER_ADDR to the rank-zero host}"
    if [[ ! "${NODE_RANK:-}" =~ ^(0|[1-9][0-9]*)$ ]] || (( NODE_RANK >= nodes )); then
        echo "Set NODE_RANK between 0 and $((nodes - 1))" >&2
        exit 2
    fi
    exec torchrun --nnodes="$nodes" --node-rank="$NODE_RANK" \
        --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}" \
        --nproc-per-node="$NPROC_PER_NODE" "$here/training/train.py" "$@"
fi
if (( NPROC_PER_NODE == 1 )); then
    exec python "$here/training/train.py" "$@"
fi
exec torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" "$here/training/train.py" "$@"
