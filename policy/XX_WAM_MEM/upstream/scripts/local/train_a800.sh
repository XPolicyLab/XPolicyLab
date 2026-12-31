#!/usr/bin/env bash
set -euo pipefail
export XX_WAM_MEM_TRAIN_CONFIG="${XX_WAM_MEM_TRAIN_CONFIG:-configs/robodojo/train_a800.yaml}"
export XX_WAM_MEM_ACCELERATE_CONFIG="${XX_WAM_MEM_ACCELERATE_CONFIG:-configs/robodojo/accelerate_zero2.yaml}"
if [[ "${1:-}" == --probe ]]; then
  shift
  exec bash "$(dirname "${BASH_SOURCE[0]}")/train_joint.sh" --probe \
    output_dir=runs/robodojo_joint2b_a800_probe preflight.evaluate_at_end=true "$@"
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/train_joint.sh" "$@"
