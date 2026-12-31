#!/usr/bin/env bash
set -euo pipefail
root=${MEVOY_WAM_ROOT:?Set MEVOY_WAM_ROOT to the released MevoY-WAM checkout}
test "$(git -C "$root" rev-parse HEAD)" = 53aa835d601110776dad9e80e8aadd112f057b57
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec python "$root/posttrain/robotwin/train_preview.py" "$@"
fi
exec bash "$root/posttrain/robotwin/train-preview.sh" "$@"
