#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == RoboDojo ]]; then
    source "$here/training/standard.sh"
    if (( $# > 5 )); then
        echo "Expected RoboDojo <ckpt_name> arx_x5 ee [expert_data_num]" >&2
        exit 2
    fi
    setting=$(run_name "$1" "$2" "$3" "$4")
    export OUTPUT_DIR="${OUTPUT_DIR:-$here/data/$setting}"
    exec bash "$here/../Rex_M1_preview/process_data.sh" "$1" all "$3" "$4" "${5:-}"
fi
export PYTHONPATH="$here/../Rex_M1_preview/rex_m1${PYTHONPATH:+:$PYTHONPATH}"
exec python "$here/training/prepare.py" "$@"
