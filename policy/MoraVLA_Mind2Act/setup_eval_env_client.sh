#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 5 ]]; then
    echo "Usage: $0 SIM_PYTHON SPEC ASSET_ROOT RUN_DIR GPU" >&2
    exit 2
fi
# The evaluator imports its pinned RPC client in an isolated environment.
unset PYTHONPATH
if [[ -n ${MIND2ACT_CLIENT_ROOT:-} ]]; then
    export PYTHONPATH="$MIND2ACT_CLIENT_ROOT"
fi
cd "$(dirname "$1")"
exec "$1" -m mind2act_eval.cli run --spec "$2" --asset-root "$3" \
    --config "$4/config/e2e.json" --e2e --gpu "$5" --output-root "$4/simulation"
