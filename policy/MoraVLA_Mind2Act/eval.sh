#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
# Positional XPolicyLab mode uses a public scene spec as the task argument.
if [[ $# == 10 && $1 != -* && $2 != -* ]]; then
    if [[ $1 != Mind2Act || $4 != arx_x5 || $5 != ee || $6 != 0 ]]; then
        echo "Expected Mind2Act SPEC CKPT arx_x5 ee 0 GPU SIM_GPU POLICY_ENV SIM_ENV" >&2
        exit 2
    fi
    resolve_python() {
        if [[ -x "$1/bin/python" ]]; then
            printf '%s\n' "$1/bin/python"
        elif [[ -f "$1" && -x "$1" ]]; then
            printf '%s\n' "$1"
        else
            conda run -n "$1" python -c 'import sys; print(sys.executable)'
        fi
    }
    export MORA_PYTHON
    MORA_PYTHON=$(resolve_python "$9")
    sim_python=$(resolve_python "${10}")
    set -- Mind2Act --spec "$2" --checkpoint "$3" --gpu-id "$7" --env-gpu-id "$8" \
        --sim-python "$sim_python" --asset-root "${MIND2ACT_ASSET_ROOT:?Set the public scene asset root}" \
        --backbone-config "${MORA_BACKBONE_CONFIG:?Set the Qwen config.json}" \
        --client-source-root "${MIND2ACT_CLIENT_ROOT:?Set the pinned client checkout}" \
        --run-dir "${MIND2ACT_RUN_DIR:?Use a new run directory}"
fi
export PYTHONPATH="$repo/..:$repo${PYTHONPATH:+:$PYTHONPATH}"
exec "${MORA_PYTHON:-python3}" -B -m XPolicyLab.policy.MoraVLA_Mind2Act.launch "$@"
