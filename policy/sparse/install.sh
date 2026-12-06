#!/usr/bin/env bash
# Creates the five Python environments listed in README.md under <ENV_ROOT>:
# Python 3.11 for the policy, model-loop and demonstration environments, Python 3.12 for the two perception services.
set -euo pipefail
[[ $# -eq 1 ]] || { echo "Usage: $0 <ENV_ROOT>" >&2; exit 2; }
ENV_ROOT="$(mkdir -p "$1" && cd "$1" && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PY311="${PYTHON311:-python3.11}"
PY312="${PYTHON312:-python3.12}"
for item in "sparse-policy:requirements-sparse-policy.txt:${PY311}" "sparse-agent:requirements-sparse-agent.txt:${PY311}" \
            "sparse-demo:requirements-demo.txt:${PY311}" "sparse-sam3:requirements-sam3.txt:${PY312}" \
            "sparse-stereo:requirements-stereo.txt:${PY312}"; do
    name="${item%%:*}"; rest="${item#*:}"; req="${rest%%:*}"; PY="${rest#*:}"
    echo "[install] ${name}"
    "${PY}" -m venv "${ENV_ROOT}/${name}"
    "${ENV_ROOT}/${name}/bin/python" -m pip install --upgrade pip
    "${ENV_ROOT}/${name}/bin/python" -m pip install -r "${SCRIPT_DIR}/${req}"
done
# The policy server and the model loop import XPolicyLab from this checkout.
for name in sparse-policy sparse-agent sparse-demo; do
    "${ENV_ROOT}/${name}/bin/python" -m pip install -e "${XPL_ROOT}"
done
echo "[install] done: ${ENV_ROOT}"
