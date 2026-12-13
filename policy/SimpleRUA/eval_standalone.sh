#!/usr/bin/env bash
# Standalone pure-API SSH RoboDojo evaluation launcher aligned with deploy.yml (gpt-6.3-astra xhigh, 18->6 cache).
# Usage:
#   OPENAI_API_KEY=... OPENAI_BASE_URL=... bash deploy/robodojo_xpolicylab/eval_standalone.sh \
#     --task stack_bowls --variant standard --seed 1 --layout 0 --output ./runs/eval_stack_bowls
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
exec "${PYTHON_BIN}" -u "${REPO_ROOT}/scripts/run_robodojo_compliant.py" \
  --model gpt-6.3-astra \
  --effort xhigh \
  --max-images 6 \
  --image-prune-trigger 18 \
  --max-wall-seconds 7200 \
  "$@"
