#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/vendor${PYTHONPATH:+:${PYTHONPATH}}"

python -m compileall -q noe_robotwin vendor/noe_wam model.py deploy.py
python -m unittest -v \
  tests.test_contracts_unittest \
  tests.test_deploy \
  tests.test_preprocess_unittest \
  tests.test_native_data \
  tests.test_prompt \
  tests.test_training_contract \
  tests.test_space_aug \
  tests.test_pooled_global_stats \
  tests.test_eval_schedule \
  tests.test_verify_dataset \
  tests.test_eval_fleet \
  tests.test_xpl_contract \
  tests.test_xpl_adapter \
  tests.test_pruned_runtime \
  tests.test_portability \
  tests.test_prepare_local_config
