#!/usr/bin/env bash
# Run on the policy host and keep this process alive for the evaluation.
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model_python="${1:?Usage: start_services.sh MODEL_PYTHON DA3_PYTHON WEIGHTS_DIR LOG_DIR}"
da3_python="${2:?missing DA3 Python}"
weights="$(cd "${3:?missing weights directory}" && pwd)"
logs="${4:?missing log directory}"
mkdir -p "$logs"
export PYTHONPATH="$policy_dir/runtime:$policy_dir/runtime/src${PYTHONPATH:+:$PYTHONPATH}"
export GRASPGENX_CHECKPOINT_DIR="$weights"
export GRASPGENX_GRIPPER_CFG_DIR="$weights/gripper_descriptions"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
mkdir -p "$GRASPGENX_GRIPPER_CFG_DIR"
pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
"$model_python" -u -m tools.perception_server --checkpoint "$weights/sam2.1_hiera_tiny.pt" \
    --device cuda --port 8097 >"$logs/sam.log" 2>&1 &
pids+=("$!")
"$model_python" -u -m tools.grasp_model_server --checkpoints "$weights/graspgenx" \
    --port 8098 >"$logs/grasp.log" 2>&1 &
pids+=("$!")
"$da3_python" -u -m tools.reconstruction_server --model "$weights/da3" \
    --device cuda --port 8099 >"$logs/da3.log" 2>&1 &
pids+=("$!")
wait -n
