#!/usr/bin/env bash
# Run once on every allocated node. CLI config overrides take precedence.
set -euo pipefail

fail() { echo "ERROR: $*" >&2; exit 2; }

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"
export XX_WAM_MEM_TRAIN_CONFIG="${XX_WAM_MEM_TRAIN_CONFIG:-configs/robodojo/train_a800_joint_xx_open_rynnbrain_15K.yaml}"
# Sourcing the generic env.sh beforehand must not select its old single-source
set_recipe_path() {
  local variable="$1" previous="$2" desired="$3"
  if [[ -z "${!variable:-}" || "${!variable}" == "$repo_root/$previous" || "${!variable}" == "$previous" ]]; then
    printf -v "$variable" '%s' "$repo_root/$desired"
  fi
  export "$variable"
}
vl_data=data/robodojo_joint_xx_open_rynnbrain8b_vl
set_recipe_path XX_WAM_MEM_PREPARED data/robodojo "$vl_data"
set_recipe_path XX_WAM_MEM_PREPARED data/robodojo_future_state "$vl_data"
set_recipe_path XX_WAM_MEM_PREPARED data/robodojo_joint_add10task_261113 "$vl_data"
set_recipe_path XX_WAM_MEM_PREPARED data/robodojo_joint_xx_open "$vl_data"
set_recipe_path XX_WAM_MEM_MEDIA_ROOT data/robodojo_media data
set_recipe_path XX_WAM_MEM_ACTION_GROUNDING_INIT weights/checkpoints/initialization/robodojo_his10k.pt weights/robodojo_release/checkpoints/joint2b_s40000/action_grounding.pt
set_recipe_path XX_WAM_MEM_ACTION_EXPERT_INIT weights/init/action2b_from_his10k.pt weights/robodojo_release/checkpoints/joint2b_s40000/action_expert.pt
source scripts/local/env.sh

export NNODES="${NNODES:-44}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${GPUS_PER_NODE:-8}}"
export GPUS_PER_NODE="$NPROC_PER_NODE"
export NODE_RANK="${NODE_RANK:-${RANK:-}}"
export MASTER_PORT="${MASTER_PORT:-29531}"
export RDZV_TIMEOUT="${RDZV_TIMEOUT:-3600}"
export DRYRUN="${DRYRUN:-0}"
export SMOKE="${SMOKE:-0}"

# Keep CLI flags after all config overrides for the training argument parser.
overrides=()
for argument in "$@"; do
  case "$argument" in
    --help|-h|help)
      cat <<'HELP'
Usage: bash train_submit_xx_wam_rb.sh [--dry-run] [--probe] [key=value ...]
Defaults to 44 nodes x 8 GPUs, microbatch 2, accumulation 1, global batch 704.
Uses configs/robodojo/train_a800_joint_xx_open_rynnbrain_15K.yaml.
Starts at step 0 with joint2b_s40000 release weights and a fresh optimizer.
HELP
      exit 0 ;;
    --dry-run) export DRYRUN=1 ;;
    --probe) export SMOKE=1 ;;
    --allow-batch-change) ;; # This recipe differs from the reference global batch 288.
    *) overrides+=("$argument") ;;
  esac
done

for key in NNODES NPROC_PER_NODE MASTER_PORT RDZV_TIMEOUT; do
  [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || fail "$key must be a positive integer"
done
((MASTER_PORT <= 65535)) || fail "MASTER_PORT must be in [1,65535]"
[[ "$DRYRUN" =~ ^[01]$ && "$SMOKE" =~ ^[01]$ ]] || fail "DRYRUN/SMOKE must be 0 or 1"
if ((NNODES > 1)); then
  [[ -n "$NODE_RANK" ]] || fail "Set NODE_RANK or RANK on every node"
  [[ -n "${MASTER_ADDR:-}" ]] || fail "Set MASTER_ADDR on every node"
  case "$MASTER_ADDR" in
    localhost|localhost.*|127.*|::1|0.0.0.0) fail "MASTER_ADDR must be reachable by all nodes" ;;
  esac
else
  export NODE_RANK="${NODE_RANK:-0}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi
[[ "$NODE_RANK" =~ ^(0|[1-9][0-9]*)$ ]] && ((NODE_RANK < NNODES)) || fail "NODE_RANK must be in [0, NNODES)"
[[ -x "$PYTHON_BIN" ]] || fail "Missing environment Python: $PYTHON_BIN"

mode=()
output_dir="runs/robodojo_joint_xx_open_rynnbrain_15K_${NNODES}nodes_$(TZ=Asia/Shanghai date +%y%m%d)"
if [[ "$SMOKE" == 1 ]]; then
  mode=(--probe)
  output_dir="${output_dir}_probe"
fi

train_defaults=(
  batch_size=2
  gradient_accumulation_steps=1
  model.future_state_head.enabled=false
  model.mot_checkpoint_whole_layer=false
  model.mot_checkpoint_mixed_attn=true
  model.action_grounding_dit_config.use_gradient_checkpointing=true
  model.action_expert_dit_config.use_gradient_checkpointing=true
)
if [[ "$SMOKE" == 1 ]]; then
  # Override the generic probe's max_steps=20 without shortening the LR schedule.
  train_defaults+=(max_steps=15000 stop_after_steps=20)
fi
flags=(--allow-batch-change)
if [[ "$DRYRUN" == 1 ]]; then flags+=(--dry-run); fi

echo "Node $NODE_RANK/$NNODES: $NPROC_PER_NODE GPUs per node, $((NNODES * NPROC_PER_NODE)) total; master=$MASTER_ADDR:$MASTER_PORT; rendezvous=${RDZV_TIMEOUT}s" >&2
echo "Environment=$XX_WAM_MEM_ENV; smoke=$SMOKE; dryrun=$DRYRUN" >&2
exec bash scripts/local/train_a800.sh "${mode[@]}" \
  "output_dir=$output_dir" "${train_defaults[@]}" "${overrides[@]}" "${flags[@]}"
