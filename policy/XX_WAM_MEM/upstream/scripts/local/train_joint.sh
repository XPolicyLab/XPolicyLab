#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$XX_WAM_MEM_REPO"
if [[ "${1:-}" == --help ]]; then
  echo 'Usage: bash scripts/local/train_joint.sh [--probe] [--dry-run] [key=value ...]'
  echo 'Default topology: NNODES=12 NPROC_PER_NODE=8; set NODE_RANK and MASTER_ADDR per node.'
  exit 0
fi
dry_run=0
for argument in "$@"; do
  [[ "$argument" != --dry-run ]] || dry_run=1
done
if [[ "$dry_run" == 0 ]]; then
  for required in "$XX_WAM_MEM_SOURCE/source_manifest.json" "$XX_WAM_MEM_PREPARED/train.csv" \
      "$XX_WAM_MEM_PREPARED/val.csv" "$XX_WAM_MEM_PREPARED/dataset_stats.json" \
      "$XX_WAM_MEM_ACTION_GROUNDING_INIT" "$XX_WAM_MEM_ACTION_EXPERT_INIT"; do
    [[ -s "$required" ]] || { echo "Missing required training input: $required" >&2; exit 2; }
  done
  "$PYTHON_BIN" - "$XX_WAM_MEM_SOURCE/source_manifest.json" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1]))
if manifest.get('status') != 'verified' or manifest.get('revision') != 'cefcfbbf2497103fe46b99039dbd381976fe4a42' or len(manifest.get('files', {})) != 326:
    raise SystemExit('Training requires the complete, verified original EE16 export.')
PY
fi
export NNODES="${NNODES:-12}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export REQUIRE_RDMA="${REQUIRE_RDMA:-1}"
mode=()
if [[ "${1:-}" == --probe ]]; then
  shift
  mode=(output_dir=runs/robodojo_joint2b_probe max_steps=20 eval_at_start=false
        eval_every=0 save_every=20 preflight.enabled=true preflight.expected_steps=20
        profiling.enabled=true)
fi
exec bash scripts/robodojo/train.sh \
  "paths.wan=$XX_WAM_MEM_WAN_ROOT" "paths.action_grounding_init=$XX_WAM_MEM_ACTION_GROUNDING_INIT" \
  "paths.action_expert_init=$XX_WAM_MEM_ACTION_EXPERT_INIT" "paths.data=$XX_WAM_MEM_PREPARED" \
  "paths.media=$XX_WAM_MEM_MEDIA_ROOT" "${mode[@]}" "$@"
