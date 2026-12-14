#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/training_common.sh"
if [[ ${1:-} == pipeline ]]; then
  shift
  exec "$python_bin" -m logic_s0_5.recursive_trainer --pipeline "$@"
fi
if [[ ${1:-} == self_distill ]]; then
  shift
  exec "$python_bin" -m logic_s0_5.recursive_trainer "$@"
fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  exec "$python_bin" -m vpp2.cli train --help
fi
xpl="$(cd "$LOGIC_POLICY_DIR/../.." && pwd)"
if [[ $(bash "$xpl/utils/get_action_dim.sh" "$xpl/.." arx_x5 ee) != 16 ]]; then
  echo "The registered arx_x5 action size does not match EE16." >&2
  exit 1
fi
export NNODES="${NNODES:-${WORLD_SIZE:-12}}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ -z "${NODE_RANK:-}" && -n "${RANK:-}" ]]; then export NODE_RANK="$RANK"; fi
export REQUIRE_RDMA="${REQUIRE_RDMA:-1}"
exec bash "$source_dir/scripts/train.sh" "$@"
