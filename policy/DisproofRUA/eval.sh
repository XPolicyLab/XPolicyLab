#!/usr/bin/env bash
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
robodojo_root="$(cd "$policy_dir/../../.." && pwd)"
exec bash "$robodojo_root/scripts/internal/run_policy_eval.sh" "$policy_dir" "$@"
