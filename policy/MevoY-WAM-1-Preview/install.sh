#!/usr/bin/env bash
set -euo pipefail
root=${MEVOY_WAM_ROOT:?Set MEVOY_WAM_ROOT to the released MevoY-WAM checkout}
test "$(git -C "$root" rev-parse HEAD)" = 53aa835d601110776dad9e80e8aadd112f057b57
xpl=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# Use the release installer, including the pinned serial evaluator bridge.
bash "$root/integrations/robotwin/policy/MevoY-WAM-1-Preview/install.sh" "$root" "$xpl"
python -m mevoy_wam.install --benchmark robotwin --model MevoY-WAM-1-Preview "$@"
