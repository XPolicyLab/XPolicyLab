#!/bin/bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${POLICY_DIR}/../_mevoy_wam/launch.sh"
mevoy_client RoboDojo_real "$@"
