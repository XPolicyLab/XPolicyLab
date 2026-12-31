#!/usr/bin/env bash
# Prepare the public SDK interpreter once, outside private worktrees and results.
set -euo pipefail
environment=${1:?Usage: setup_agent_python.sh /absolute/path/to/agent-environment}
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
case "$environment" in
  /*) ;;
  *) echo 'Agent environment must be an absolute path' >&2; exit 1 ;;
esac
sdk_python=${DISPROOF_RUA_SETUP_PYTHON:-python3.11}
"$sdk_python" -m venv "$environment"
"$environment/bin/python" -m pip install "$project"
"$environment/bin/python" -c 'import numpy, scipy, cv2, shapely, PIL, httpx; print("Agent SDK dependencies ready")'
