#!/usr/bin/env bash
# Build the policy environment with uv from pyproject.toml + uv.lock.
# Usage: bash install.sh [env_dir]   (default <RoboDojo root>/envs/HyperBrain-RSI)
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

# Outside this directory: the executor's sandbox does not read a Python installation inside it.
export UV_PROJECT_ENVIRONMENT="${1:-$(cd ../../.. && pwd)/envs/HyperBrain-RSI}"
# Keep uv's Python next to the env (a shell may point UV_PYTHON_INSTALL_DIR at a slow network disk),
# and copy files out of the cache, which can live on another filesystem.
export UV_PYTHON_INSTALL_DIR="$(dirname "$UV_PROJECT_ENVIRONMENT")/uv-python"
export UV_LINK_MODE=copy
# cuRobo is a git dependency on GitHub. Fetch its pinned commit from a local clone when one has it:
# CUROBO_GIT_DIR or RoboDojo's own third_party/curobo.
curobo_rev=$(grep -o 'yuechen0614/curobo", rev = "[0-9a-f]*' pyproject.toml | grep -o '[0-9a-f]*$')
for dir in "${CUROBO_GIT_DIR:-}" ../../../third_party/curobo; do
    if [[ -n "$dir" ]] && git -C "$dir" cat-file -e "${curobo_rev}^{commit}" 2>/dev/null; then
        export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.$(cd "$dir" && pwd).insteadOf" \
               GIT_CONFIG_VALUE_0=https://github.com/yuechen0614/curobo
        echo "[install] cuRobo ${curobo_rev:0:7} from $dir"
        break
    fi
done

command -v uv >/dev/null || { echo "[install] uv not found: https://docs.astral.sh/uv/" >&2; exit 1; }

if [[ -f uv.lock ]]; then
    uv sync --locked    # fails if uv.lock is out of date with pyproject.toml; run `uv lock` first
else
    uv sync
fi
"$UV_PROJECT_ENVIRONMENT/bin/python" -c "import sys; print('[install] ready:', sys.prefix, sys.version.split()[0])"
