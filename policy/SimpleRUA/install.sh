#!/usr/bin/env bash
# SimpleRUA holds no VLA checkpoint. Install the client-side `robot-use-interface`
# (`ari`) package and lightweight MCP runtime dependencies into the RoboDojo client Python.
# Usage:
#   bash install.sh /path/to/python [rui_repo_root_or_git_url]
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "[INSTALL][ERROR] usage: bash install.sh /path/to/python [rui_repo_root_or_git_url]" >&2
    exit 1
fi

python_bin=$1
if [[ ! -x "${python_bin}" ]]; then
    if ! command -v "${python_bin}" >/dev/null 2>&1; then
        echo "[INSTALL][ERROR] Python not found: ${python_bin}" >&2
        exit 1
    fi
    python_bin="$(command -v "${python_bin}")"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

is_rui_repo() {
    local dir=$1
    [[ -f "${dir}/pyproject.toml" ]] && grep -Eq '^[[:space:]]*name[[:space:]]*=[[:space:]]*"robot-use-interface"' "${dir}/pyproject.toml"
}

target_spec="${2:-}"
install_editable=0

if [[ -n "${target_spec}" ]]; then
    if [[ -d "${target_spec}" ]]; then
        if ! is_rui_repo "${target_spec}"; then
            echo "[INSTALL][ERROR] Directory is not the robot-use-interface (RUI) repository: ${target_spec}" >&2
            exit 1
        fi
        target_spec="$(cd "${target_spec}" && pwd)"
        install_editable=1
    fi
else
    candidate_root="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    if is_rui_repo "${candidate_root}"; then
        target_spec="${candidate_root}"
        install_editable=1
    else
        echo "[INSTALL][ERROR] Cannot auto-locate SimpleRUA repo from ${SCRIPT_DIR}." >&2
        echo "[INSTALL][ERROR] When copied into XPolicyLab/policy/SimpleRUA, pass the checkout path or git URL explicitly:" >&2
        echo "[INSTALL][ERROR]   bash install.sh ${python_bin} /path/to/SimpleRUA" >&2
        echo "[INSTALL][ERROR]   bash install.sh ${python_bin} git+https://github.com/zhanxch/SimpleRUA.git@<commit>" >&2
        exit 1
    fi
fi

if command -v uv >/dev/null 2>&1; then
    if [[ "${install_editable}" -eq 1 ]]; then
        uv pip install --python "${python_bin}" -e "${target_spec}"
    else
        uv pip install --python "${python_bin}" "${target_spec}"
    fi
else
    if [[ "${install_editable}" -eq 1 ]]; then
        "${python_bin}" -m pip install -e "${target_spec}"
    else
        "${python_bin}" -m pip install "${target_spec}"
    fi
fi

"${python_bin}" -c "import ari, mcp, uvicorn, yaml, PIL, numpy, scipy; print('[INSTALL] verified imports ok:', ari.__file__)"
echo "[INSTALL] SimpleRUA dependencies installed into ${python_bin}."
echo "[INSTALL] Ensure @openai/codex is installed and configure OPENAI_API_KEY (or codex login) before running evaluation."
