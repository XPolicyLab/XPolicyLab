#!/usr/bin/env bash
# Install KnowinAgent and XPolicyLab websocket server/client dependencies without clobbering simulator torch/numpy.
set -euo pipefail

client_python=${1:?usage: bash install.sh CLIENT_PYTHON [SERVER_PYTHON]}
server_python=${2:-${client_python}}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${XPOLICYLAB_ROOT:-${SCRIPT_DIR}/../..}" && pwd)"
PACKAGE_ROOT="$("${server_python}" "${SCRIPT_DIR}/_paths.py")"

TMP_CONSTRAINTS=""
cleanup() {
    if [[ -n "${TMP_CONSTRAINTS}" && -f "${TMP_CONSTRAINTS}" ]]; then
        rm -f "${TMP_CONSTRAINTS}"
    fi
}
trap cleanup EXIT

pip_install() {
    local py=$1; shift
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "${py}" "$@"
    else
        "${py}" -m pip install "$@"
    fi
}

install_xpolicylab_deps() {
    local py=$1
    local need_pillow=${2:-0}
    local numpy_ver
    numpy_ver="$("${py}" -c 'import importlib.util
if importlib.util.find_spec("numpy"):
    import numpy
    print(numpy.__version__)
' 2>/dev/null || true)"

    local pkgs=("websockets>=14.0" "msgpack>=1.0.8" "msgpack-numpy>=0.4.8" "pyyaml>=6" "pydantic>=2.5")
    if [[ -z "${numpy_ver}" ]]; then
        pkgs+=("numpy>=1.23")
    fi
    if ! "${py}" -c 'import cv2' >/dev/null 2>&1; then
        pkgs+=("opencv-python-headless>=4.8")
    fi
    if ! "${py}" -c 'import h5py' >/dev/null 2>&1; then
        pkgs+=("h5py>=3.8")
    fi
    if [[ "${need_pillow}" == "1" ]] && ! "${py}" -c 'import PIL' >/dev/null 2>&1; then
        pkgs+=("pillow>=10.0")
    fi

    if [[ -n "${numpy_ver}" ]]; then
        TMP_CONSTRAINTS="$(mktemp "${TMPDIR:-/tmp}/knowin-numpy-constraint.XXXXXX")"
        printf 'numpy==%s\n' "${numpy_ver}" > "${TMP_CONSTRAINTS}"
        pip_install "${py}" -c "${TMP_CONSTRAINTS}" "${pkgs[@]}"
        rm -f "${TMP_CONSTRAINTS}"
        TMP_CONSTRAINTS=""
    else
        pip_install "${py}" "${pkgs[@]}"
    fi
}

install_xpolicylab_deps "${server_python}" 1
pip_install "${server_python}" --no-deps -e "${PACKAGE_ROOT}"
if [[ "${server_python}" != "${client_python}" ]]; then
    install_xpolicylab_deps "${client_python}" 0
fi

# Verify server environment imports (policy server hosts KnowinAgent runtime over standard WebSocket RPC).
"${server_python}" - "${XPL_ROOT}" "$(basename "${SCRIPT_DIR}")" <<'PY'
import importlib, importlib.util, os, sys
xpl_root, policy_name = sys.argv[1], sys.argv[2]
for mod in (
    "numpy",
    "PIL",
    "yaml",
    "cv2",
    "h5py",
    "websockets",
    "msgpack",
    "msgpack_numpy",
    "pydantic",
    "knowin_agent.backends.robodojo.official",
    "knowin_agent.backends.robodojo.rpc",
    "knowin_agent.bridge.host",
):
    importlib.import_module(mod)
if os.path.isfile(os.path.join(xpl_root, "setup_policy_server.py")) and os.path.isdir(os.path.join(xpl_root, "utils")):
    bench_root = os.path.dirname(xpl_root)
    for p in (xpl_root, bench_root):
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.import_module("client_server.tcp.model_server")
    if importlib.util.find_spec("XPolicyLab") is not None:
        importlib.import_module("client_server.ws.model_server")
        importlib.import_module(f"XPolicyLab.policy.{policy_name}.model")
print("[KnowinAgent][INSTALL] server environment ready")
PY

# Verify client environment imports (env client speaks standard XPolicyLab WebSocket RPC only).
"${client_python}" - "${XPL_ROOT}" "$(basename "${SCRIPT_DIR}")" <<'PY'
import importlib, importlib.util, os, sys
xpl_root, policy_name = sys.argv[1], sys.argv[2]
for mod in ("numpy", "yaml", "cv2", "h5py", "websockets", "msgpack", "msgpack_numpy", "pydantic"):
    importlib.import_module(mod)
if os.path.isfile(os.path.join(xpl_root, "setup_policy_server.py")) and os.path.isdir(os.path.join(xpl_root, "utils")):
    bench_root = os.path.dirname(xpl_root)
    for p in (xpl_root, bench_root):
        if p not in sys.path:
            sys.path.insert(0, p)
    if importlib.util.find_spec("XPolicyLab") is not None:
        importlib.import_module("client_server.ws.model_client")
        importlib.import_module(f"XPolicyLab.policy.{policy_name}.deploy")
print("[KnowinAgent][INSTALL] client environment ready")
PY
echo "[KnowinAgent][INSTALL] install perception services via services/install_services.sh and configure Codex CLI."
