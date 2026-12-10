#!/bin/bash
# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/install.sh.
# Changes: rewritten. It prepares the two things the policy needs besides the policy environment (the planner's
# Python environment and the codex program, both under runtime/), and checks the policy environment's imports.
#
# InnerLoop: prepare the planner's side of the policy.
#
#   bash install.sh [--planner-python <python 3.10+>] [--policy-env <env dir or python>]
#                   [--skip-planner-env] [--skip-codex]
#   bash install.sh --link <RoboDojo checkout>
#
# 1. runtime/planner-env        a virtual environment with requirements-planner.txt: the planner process and the
#                               Python workspace run in it (deploy.yml agent_python)
# 2. runtime/codex-0.170.0      the codex program the planner starts (deploy.yml codex_bin): the Linux x86_64 wheel
#                               openai-codex-cli-bin 0.170.0 from PyPI, checked against the hashes below
# 3. --policy-env               checks that the policy environment (torch, cuRobo, XPolicyLab's dependencies) has
#                               what the policy server imports; nothing is installed into it
# --link (development layout only) links this folder into a RoboDojo checkout as XPolicyLab/policy/InnerLoop.
#
# Nothing here reads, asks for or stores the model API key: see README.md, "Model API access".
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
RUNTIME="${SCRIPT_DIR}/runtime"
CODEX_VERSION="0.170.0"
CODEX_DIR="${RUNTIME}/codex-${CODEX_VERSION}"
CODEX_WHEEL_URL="https://files.pythonhosted.org/packages/d7/bd/e2865281f097e504fb00ee2fe08be5ea59f86e1f61b8620352c39bbf20ad/openai_codex_cli_bin-0.170.0-py3-none-musllinux_1_1_x86_64.whl"
CODEX_WHEEL_SHA256="39ef5c0544b43bfc4faf5cc8673cc6dc8ba90c199fdaf46c27cbb3019dbf0ce0"
CODEX_BIN_SHA256="880819aab735adcf16f36cd628940b9f1e652a36c01d10a5d32f83cc84902971"

planner_python="${PLANNER_PYTHON:-}"; policy_env=""; do_planner=1; do_codex=1; link_target=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --planner-python) planner_python="${2:?--planner-python needs a value}"; shift 2 ;;
        --policy-env) policy_env="${2:?--policy-env needs a value}"; shift 2 ;;
        --skip-planner-env) do_planner=0; shift ;;
        --skip-codex) do_codex=0; shift ;;
        --link) link_target="${2:?--link needs a RoboDojo checkout}"; shift 2 ;;
        -h|--help) sed -n '8,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[install] unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -n "${link_target}" ]]; then
    ROBODOJO="$(cd "${link_target}" && pwd)"
    [[ -d "${ROBODOJO}/XPolicyLab/policy" ]] || { echo "[install] no XPolicyLab/policy in ${ROBODOJO}" >&2; exit 1; }
    ln -sfn "${SCRIPT_DIR}" "${ROBODOJO}/XPolicyLab/policy/InnerLoop"
    echo "[install] linked ${ROBODOJO}/XPolicyLab/policy/InnerLoop -> ${SCRIPT_DIR}"
    exit 0
fi

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo "[install] Linux x86_64 only" >&2; exit 1; }
mkdir -p "${RUNTIME}"

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

if [[ ${do_planner} -eq 1 ]]; then
    if [[ -x "${RUNTIME}/planner-env/bin/python" ]]; then
        echo "[install] runtime/planner-env exists: left as it is"
    else
        if [[ -z "${planner_python}" ]]; then
            for candidate in python3.11 python3.12 python3.10 python3; do
                if command -v "${candidate}" >/dev/null 2>&1; then planner_python="$(command -v "${candidate}")"; break; fi
            done
        fi
        [[ -n "${planner_python}" ]] || { echo "[install] no Python found: name one with --planner-python" >&2; exit 1; }
        "${planner_python}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
            || { echo "[install] ${planner_python} is older than Python 3.10" >&2; exit 1; }
        echo "[install] planner environment from ${planner_python}"
        "${planner_python}" -m venv "${RUNTIME}/planner-env"
        "${RUNTIME}/planner-env/bin/python" -m pip install --quiet --upgrade pip
        "${RUNTIME}/planner-env/bin/python" -m pip install --quiet -r "${SCRIPT_DIR}/requirements-planner.txt"
    fi
    "${RUNTIME}/planner-env/bin/python" - <<'PY'
import importlib.metadata as metadata
import numpy, scipy, PIL, cv2, openai_codex  # noqa: F401,E401
print("[install] planner environment ok:", ", ".join(f"{name} {metadata.version(name)}" for name in
      ("openai-codex", "numpy", "scipy", "pillow", "opencv-python-headless")))
PY
fi

if [[ ${do_codex} -eq 1 ]]; then
    if [[ -x "${CODEX_DIR}/bin/codex" && "$(sha256_of "${CODEX_DIR}/bin/codex")" == "${CODEX_BIN_SHA256}" ]]; then
        echo "[install] runtime/codex-${CODEX_VERSION} exists and matches: left as it is"
    else
        wheel="$(mktemp "${RUNTIME}/codex_wheel.XXXXXX")"
        trap 'rm -f "${wheel}"' EXIT
        echo "[install] fetching the codex ${CODEX_VERSION} program (about 190 MB)"
        curl --fail --location --silent --show-error --retry 3 -o "${wheel}" "${CODEX_WHEEL_URL}"
        [[ "$(sha256_of "${wheel}")" == "${CODEX_WHEEL_SHA256}" ]] \
            || { echo "[install] the downloaded wheel does not match its recorded hash" >&2; exit 1; }
        rm -rf "${CODEX_DIR}.partial"
        python3 - "${wheel}" "${CODEX_DIR}.partial" <<'PY'
import os
import sys
import zipfile

wheel, target = sys.argv[1], sys.argv[2]
prefix = "codex_cli_bin/"
with zipfile.ZipFile(wheel) as archive:
    for name in archive.namelist():
        if not name.startswith(prefix) or name.endswith("/") or name == prefix + "__init__.py":
            continue
        path = os.path.join(target, name[len(prefix):])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with archive.open(name) as source, open(path, "wb") as sink:
            while chunk := source.read(1 << 20):
                sink.write(chunk)
        parts = name[len(prefix):].split("/")
        if parts[0] in ("bin", "codex-path") or "bin" in parts[:-1] or parts[-1] == "bwrap":
            os.chmod(path, 0o755)
PY
        [[ "$(sha256_of "${CODEX_DIR}.partial/bin/codex")" == "${CODEX_BIN_SHA256}" ]] \
            || { echo "[install] the unpacked codex program does not match its recorded hash" >&2; exit 1; }
        rm -rf "${CODEX_DIR}"; mv "${CODEX_DIR}.partial" "${CODEX_DIR}"
        rm -f "${wheel}"; trap - EXIT
    fi
    echo "[install] $("${CODEX_DIR}/bin/codex" --version) at runtime/codex-${CODEX_VERSION}/bin/codex"
fi

if [[ -n "${policy_env}" ]]; then
    if [[ -x "${policy_env}/bin/python" ]]; then policy_python="${policy_env}/bin/python"; else policy_python="${policy_env}"; fi
    "${policy_python}" - <<'PY'
import importlib.metadata as metadata
import msgpack_numpy, PIL, scipy, transforms3d, websockets, yaml  # noqa: F401,E401
import torch
from curobo.inverse_kinematics import InverseKinematics  # noqa: F401
from curobo.motion_planner import MotionPlanner  # noqa: F401
major = int(metadata.version("websockets").split(".")[0])
assert major >= 14, f"websockets {metadata.version('websockets')}: XPolicyLab's server needs 14 or newer"
assert torch.cuda.is_available(), "CUDA is not available in the policy environment"
print("[install] policy environment ok: torch", torch.__version__, "| websockets", metadata.version("websockets"),
      "| GPU", torch.cuda.get_device_name(0))
PY
fi
echo "[install] done"
