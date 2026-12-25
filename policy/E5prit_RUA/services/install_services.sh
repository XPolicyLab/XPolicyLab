#!/bin/bash
# Install dependencies for the three E5prit_RUA local GPU services.
# Usage: bash services/install_services.sh [sam3|moge3|wam4d|all]
set -euo pipefail

SVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-all}"

SAM3_PYTHON="${SAM3_PYTHON:-python3}"
MOGE3_PYTHON="${MOGE3_PYTHON:-python3}"
WAM4D_PYTHON="${WAM4D_PYTHON:-python3}"

INSTALL_TORCH="${INSTALL_TORCH:-0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.10.0}"
TORCHVISION_SPEC="${TORCHVISION_SPEC:-torchvision==0.25.0}"
SAM3_GIT_REF="${SAM3_GIT_REF:-8a0d491}"

maybe_install_torch() {
    local py="$1"
    if [[ "${INSTALL_TORCH}" == "1" ]]; then
        echo "[INSTALL-SERVICES] Installing ${TORCH_SPEC} ${TORCHVISION_SPEC} into ${py} (${TORCH_INDEX_URL})"
        "${py}" -m pip install --index-url "${TORCH_INDEX_URL}" "${TORCH_SPEC}" "${TORCHVISION_SPEC}"
    fi
}

install_sam3() {
    echo "[INSTALL-SERVICES] Installing SAM 3.1 service deps into ${SAM3_PYTHON}"
    maybe_install_torch "${SAM3_PYTHON}"
    "${SAM3_PYTHON}" -m pip install -r "${SVC_DIR}/requirements-sam3.txt"
    if [[ -n "${SAM3_REPO:-}" ]]; then
        if [[ ! -d "${SAM3_REPO}" ]]; then
            echo "[INSTALL-SERVICES][ERROR] SAM3_REPO does not exist: ${SAM3_REPO}" >&2
            exit 2
        fi
        "${SAM3_PYTHON}" -m pip install -e "${SAM3_REPO}" --no-deps
    else
        echo "[INSTALL-SERVICES] Note: install upstream SAM 3 separately if not already present:"
        echo "  ${SAM3_PYTHON} -m pip install --no-deps git+https://github.com/facebookresearch/sam3.git@${SAM3_GIT_REF}"
    fi
}

install_moge3() {
    echo "[INSTALL-SERVICES] Installing MoGe-3 service deps into ${MOGE3_PYTHON}"
    maybe_install_torch "${MOGE3_PYTHON}"
    "${MOGE3_PYTHON}" -m pip install -r "${SVC_DIR}/requirements-moge3.txt"
    if [[ -n "${MOGE_SRC:-}" ]]; then
        if [[ ! -d "${MOGE_SRC}" ]]; then
            echo "[INSTALL-SERVICES][ERROR] MOGE_SRC does not exist: ${MOGE_SRC}" >&2
            exit 2
        fi
        echo "[INSTALL-SERVICES] MOGE_SRC configured (${MOGE_SRC}); start_services.sh will pass --moge-src automatically."
    else
        echo "[INSTALL-SERVICES] Note: provide MOGE_SRC containing MoGe/, utils3d/, and FlexGEMM/ (or install them --no-deps):"
        echo "  - https://github.com/microsoft/MoGe"
        echo "  - https://github.com/EasternJournalist/utils3d-moge@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
        echo "  - https://github.com/JeffreyXiang/FlexGEMM@b2fadb29d41846c7981ade6801ffc689fae119cf"
    fi
}

install_wam4d() {
    echo "[INSTALL-SERVICES] Installing 4D-WAM service deps into ${WAM4D_PYTHON}"
    maybe_install_torch "${WAM4D_PYTHON}"
    "${WAM4D_PYTHON}" -m pip install -r "${SVC_DIR}/requirements-wam4d.txt"
}

case "${TARGET}" in
    sam3)
        install_sam3
        ;;
    moge3)
        install_moge3
        ;;
    wam4d)
        install_wam4d
        ;;
    all)
        install_sam3
        install_moge3
        install_wam4d
        ;;
    *)
        echo "Usage: $0 [sam3|moge3|wam4d|all]" >&2
        exit 2
        ;;
esac

echo "[INSTALL-SERVICES] Done (${TARGET})."
