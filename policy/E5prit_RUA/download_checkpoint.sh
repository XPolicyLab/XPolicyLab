#!/bin/bash
# Download model weights required by E5prit_RUA local perception and 4D-WAM services.
# Usage:
#   bash download_checkpoint.sh [TARGET_DIR]  (WAM4D_HF_REPO defaults to E5prit/e5prit_4dwam)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REAL_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
TARGET_DIR="${1:-${SCRIPT_DIR}/weights}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
mkdir -p "${TARGET_DIR}/moge3" "${TARGET_DIR}/sam3" "${TARGET_DIR}/wam4d"

hf_fetch_file() {
    local repo_id="$1"
    local filename="$2"
    local revision="$3"
    local local_dir="$4"
    if command -v hf >/dev/null 2>&1; then
        local -a args=(download "${repo_id}" "${filename}" --local-dir "${local_dir}")
        if [[ -n "${revision}" ]]; then
            args+=(--revision "${revision}")
        fi
        hf "${args[@]}"
        return 0
    fi
    "${PYTHON_BIN}" - "${repo_id}" "${filename}" "${revision}" "${local_dir}" <<'PY'
import sys
try:
    from huggingface_hub import hf_hub_download
except ImportError as exc:
    raise SystemExit(
        "Neither `hf` CLI nor Python `huggingface_hub` is available. "
        "Install with: pip install 'huggingface-hub>=0.24'"
    ) from exc

repo_id, filename, revision, local_dir = sys.argv[1:5]
hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    revision=(revision or None),
    local_dir=local_dir,
)
PY
}

hf_fetch_snapshot() {
    local repo_id="$1"
    local repo_type="$2"
    local revision="$3"
    local local_dir="$4"
    shift 4
    local -a patterns=("$@")
    if command -v hf >/dev/null 2>&1; then
        local -a args=(download "${repo_id}" --repo-type "${repo_type}" --local-dir "${local_dir}")
        if [[ -n "${revision}" ]]; then
            args+=(--revision "${revision}")
        fi
        for pat in "${patterns[@]}"; do
            args+=(--include "${pat}")
        done
        hf "${args[@]}"
        return 0
    fi
    "${PYTHON_BIN}" - "${repo_id}" "${repo_type}" "${revision}" "${local_dir}" "${patterns[@]}" <<'PY'
import sys
try:
    from huggingface_hub import snapshot_download
except ImportError as exc:
    raise SystemExit(
        "Neither `hf` CLI nor Python `huggingface_hub` is available. "
        "Install with: pip install 'huggingface-hub>=0.24'"
    ) from exc

repo_id, repo_type, revision, local_dir = sys.argv[1:5]
patterns = sys.argv[5:] or None
snapshot_download(
    repo_id=repo_id,
    repo_type=repo_type,
    revision=(revision or None),
    local_dir=local_dir,
    allow_patterns=patterns,
)
PY
}

MOGE3_REPO="Ruicheng/moge-3-vitg"
MOGE3_REV="6ef26c5a4b4148dab5ccaacdb08b72dc66380475"
MOGE3_SHA256="ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c"

SAM3_REPO="${SAM3_HF_REPO:-facebook/sam3.1}"
SAM3_FILE="${SAM3_HF_FILE:-sam3.1_multiplex.pt}"
SAM3_REV="${SAM3_HF_REVISION:-}"
if [[ -n "${SAM3_EXPECTED_SHA256+x}" ]]; then
    SAM3_SHA256="${SAM3_EXPECTED_SHA256}"
elif [[ "${SAM3_FILE}" == "sam3.1_multiplex.pt" ]]; then
    SAM3_SHA256="0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
elif [[ "${SAM3_FILE}" == "sam3.pt" ]]; then
    SAM3_SHA256="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
else
    SAM3_SHA256=""
fi

echo "[DOWNLOAD] Fetching ${MOGE3_REPO} (${MOGE3_REV}) -> ${TARGET_DIR}/moge3/model.pt"
hf_fetch_file "${MOGE3_REPO}" "model.pt" "${MOGE3_REV}" "${TARGET_DIR}/moge3"
echo "${MOGE3_SHA256}  ${TARGET_DIR}/moge3/model.pt" | sha256sum -c -

echo "[DOWNLOAD] Fetching ${SAM3_REPO} (${SAM3_FILE}) -> ${TARGET_DIR}/sam3/"
hf_fetch_file "${SAM3_REPO}" "${SAM3_FILE}" "${SAM3_REV}" "${TARGET_DIR}/sam3"
if [[ "${SKIP_SHA256:-0}" != "1" && -n "${SAM3_SHA256}" ]]; then
    echo "${SAM3_SHA256}  ${TARGET_DIR}/sam3/${SAM3_FILE}" | sha256sum -c -
fi

WAM4D_REPO="${WAM4D_HF_REPO:-E5prit/e5prit_4dwam}"
WAM4D_DEFAULT_REV="69e3a35a56260fe00714560c682dbf71c4a164e8"
if [[ -n "${WAM4D_HF_REVISION+x}" ]]; then
    WAM4D_REV="${WAM4D_HF_REVISION}"
elif [[ "${WAM4D_REPO}" == "E5prit/e5prit_4dwam" ]]; then
    WAM4D_REV="${WAM4D_DEFAULT_REV}"
else
    WAM4D_REV=""
fi
echo "[DOWNLOAD] Fetching ${WAM4D_REPO}${WAM4D_REV:+@${WAM4D_REV}} -> ${TARGET_DIR}/wam4d/"
hf_fetch_snapshot "${WAM4D_REPO}" "model" "${WAM4D_REV}" "${TARGET_DIR}/wam4d"

if [[ "${SKIP_SHA256:-0}" != "1" && "${WAM4D_REPO}" == "E5prit/e5prit_4dwam" ]]; then
    sha256sum -c - <<EOF
c7420fabda0a789a715fd3d17ad096f2764247b02ae245b8d85d7d72b9e8c1c8  ${TARGET_DIR}/wam4d/weights/gae4d/gae4d_encoder.safetensors
38c774596e6474c15eb8a0a5021bf8ae4dde3b48b054243064e42e97cbe44750  ${TARGET_DIR}/wam4d/weights/physbrain/model.pt
6ae2ce7298df0b879fbf2eb4fc6d2fc1f850310c35aa95c0768d40dc935e2381  ${TARGET_DIR}/wam4d/weights/wam4d/best.safetensors
EOF
fi

if [[ "${SKIP_PREVIEW_VIDEOS:-0}" != "1" ]]; then
    PREVIEW_REPO="${PREVIEW_VIDEO_HF_REPO:-RoboDojo-Benchmark/RoboDojo}"
    PREVIEW_REV="${PREVIEW_VIDEO_HF_REVISION:-72891601}"
    PREVIEW_DIR="${TARGET_DIR}/preview_videos"
    mkdir -p "${PREVIEW_DIR}"
    echo "[DOWNLOAD] Fetching official RGB-only preview videos ${PREVIEW_REPO}@${PREVIEW_REV} -> ${PREVIEW_DIR}/"
    hf_fetch_snapshot "${PREVIEW_REPO}" "dataset" "${PREVIEW_REV}" "${PREVIEW_DIR}" \
        "*/arx_x5/preview_video/*.mp4" \
        "*/arx_x5/preview_video/**/*.mp4" \
        "data/*/arx_x5/preview_video/*.mp4" \
        "data/*/arx_x5/preview_video/**/*.mp4" \
        "data/RoboDojo/*/arx_x5/preview_video/*.mp4" \
        "data/RoboDojo/*/arx_x5/preview_video/**/*.mp4"

    if [[ -n "$(find "${PREVIEW_DIR}" -type l | head -n 1)" ]]; then
        echo "[DOWNLOAD][ERROR] symlink found under ${PREVIEW_DIR}" >&2
        exit 1
    fi
    forbidden_file="$(find "${PREVIEW_DIR}" -type f \( -name '*.parquet' -o -name '*.hdf5' -o -name '*.h5' -o -name '*.npz' -o -name '*.pt' -o -name '*.pth' -o -name '*.pkl' \) | head -n 1)"
    if [[ -n "${forbidden_file}" ]]; then
        echo "[DOWNLOAD][ERROR] forbidden non-RGB trajectory/state file found under ${PREVIEW_DIR}: ${forbidden_file}" >&2
        exit 1
    fi
    mp4_count="$(find "${PREVIEW_DIR}" -type f -name '*.mp4' | wc -l | tr -d ' ')"
    if [[ "${mp4_count}" -eq 0 ]]; then
        echo "[DOWNLOAD][ERROR] no official preview .mp4 files downloaded under ${PREVIEW_DIR}" >&2
        exit 1
    fi
    echo "[DOWNLOAD] Verified ${mp4_count} official preview .mp4 files under ${PREVIEW_DIR} (zero symlinks/trajectory files)"
else
    echo "[DOWNLOAD] Skipping official preview video download (SKIP_PREVIEW_VIDEOS=1)"
fi

if [[ -f "${REAL_DIR}/e5prit_rua/__init__.py" ]]; then
    E5PRIT_ROOT="${REAL_DIR}"
else
    E5PRIT_ROOT="$(cd "${REAL_DIR}/../.." && pwd)"
fi
CAD_FILE="${E5PRIT_ROOT}/e5prit_rua/core/ops/assets/wrist_finger_silhouettes.npz"
test -f "${CAD_FILE}" && echo "[DOWNLOAD] Verified bundled CAD asset: ${CAD_FILE}"
