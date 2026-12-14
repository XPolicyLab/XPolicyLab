#!/usr/bin/env bash
# Download & SHA-256 verify frozen checkpoints for TVWLA_Harness v9.2 (`Agent + 5B Wan-DynamicMoT WAM + 463k Tactile Reflex`):
#   1. `tvwla_arx_x5a_v7_frozen.pt` (463,634-parameter Mini-TWM + Residual PPO tactile reflex, independent MuJoCo DR)
#   2. `open-gigaai/GigaBrain-0.8-WAM-RoboDojo-Sim` (Apache-2.0 pretrained 5B DynamicMoT World-Action backbone, ~25 GB)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TACTILE_SHA256="5142aa8783b939ecb65eb2b06df47744db9820e13146b395d976b7711e6ff586"
WAN_SHARD1_SHA256="8994ec31910d13009f9534eaa5e064434263c7e397f0ca80089dc88820ebe85b"
WAN_SHARD2_SHA256="ff81ef65450f91a2234a759960609ec9025ecaab5d94220f85b4a5b65bf46130"
WAN_SHARD3_SHA256="1061b068ebd82ca1165348c980263bf6f2d4507db488049bd090ccff4c40dc2b"

TACTILE_URL="${TVWLA_CHECKPOINT_URL:-https://github.com/Haojae/XPolicyLab/releases/download/tvwla-harness-v9.2/tvwla_arx_x5a_v7_frozen.pt}"
WAN_HF_REPO="${TVWLA_WAN_HF_REPO:-open-gigaai/GigaBrain-0.8-WAM-RoboDojo-Sim}"

V7_DIR="${SCRIPT_DIR}/checkpoints/tvwla_arx_x5a_v7_frozen"
V9_DIR="${SCRIPT_DIR}/checkpoints/tvwla_arx_x5a_v9_frozen"
WAN_DIR="${SCRIPT_DIR}/checkpoints/GigaBrain-0.8-WAM-RoboDojo-Sim"
mkdir -p "${V7_DIR}" "${V9_DIR}"

verify_sha256() {
    local file="$1"
    local expected="$2"
    python3 - "${file}" "${expected}" <<'PY'
import hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
exp = sys.argv[2]
if not p.is_file():
    raise SystemExit(1)
h = hashlib.sha256()
with p.open("rb") as f:
    for chunk in iter(lambda: f.read(8 * 1048576), b""):
        h.update(chunk)
got = h.hexdigest()
if got != exp:
    print(f"[TVWLA_Harness] SHA-256 mismatch for {p.name}: expected {exp}, got {got}", file=sys.stderr)
    raise SystemExit(2)
print(f"[TVWLA_Harness] Verified {p.name} ({p.stat().st_size:,} bytes, sha256={got[:16]}...)")
PY
}

fetch_or_copy() {
    local target="$1"
    local expected="$2"
    local url="$3"
    shift 3
    if verify_sha256 "${target}" "${expected}" 2>/dev/null; then
        return 0
    fi
    for cand in "$@"; do
        if [[ -f "${cand}" ]]; then
            cp "${cand}" "${target}"
            if verify_sha256 "${target}" "${expected}"; then
                return 0
            fi
        fi
    done
    echo "[TVWLA_Harness] Downloading $(basename "${target}") from ${url} ..."
    curl -fL --retry 3 --retry-delay 2 -o "${target}" "${url}"
    verify_sha256 "${target}" "${expected}"
}

fetch_or_copy \
    "${V7_DIR}/tvwla_arx_x5a_v7_frozen.pt" \
    "${TACTILE_SHA256}" \
    "${TACTILE_URL}" \
    "${SCRIPT_DIR}/vendor/RoboDojo/frozen_weights/tvwla_arx_x5a_v7_frozen.pt" \
    "${SCRIPT_DIR}/../../../../../checkpoints/tvwla_arx_x5a_v7_frozen.pt" \
    "${SCRIPT_DIR}/../../../../checkpoints/tvwla_arx_x5a_v7_frozen.pt"

cp "${V7_DIR}/tvwla_arx_x5a_v7_frozen.pt" "${V9_DIR}/tvwla_arx_x5a_v7_frozen.pt"

if [[ "${TVWLA_SKIP_WAN_DOWNLOAD:-0}" == "1" ]]; then
    echo "[TVWLA_Harness] TVWLA_SKIP_WAN_DOWNLOAD=1 set; verified tactile checkpoint only."
    exit 0
fi

# Check optional local cache (`TVWLA_WAN_WAM_CACHE`); otherwise pull from HuggingFace with hf_xet
if [[ -n "${TVWLA_WAN_WAM_CACHE:-}" && -f "${TVWLA_WAN_WAM_CACHE}/config.yaml" && ! -f "${WAN_DIR}/config.yaml" ]]; then
    ln -sfn "${TVWLA_WAN_WAM_CACHE}" "${WAN_DIR}"
elif [[ ! -f "${WAN_DIR}/diffusion_pytorch_model-00003-of-00003.safetensors" ]]; then
    mkdir -p "${WAN_DIR}"
    echo "[TVWLA_Harness] Pulling Apache-2.0 5B Wan-DynamicMoT WAM (${WAN_HF_REPO}) -> ${WAN_DIR} ..."
    HF_XET_HIGH_PERFORMANCE=1 python3 - "${WAN_HF_REPO}" "${WAN_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], max_workers=8)
PY
fi

verify_sha256 "${WAN_DIR}/diffusion_pytorch_model-00001-of-00003.safetensors" "${WAN_SHARD1_SHA256}"
verify_sha256 "${WAN_DIR}/diffusion_pytorch_model-00002-of-00003.safetensors" "${WAN_SHARD2_SHA256}"
verify_sha256 "${WAN_DIR}/diffusion_pytorch_model-00003-of-00003.safetensors" "${WAN_SHARD3_SHA256}"

ln -sfn "${WAN_DIR}" "${V9_DIR}/GigaBrain-0.8-WAM-RoboDojo-Sim"
echo "[TVWLA_Harness] All v9.2 checkpoints verified (tactile 463,634 params + 5B Wan-DynamicMoT WAM)."
