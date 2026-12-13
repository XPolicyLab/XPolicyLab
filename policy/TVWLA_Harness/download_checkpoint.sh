#!/usr/bin/env bash
# Download & SHA-256 verify frozen 463,634-parameter Mini-TWM + Residual PPO checkpoint
# for TVWLA_Harness v7.0 (trained solely on independent Dual ARX X5A MuJoCo DR env).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${SCRIPT_DIR}/checkpoints/tvwla_arx_x5a_v7_frozen"
TARGET_FILE="${TARGET_DIR}/tvwla_arx_x5a_v7_frozen.pt"
EXPECTED_SHA256="5142aa8783b939ecb65eb2b06df47744db9820e13146b395d976b7711e6ff586"
DEFAULT_URL="https://github.com/Haojae/XPolicyLab/releases/download/tvwla-harness-v7.0/tvwla_arx_x5a_v7_frozen.pt"
CKPT_URL="${TVWLA_CHECKPOINT_URL:-${DEFAULT_URL}}"

mkdir -p "${TARGET_DIR}"

verify_sha256() {
    local file="$1"
    python3 - "${file}" "${EXPECTED_SHA256}" <<'PY'
import hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
exp = sys.argv[2]
if not p.is_file():
    raise SystemExit(1)
got = hashlib.sha256(p.read_bytes()).hexdigest()
if got != exp:
    print(f"[TVWLA_Harness] SHA-256 mismatch: expected {exp}, got {got}", file=sys.stderr)
    raise SystemExit(2)
print(f"[TVWLA_Harness] Verified frozen checkpoint ({p.stat().st_size} bytes, sha256={got[:16]}...)")
PY
}

if verify_sha256 "${TARGET_FILE}" 2>/dev/null; then
    exit 0
fi

# Fallback 1: check vendored or outer workspace copy if present
for CAND in \
    "${SCRIPT_DIR}/vendor/RoboDojo/frozen_weights/tvwla_arx_x5a_v7_frozen.pt" \
    "${SCRIPT_DIR}/../../../../RoboDojo/checkpoints/tvwla_arx_x5a_v7_frozen.pt"
do
    if [[ -f "${CAND}" ]]; then
        cp "${CAND}" "${TARGET_FILE}"
        if verify_sha256 "${TARGET_FILE}"; then
            exit 0
        fi
    fi
done

echo "[TVWLA_Harness] Downloading frozen checkpoint from ${CKPT_URL} ..."
curl -fL --retry 3 --retry-delay 2 -o "${TARGET_FILE}" "${CKPT_URL}"
verify_sha256 "${TARGET_FILE}"
