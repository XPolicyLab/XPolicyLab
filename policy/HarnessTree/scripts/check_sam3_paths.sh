#!/usr/bin/env bash
# Local alignment check for SAM3 download / serve / client paths (no GPU required).
#   bash scripts/check_sam3_paths.sh
# Optional: CHECK_SAM3_CKPT=/path/to/sam3.pt to verify a weight file's sha256.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPECT_SHA256="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
CKPT_DEFAULT="${HERE}/checkpoints/sam3/sam3.pt"
SERVE="${HERE}/scripts/serve_sam3.py"
CLIENT="${HERE}/sam3_http_client.py"
MODEL="${HERE}/model.py"
DEPLOY="${HERE}/deploy.yml"
DL="${HERE}/download_checkpoint.sh"
fail=0

echo "[check] POLICY_DIR=${HERE}"
for path in "${SERVE}" "${CLIENT}" "${MODEL}" "${DEPLOY}" "${DL}"; do
  if [[ -f "${path}" ]]; then
    echo "[check] present: ${path}"
  else
    echo "[check][ERROR] missing: ${path}" >&2
    fail=1
  fi
done

# Routes / defaults must stay aligned.
if ! grep -q '"/segment"' "${CLIENT}" || ! grep -q '"/segment_point"' "${CLIENT}"; then
  echo "[check][ERROR] sam3_http_client.py missing /segment or /segment_point" >&2
  fail=1
else
  echo "[check] client routes: /segment + /segment_point"
fi
if ! grep -q '"/segment"' "${SERVE}" || ! grep -q '"/segment_point"' "${SERVE}"; then
  echo "[check][ERROR] serve_sam3.py missing /segment or /segment_point" >&2
  fail=1
else
  echo "[check] serve routes: /segment + /segment_point"
fi
if ! grep -q 'HARNESS_SAM3_URL' "${MODEL}"; then
  echo "[check][ERROR] model.py does not read HARNESS_SAM3_URL" >&2
  fail=1
fi
if ! grep -q 'http://127.0.0.1:8810' "${MODEL}" "${DEPLOY}" "${CLIENT}"; then
  echo "[check][ERROR] default URL http://127.0.0.1:8810 not consistent" >&2
  fail=1
else
  echo "[check] default URL: http://127.0.0.1:8810 (model / deploy.yml / client)"
fi
if ! grep -q 'checkpoints/sam3' "${DL}" || ! grep -q 'sam3\.pt' "${DL}"; then
  echo "[check][ERROR] download_checkpoint.sh OUT path unexpected" >&2
  fail=1
else
  echo "[check] download target: ${HERE}/checkpoints/sam3/sam3.pt"
fi
if ! grep -q "${EXPECT_SHA256}" "${DL}"; then
  echo "[check][ERROR] download_checkpoint.sh SHA-256 pin mismatch" >&2
  fail=1
else
  echo "[check] download SHA-256 pin: ${EXPECT_SHA256}"
fi

CKPT="${CHECK_SAM3_CKPT:-${CKPT_DEFAULT}}"
if [[ -f "${CKPT}" ]]; then
  got="$(python3 - <<'PY' "${CKPT}"
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print(h.hexdigest())
PY
)"
  if [[ "${got}" == "${EXPECT_SHA256}" ]]; then
    echo "[check] weight hash OK: ${CKPT}"
  else
    echo "[check][ERROR] weight hash mismatch for ${CKPT}: got ${got}" >&2
    fail=1
  fi
else
  echo "[check] weight not present at ${CKPT} (ok if not downloaded yet; set CHECK_SAM3_CKPT=... to verify)"
fi

if [[ "${fail}" -ne 0 ]]; then
  echo "[check] FAIL" >&2
  exit 1
fi
echo "[check] PASS"
