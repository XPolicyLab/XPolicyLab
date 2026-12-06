#!/usr/bin/env bash
# Downloads the two perception models used by sparse and checks them against pinned SHA-256 values.
#   bash policy/sparse/tools/download_models.sh <MODEL_ROOT>
# Result:
#   <MODEL_ROOT>/sam3/sam3.pt                              -> sam3_server.py --checkpoint
#   <MODEL_ROOT>/FoundationStereo/                         -> stereo_server.py --model-root
# Optional: HF_TOKEN (facebook/sam3 on Hugging Face is gated), HF_ENDPOINT, SAM3_SOURCE=hf|modelscope.
set -euo pipefail
[[ $# -eq 1 ]] || { echo "Usage: $0 <MODEL_ROOT>" >&2; exit 2; }
ROOT="$(mkdir -p "$1" && cd "$1" && pwd)"
HF="${HF_ENDPOINT:-https://huggingface.co}"

SAM3_SHA=9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
FS_COMMIT=6e8806816b533e4d13ddbb95ffa907b797060a62
FS_WEIGHTS_REPO=shriarul5273/FoundationStereo_models   # copy of NVlabs checkpoint 23-51-11 (ViT-L)
FS_PTH_SHA=60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1
FS_CFG_SHA=a9d9dd2137c30edc2236194f62df14d222dad5fd3287a33c7540b543bb93853f

fetch() {  # url, output, sha256, [header]
    local url="$1" out="$2" sha="$3" header="${4:-}"
    if [[ -f "$out" ]] && echo "${sha}  ${out}" | sha256sum -c --status; then echo "[ok] $(basename "$out") already present"; return; fi
    echo "[get] ${url}"
    if [[ -n "$header" ]]; then curl -fL --connect-timeout 30 -C - -H "$header" -o "$out" "$url"; else curl -fL --connect-timeout 30 -C - -o "$out" "$url"; fi
    echo "${sha}  ${out}" | sha256sum -c --status || { echo "[error] SHA-256 mismatch: ${out}" >&2; exit 1; }
    echo "[ok] $(basename "$out") verified"
}

# --- SAM3 weights (code is installed by install.sh from facebookresearch/sam3 at a pinned commit) ---
mkdir -p "${ROOT}/sam3"
if [[ "${SAM3_SOURCE:-}" == hf || ( -z "${SAM3_SOURCE:-}" && -n "${HF_TOKEN:-}" ) ]]; then
    fetch "${HF}/facebook/sam3/resolve/main/sam3.pt" "${ROOT}/sam3/sam3.pt" "${SAM3_SHA}" "Authorization: Bearer ${HF_TOKEN:?HF_TOKEN is required for facebook/sam3}"
else
    fetch "https://www.modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt" "${ROOT}/sam3/sam3.pt" "${SAM3_SHA}"
fi

# --- FoundationStereo code at a pinned commit, with two offline-loading edits ---
FS="${ROOT}/FoundationStereo"
if [[ ! -f "${FS}/core/foundation_stereo.py" ]]; then
    tmp="$(mktemp -d)"
    curl -fL --connect-timeout 30 -o "${tmp}/fs.zip" "https://codeload.github.com/NVlabs/FoundationStereo/zip/${FS_COMMIT}"
    python3 -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "${tmp}/fs.zip" "${tmp}"
    mv "${tmp}/FoundationStereo-${FS_COMMIT}" "${FS}"; rm -rf "${tmp}"
fi
# The checkpoint contains every weight, so the backbones are built without downloading pretrained weights:
# DINOv2 is loaded from the copy shipped inside the repository, EdgeNeXt is created untrained.
python3 - "${FS}" <<'PY'
import pathlib, sys
fs = pathlib.Path(sys.argv[1])
edits = [
 ('depth_anything/dpt.py',
  "torch.hub.load('facebookresearch/dinov2', 'dinov2_{:}14'.format(encoder), pretrained=pretrained_dino)",
  "torch.hub.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'dinov2'), 'dinov2_{:}14'.format(encoder), source='local', pretrained=False)"),
 ('core/extractor.py',
  "timm.create_model('edgenext_small', pretrained=True, features_only=False)",
  "timm.create_model('edgenext_small', pretrained=False, features_only=False)"),
]
for rel, old, new in edits:
    f = fs / rel; s = f.read_text()
    if new in s: continue
    assert s.count(old) == 1, f'unexpected content in {rel}'
    f.write_text(s.replace(old, new)); print('[edit]', rel)
PY

# --- FoundationStereo weights ---
mkdir -p "${FS}/pretrained_models/23-51-11"
for item in "cfg.yaml:${FS_CFG_SHA}" "model_best_bp2.pth:${FS_PTH_SHA}"; do
    fetch "${HF}/${FS_WEIGHTS_REPO}/resolve/main/pretrained_models/23-51-11/${item%%:*}" "${FS}/pretrained_models/23-51-11/${item%%:*}" "${item##*:}"
done
echo "[done] SAM3: ${ROOT}/sam3/sam3.pt   FoundationStereo: ${FS}"
