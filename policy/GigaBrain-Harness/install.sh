#!/bin/bash
# The policy environment of GigaBrain-Harness (the <policy_env> eval.sh is given): what the policy server needs and, with --sam3, what
# its SAM3 service needs.  The environment must exist and run Python 3.11, as RoboDojo's own environment does, e.g.
#   conda create -n raasc python=3.11 -y
#
#   bash install.sh <conda env name or prefix | virtualenv dir> [--sam3 [CHECKPOINT]] [--weights huggingface|modelscope|none]
#
# --sam3     torch 2.7.0 and torchvision 0.22.0 built for CUDA 12.8 (RoboDojo's image is CUDA 12.8; the GPU driver must be 570
#            or newer), timm, SAM3 at the commit our evaluations ran (RLinf/sam3 c1f6b1e) and what it imports without
#            declaring it; then the weights at CHECKPOINT (default <this dir>/checkpoints/sam3.pt, where the service looks)
#            unless a file is there already.
# --weights  where the weights come from: huggingface (default; facebook/sam3 is gated: accept its terms on the model page,
#            then set HF_TOKEN or run `hf auth login`), modelscope (its mirror of facebook/sam3, no token), none (put them
#            there yourself, or name another file with GIGABRAIN_RAASC_SAM3_CHECKPOINT in gigabrain_raasc.env).
# TORCH_INDEX_URL and SAM3_SOURCE replace the torch index and the SAM3 source (a mirror, or a local checkout of the same
# commit, for hosts without download.pytorch.org or GitHub); pip's own index settings (PIP_INDEX_URL, pip.conf) apply to the rest.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "$here/../.." && pwd)"
usage="usage: install.sh <conda env | virtualenv dir> [--sam3 [CHECKPOINT]] [--weights huggingface|modelscope|none]"
target=${1:?$usage}
shift
sam3=0; checkpoint="$here/checkpoints/sam3.pt"; weights=huggingface
while [ $# -gt 0 ]; do
  case "$1" in
    --sam3) sam3=1; if [ -n "${2:-}" ] && [ "${2#--}" = "$2" ]; then checkpoint=$2; shift; fi ;;
    --weights) weights=${2:?$usage}; shift ;;
    *) echo "unknown argument: $1 ($usage)" >&2; exit 2 ;;
  esac
  shift
done
case "$weights" in huggingface|modelscope|none) ;; *) echo "--weights: huggingface, modelscope or none" >&2; exit 2 ;; esac

if [ -x "$target/bin/python" ]; then py="$target/bin/python"
else source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$target"; py=python; fi
"$py" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)' || {
  echo "[install] the environment runs Python $("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])'); GigaBrain-Harness and RoboDojo use 3.11" >&2; exit 1; }

# One set of pins for every pip call, so that no later package moves an earlier one: SAM3 needs numpy 1.x (and with it the
# last OpenCV line that supports numpy 1.x); torch and torchvision stay the CUDA 12.8 build installed below.
pins="$(mktemp)"
trap 'rm -f "$pins"' EXIT
printf '%s\n' "numpy>=1.26,<2" "opencv-python-headless<4.12" > "$pins"
[ "$sam3" = 1 ] && printf '%s\n' "torch==2.7.0" "torchvision==0.22.0" >> "$pins"
pip_install() { "$py" -m pip install -c "$pins" "$@"; }

echo "[install] XPolicyLab's policy server ($xpl_root) and GigaBrain-Harness's requirements"
if [ -f "$xpl_root/pyproject.toml" ] && [ -f "$xpl_root/setup_policy_server.py" ]; then
  pip_install -e "$xpl_root"
else
  echo "[install] $xpl_root is not an XPolicyLab checkout: its server's packages are not installed" >&2
fi
pip_install -r "$here/requirements.txt"
PYTHONPATH="$(dirname "$xpl_root")" "$py" - "$(basename "$here")" <<'PY'
import importlib
import sys
import XPolicyLab.client_server

importlib.import_module(f"XPolicyLab.policy.{sys.argv[1]}.model")
print("[install] GigaBrain-Harness and XPolicyLab import")
PY
[ "$sam3" = 1 ] || exit 0

echo "[install] torch 2.7.0 + torchvision 0.22.0 (CUDA 12.8), SAM3 and what it imports"
pip_install torch==2.7.0 torchvision==0.22.0 --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
pip_install timm==1.0.30 einops pycocotools psutil huggingface_hub \
    "${SAM3_SOURCE:-git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8}"
"$py" - <<'PY'
import torch
from sam3.model_builder import build_sam3_image_model  # noqa: F401 - what services/sam3_server.py builds
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
print(f"[install] SAM3 imports; torch {torch.__version__} (CUDA {torch.version.cuda}), GPU visible here: {torch.cuda.is_available()}")
PY

if [ -s "$checkpoint" ]; then echo "[install] SAM3 weights already at $checkpoint"; exit 0; fi
if [ "$weights" = none ]; then echo "[install] no SAM3 weights at $checkpoint: put sam3.pt there or name it in gigabrain_raasc.env"; exit 0; fi
mkdir -p "$(dirname "$checkpoint")"
part=$(mktemp -d "$(dirname "$checkpoint")/.sam3-download.XXXXXX")
trap 'rm -f "$pins"; rm -rf "$part"' EXIT
echo "[install] SAM3 weights from $weights into $checkpoint (3.4 GB)"
if [ "$weights" = modelscope ]; then
  pip_install modelscope
  "$py" - "$part" <<'PY'
import sys
from modelscope.hub.file_download import model_file_download
print(model_file_download("facebook/sam3", "sam3.pt", local_dir=sys.argv[1]))
PY
else
  # the token comes from HF_TOKEN or the login's token file; it is never put on a command line
  "$py" - "$part" <<'PY'
import sys
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
try:
    print(hf_hub_download("facebook/sam3", "sam3.pt", local_dir=sys.argv[1]))
except (GatedRepoError, RepositoryNotFoundError) as exc:
    sys.exit("facebook/sam3 is gated: accept its terms on huggingface.co, then set HF_TOKEN or run `hf auth login`; "
             f"or use --weights modelscope ({type(exc).__name__})")
PY
fi
[ -s "$part/sam3.pt" ] || { echo "[install] the download left no sam3.pt" >&2; exit 1; }
mv "$part/sam3.pt" "$checkpoint"
echo "[install] SAM3 weights at $checkpoint ($(du -h "$checkpoint" | cut -f1))"
