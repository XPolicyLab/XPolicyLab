#!/usr/bin/env bash
# Source on each training node. All paths can be overridden before sourcing.
export XX_WAM_MEM_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export XX_WAM_MEM_ENV="${XX_WAM_MEM_ENV:-/workspace/mnt/sppro/haocui/Software/miniconda3/envs/xx-wam-mem}"
export PYTHON_BIN="$XX_WAM_MEM_ENV/bin/python"
export PATH="$XX_WAM_MEM_ENV/bin:$PATH"
export PYTHONPATH="$XX_WAM_MEM_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
# Do not inject the host CUDA 12.8 libraries into the CUDA 13 PyTorch environment.
export LD_LIBRARY_PATH="${XX_WAM_MEM_LD_LIBRARY_PATH:-}"
if [[ -n "${XX_WAM_MEM_CUDA_HOME:-}" ]]; then
  export CUDA_HOME="$XX_WAM_MEM_CUDA_HOME"
elif [[ -x "$XX_WAM_MEM_ENV/lib/python3.10/site-packages/nvidia/cu13/bin/nvcc" ]]; then
  export CUDA_HOME="$XX_WAM_MEM_ENV/lib/python3.10/site-packages/nvidia/cu13"
elif [[ -x "$XX_WAM_MEM_ENV/bin/nvcc" ]]; then
  export CUDA_HOME="$XX_WAM_MEM_ENV"
fi
export XX_WAM_MEM_SOURCE="${XX_WAM_MEM_SOURCE:-$XX_WAM_MEM_REPO/../data/RoboDojo_ee_lerobot_v30_video}"
export XX_WAM_MEM_MEDIA_ROOT="${XX_WAM_MEM_MEDIA_ROOT:-$XX_WAM_MEM_REPO/data/robodojo_media}"
export XX_WAM_MEM_PREPARED="${XX_WAM_MEM_PREPARED:-$XX_WAM_MEM_REPO/data/robodojo}"
export XX_WAM_MEM_WAN_ROOT="${XX_WAM_MEM_WAN_ROOT:-$XX_WAM_MEM_REPO/weights/checkpoints/Wan2.1-I2V-14B-480P}"
export XX_WAM_MEM_ACTION_GROUNDING_INIT="${XX_WAM_MEM_ACTION_GROUNDING_INIT:-$XX_WAM_MEM_REPO/weights/checkpoints/initialization/robodojo_his10k.pt}"
export XX_WAM_MEM_ACTION_EXPERT_INIT="${XX_WAM_MEM_ACTION_EXPERT_INIT:-$XX_WAM_MEM_REPO/weights/init/action2b_from_his10k.pt}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$XX_WAM_MEM_REPO/runs/cache/torch_extensions}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
