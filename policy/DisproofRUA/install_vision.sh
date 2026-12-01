#!/usr/bin/env bash
# Run with Python 3.11 and a CUDA compiler; set the architecture for your GPU.
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model_python="${1:?Usage: install_vision.sh MODEL_PYTHON DA3_PYTHON SOURCES_DIR}"
da3_python="${2:?missing DA3 Python}"
sources="${3:?missing source directory}"
: "${TORCH_CUDA_ARCH_LIST:?Set the architecture for this host, e.g. 8.9 for L40S}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" MAX_JOBS="${MAX_JOBS:-6}" FORCE_CUDA=1
export SAM2_BUILD_CUDA=0
mkdir -p "$sources"

checkout() {
    if [[ ! -d "$3/.git" ]]; then
        git init -q "$3"
        git -C "$3" remote add origin "$1"
    fi
    git -C "$3" fetch --depth 1 origin "$2"
    git -C "$3" checkout --detach FETCH_HEAD
}
grasp="$sources/GraspGenX"
pointnet="$sources/Pointnet2_PyTorch"
da3="$sources/Depth-Anything-3"
checkout https://github.com/NVlabs/GraspGenX.git b9429097728cb1c430dd78b92edf17ba318aad03 "$grasp"
checkout https://github.com/erikwijmans/Pointnet2_PyTorch.git b5ceb6d9ca0467ea34beb81023f96ee82228f626 "$pointnet"
checkout https://github.com/ByteDance-Seed/Depth-Anything-3.git 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 "$da3"

"$model_python" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"$model_python" -m pip install "$policy_dir/runtime" numpy==1.26.4 opencv-python==4.11.0.86 scipy==1.15.3 \
    setuptools==69.5.1 wheel iopath packaging ninja
"$model_python" -m pip install --no-build-isolation \
    'SAM-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
"$model_python" -m pip install --no-deps -e "$grasp"
"$model_python" -m pip install h5py hydra-core matplotlib webdataset scikit-learn tensorboard \
    trimesh==4.5.3 transformers==4.48.3 tensordict diffusers==0.11.1 timm==1.0.15 huggingface-hub==0.25.2 \
    PyOpenGL==3.1.5 addict yapf==0.40.1 tensorboardx yourdfpy==0.0.56 imageio viser tqdm torch-geometric \
    sharedarray pyrender urdfpy scene-synthesizer einops msgpack msgpack-numpy==0.4.8 pyzmq
# Keep the upstream source revision but let the build honor the host architecture.
sed -i 's/^os.environ\["TORCH_CUDA_ARCH_LIST"\] = .*/os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")/' \
    "$pointnet/pointnet2_ops_lib/setup.py"
"$model_python" -m pip install --no-build-isolation "$pointnet/pointnet2_ops_lib"
"$model_python" -m pip install --no-deps \
    'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl'

"$da3_python" -m pip install torch==2.7.0 torchvision==0.22.0 xformers==0.0.30 \
    --index-url https://download.pytorch.org/whl/cu128
"$da3_python" -m pip install "$policy_dir/runtime" -e "$da3" numpy==1.26.4 opencv-python==4.11.0.86 \
    scipy==1.15.3 torch==2.7.0 torchvision==0.22.0 xformers==0.0.30 addict
