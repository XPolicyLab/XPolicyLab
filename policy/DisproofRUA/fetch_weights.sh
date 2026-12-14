#!/usr/bin/env bash
# Download the published policy's auxiliary checkpoints, not evaluation data.
set -euo pipefail
destination="${1:?Usage: fetch_weights.sh WEIGHTS_DIR}"
mkdir -p "$destination"/{graspgenx/{gen,dis},da3,gripper_descriptions}
cd "$destination"
fetch() {
    if [[ ! -s "$2" ]]; then
        curl --retry 4 --fail --location --silent --show-error "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}
sam=https://dl.fbaipublicfiles.com/segment_anything_2/092824
da3=https://huggingface.co/depth-anything/DA3-BASE/resolve/f4a6c9b3c95e41c82048423d3493a81ec3fa810e
grasp=https://huggingface.co/adithyamurali/GraspGenXModel/resolve/7c834043c11a11417e31d6d5ea9355801e40a2c1/release
fetch "$sam/sam2.1_hiera_tiny.pt" sam2.1_hiera_tiny.pt
for path in config.json model.safetensors; do fetch "$da3/$path" "da3/$path"; done
for path in gen/config.yaml dis/config.yaml gen/epoch_736.pth dis/epoch_1056.pth; do
    fetch "$grasp/$path" "graspgenx/$path"
done
sha256sum -c <<'CHECKSUMS'
8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44  graspgenx/gen/epoch_736.pth
cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e  graspgenx/dis/epoch_1056.pth
7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69  sam2.1_hiera_tiny.pt
e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5  da3/model.safetensors
CHECKSUMS
ln -sfn graspgenx release
