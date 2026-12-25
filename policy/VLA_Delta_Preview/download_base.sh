#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
repo=XiaomiRobotics/Xiaomi-Robotics-1-5B
dest=checkpoints/Xiaomi-Robotics-1-5B
hf download "$repo" model_states.pt --revision ee21d524b5c52ac961d941e1bc7d6d92836c3d5e --local-dir "$dest"
cd "$dest"
echo '94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7  model_states.pt' | sha256sum -c -
