#!/usr/bin/env bash
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Use the same OpenCV distribution as the SDK rather than installing two
# distributions providing the same cv2 package.
python -m pip install -e "$policy_dir/runtime"     numpy==1.26.4 opencv-python==4.11.0.86 scipy==1.15.3 shapely==2.1.2     websockets==15.0.1 msgpack msgpack-numpy h5py pydantic==2.11.10
