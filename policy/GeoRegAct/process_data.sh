#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 && "$1" == RoboDojo_real && "$4" == ee ]] || {
    echo 'Usage: bash process_data.sh RoboDojo_real RUN ENV_CFG ee' >&2
    exit 2
}
source "$(dirname "$0")/runtime.sh"
: "${ROBODOJO_REAL_DATASET:?Set the prepared LeRobot v2.1 Real dataset directory}"
ROBODOJO_REAL_DATASET=$(realpath -e "$ROBODOJO_REAL_DATASET")
export ROBODOJO_REAL_DATASET
python - "$ROBODOJO_REAL_DATASET" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
meta = root / "meta/info.json"
files = [meta] if meta.is_file() else sorted(root.glob("*/*/meta/info.json"))
if not files:
    raise SystemExit("Expected a LeRobot repository or <task>/<robot>/meta/info.json")
for path in files:
    info = json.loads(path.read_text())
    features = info["features"]
    if str(info.get("codebase_version", "")).lstrip("v") != "2.1":
        raise SystemExit(f"Expected LeRobot v2.1: {path}")
    for name in ("observation.state", "action"):
        if features[name]["shape"] != [16]:
            raise SystemExit(f"{path}: need dual-arm pose and gripper data for {name}")
    for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        if "observation.images." + camera not in features:
            raise SystemExit(f"{path}: missing {camera}")
print(f"Validated {len(files)} dataset metadata files")
PY
cd "$SLA_ROOT"
exec python scripts/compute_norm_stats.py --config-name train_robodojo_real_slavae \
    --batch-size "${STATS_BATCH_SIZE:-1024}" --num-workers "${STATS_NUM_WORKERS:-8}"
