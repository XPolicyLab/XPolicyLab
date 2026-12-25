#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 || $1 != RoboTwin || -z $2 || $3 != aloha_agilex || $4 != ee ]]; then
    echo "Usage: bash process_data.sh RoboTwin <ckpt_name> aloha_agilex ee" >&2
    exit 1
fi
here=$(cd "$(dirname "$0")" && pwd)
root=${SWAM_DATA_ROOT:-"$here/data/lerobot_robotwin_eef_clean_50"}

# The public release is already in SWAM's per-task LeRobot layout.
python - "$root" <<'PY'
import json
import sys
import tarfile
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()


def validate(folder):
    tasks = sorted(folder.glob("*/meta"))
    if len(tasks) != 50:
        raise SystemExit(f"Expected 50 task directories in {folder}, got {len(tasks)}")
    for meta in tasks:
        info = json.loads((meta / "info.json").read_text())
        if info["codebase_version"] != "v2.1" or info["total_episodes"] != 50:
            raise SystemExit(f"Expected LeRobot v2.1 with 50 episodes: {meta}")
        for key in ("observation.state", "action"):
            if info["features"][key]["shape"] != [16]:
                raise SystemExit(f"Expected 16D EEF {key}: {meta}")
        for name in ("episodes.jsonl", "tasks_v1.jsonl", "modality.json",
                     "episode_exclusions_20261023.jsonl"):
            if not (meta / name).is_file():
                raise SystemExit(f"Missing {meta / name}")
        for pattern, count in (("data/*/*.parquet", 50), ("videos/*/*/*.mp4", 150)):
            if len(list(meta.parent.glob(pattern))) != count:
                raise SystemExit(f"Expected {count} files matching {meta.parent / pattern}")


if root.exists():
    validate(root)
else:
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        repo_id="FreDERicia/SWAM-Posttrain", repo_type="dataset",
        revision="38a0cca07253dd64cb5a27dc29448f4c71dadbff",
        allow_patterns="data/*.tar",
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "tasks"
        for archive in sorted(Path(snapshot).glob("data/*.tar")):
            with tarfile.open(archive) as tar:
                tar.extractall(stage, filter="data")
        validate(stage)
        stage.rename(root)
print(f"SWAM_DATA_ROOT={root}")
PY
