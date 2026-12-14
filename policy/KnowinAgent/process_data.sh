#!/usr/bin/env bash
# KnowinAgent performs no dataset conversion or offline training.
# When KNOWIN_AGENT_DEMO_VIDEO_ROOT is set, the ONLY permitted source is the official
# Hugging Face RoboDojo dataset (RoboDojo-Benchmark/RoboDojo, revision 72891601,
# preview_video/*.mp4 files under <task>/arx_x5/preview_video/). External or custom
# demonstration videos are prohibited.
set -euo pipefail

OFFICIAL_HF_DATASET="RoboDojo-Benchmark/RoboDojo"
OFFICIAL_HF_REVISION="72891601"

if [[ -z "${KNOWIN_AGENT_DEMO_VIDEO_ROOT:-}" ]]; then
    echo "[KnowinAgent][PROCESS_DATA] no offline dataset conversion required (zero-knowledge mode)."
    exit 0
fi

root="${KNOWIN_AGENT_DEMO_VIDEO_ROOT}"
if [[ ! -d "${root}" ]]; then
    echo "[KnowinAgent][ERROR] KNOWIN_AGENT_DEMO_VIDEO_ROOT does not exist: ${root}" >&2
    exit 1
fi
if [[ -L "${root}" ]]; then
    echo "[KnowinAgent][ERROR] KNOWIN_AGENT_DEMO_VIDEO_ROOT must not be a symlink: ${root}" >&2
    exit 1
fi

symlink_hit=$(find "${root}" -type l | head -n 1 || true)
if [[ -n "${symlink_hit}" ]]; then
    echo "[KnowinAgent][ERROR] symlink found under preview video root: ${symlink_hit}" >&2
    exit 1
fi

bad=$(find "${root}" -type f \( -name '*.parquet' -o -name '*.h5' -o -name '*.hdf5' -o -name '*.npz' -o -name '*.pt' -o -name '*.pth' -o -name '*.pkl' \) | head -n 1 || true)
if [[ -n "${bad}" ]]; then
    echo "[KnowinAgent][ERROR] non-video trajectory/state file found under preview video root: ${bad}" >&2
    exit 1
fi

python3 - "${root}" "${OFFICIAL_HF_DATASET}" "${OFFICIAL_HF_REVISION}" <<'PY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
expected_ds = sys.argv[2]
expected_rev = sys.argv[3]

mp4s = sorted(p for p in root.rglob("*.mp4") if p.is_file())
if not mp4s:
    sys.stderr.write(f"[KnowinAgent][ERROR] no .mp4 preview videos found under {root}\n")
    sys.exit(1)

stray = []
for p in mp4s:
    rel = p.relative_to(root).parts
    # Official layout: <task>/arx_x5/preview_video/.../*.mp4 or RoboDojo/<task>/arx_x5/preview_video/.../*.mp4
    ok_direct = len(rel) >= 4 and rel[1] == "arx_x5" and rel[2] == "preview_video"
    ok_nested = len(rel) >= 5 and rel[0] == "RoboDojo" and rel[2] == "arx_x5" and rel[3] == "preview_video"
    if not (ok_direct or ok_nested):
        stray.append(str(p.relative_to(root)))
        continue
    hdr = p.read_bytes()[:16]
    if len(hdr) < 12 or hdr[4:8] != b"ftyp":
        sys.stderr.write(f"[KnowinAgent][ERROR] invalid MP4 header: {p}\n")
        sys.exit(1)

if stray:
    sys.stderr.write(
        f"[KnowinAgent][ERROR] .mp4 outside official <task>/arx_x5/preview_video/ layout "
        f"(only official {expected_ds}@{expected_rev} preview videos are permitted): {stray[0]}\n"
    )
    sys.exit(1)

manifest_path = root / "preview_manifest.json"
manifest_note = "no preview_manifest.json (layout-verified)"
if manifest_path.is_file():
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds = doc.get("dataset")
    if ds != expected_ds:
        sys.stderr.write(
            f"[KnowinAgent][ERROR] preview_manifest.json dataset={ds!r} != required {expected_ds!r}\n"
        )
        sys.exit(1)
    files_map = doc.get("files") or {}
    actual_rels = {str(p.relative_to(root)) for p in mp4s}
    unlisted = sorted(actual_rels - set(files_map.keys()))
    if unlisted:
        sys.stderr.write(f"[KnowinAgent][ERROR] unlisted .mp4 not in preview_manifest.json: {unlisted[0]}\n")
        sys.exit(1)
    for rel_str, expected_sha in files_map.items():
        fp = root / rel_str
        if not fp.is_file():
            sys.stderr.write(f"[KnowinAgent][ERROR] manifest entry missing on disk: {rel_str}\n")
            sys.exit(1)
        got = hashlib.sha256(fp.read_bytes()).hexdigest()
        if got != expected_sha:
            sys.stderr.write(f"[KnowinAgent][ERROR] SHA-256 mismatch for {rel_str}: {got} != {expected_sha}\n")
            sys.exit(1)
    manifest_note = f"manifest SHA-256 verified ({expected_ds}@{doc.get('revision', expected_rev)})"

print(
    f"[KnowinAgent][PROCESS_DATA] verified official preview RGB video root "
    f"({len(mp4s)} .mp4 files, zero symlinks/trajectory files, {manifest_note})."
)
PY
