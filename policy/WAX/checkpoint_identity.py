"""Identity of the RoboDojo leaderboard checkpoint."""
import hashlib
import json

MANIFEST_SHA256 = "90f224e2573d22a27c093b093531b49b9e85b91309508fdf8f002c341ddbe20b"


def assert_checkpoint_manifest(artifact):
    manifest = artifact / "artifact_manifest.json"
    contents = json.loads(manifest.read_text(encoding="utf-8"))
    declared = contents.pop("manifest_sha256")
    canonical = json.dumps(contents, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if declared != MANIFEST_SHA256 or hashlib.sha256(canonical.encode("utf-8")).hexdigest() != declared:
        raise ValueError(f"WAX expects the evaluated WAX artifact manifest: {manifest}")
