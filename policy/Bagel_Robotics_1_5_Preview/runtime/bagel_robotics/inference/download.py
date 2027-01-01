"""Download and SHA-256-verify a pinned policy bundle and frozen `Wan2.1-I2V-14B-480P` encoders."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import re
from typing import Any

from bagel_robotics.inference.server import (
    MANIFEST,
    file_digest,
    load_manifest,
    verify_bundle,
    verify_wan,
)


def download_and_verify_assets(
    *,
    bundle_dir: Path,
    wan_root: Path,
    manifest_path: Path | None = None,
    repo_id: str | None = None,
    revision: str | None = None,
    verify_only: bool = False,
    metadata_only: bool = False,
) -> dict[str, Any]:
    if metadata_only and verify_only:
        raise ValueError("Choose either metadata_only or verify_only, not both")
    manifest = load_manifest(manifest_path) if manifest_path else MANIFEST
    bundle_dir = Path(bundle_dir).expanduser().resolve()
    wan_root = Path(wan_root).expanduser().resolve()
    resolved_repo = repo_id or os.environ.get("BAGEL_HF_REPO") or manifest.get("repo_id")
    resolved_rev = revision or os.environ.get("BAGEL_HF_REVISION") or manifest.get("revision") or "main"

    if not verify_only:
        if not resolved_repo:
            raise ValueError("Checkpoint Hugging Face repo_id is required when downloading weights")
        from huggingface_hub import hf_hub_download

        if not re.fullmatch(r"[0-9a-f]{40}", resolved_rev):
            raise ValueError("Use an immutable Hugging Face commit SHA for model downloads")
        subfolder = manifest.get("subfolder", "")
        if subfolder and (Path(subfolder).is_absolute() or ".." in Path(subfolder).parts):
            raise ValueError("Invalid checkpoint subfolder")
        bundle_dir.mkdir(parents=True, exist_ok=True)
        # Keep the repository subdirectory out of the flat deployment bundle.
        # Do not overwrite an older preview or publish a partial completion record.
        with tempfile.TemporaryDirectory(dir=bundle_dir, prefix=".download-") as tmp:
            pending = {}
            for name, expected in manifest["files"].items():
                if metadata_only and name in {"action.pt", "video.pt"}:
                    continue
                if not name or Path(name).name != name or name in {".", ".."}:
                    raise ValueError("Invalid checkpoint filename")
                path = bundle_dir / name
                if not path.exists():
                    source = Path(hf_hub_download(
                        resolved_repo, filename=(Path(subfolder) / name).as_posix(),
                        revision=resolved_rev, local_dir=tmp,
                    ))
                    pending[name] = source
                    path = source
                if path.stat().st_size != expected["size"] or file_digest(path) != expected["sha256"]:
                    raise ValueError(f"Wrong {name} for update {manifest['update']}. Use a fresh bundle directory.")
            for name in sorted(pending, key=lambda n: n == "COMPLETE.json"):
                os.replace(pending[name], bundle_dir / name)
        if metadata_only:
            return {"status": "metadata_verified", "bundle_dir": str(bundle_dir),
                    "revision": resolved_rev, "update": manifest["update"]}

        prefix = "checkpoints/Wan2.1-I2V-14B-480P/"
        for entry in manifest["wan"]["files"]:
            source = hf_hub_download(
                manifest["wan"]["repo"],
                entry["rfilename"],
                revision=manifest["wan"]["revision"],
            )
            destination = wan_root / entry["rfilename"].removeprefix(prefix)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(source, destination)

    return {
        "checkpoint": verify_bundle(bundle_dir, manifest=manifest),
        "encoders": verify_wan(wan_root, manifest=manifest),
    }


def main(argv: list[str] | None = None, *, policy_dir: Path | None = None) -> None:
    policy_dir = Path(policy_dir or Path.cwd())
    default_manifest = (
        policy_dir / "artifact_manifest.json"
        if (policy_dir / "artifact_manifest.json").is_file()
        else None
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=default_manifest,
        help="Defaults to the Bagel-Robotics-1.5-Preview manifest in the adapter or installed package",
    )
    parser.add_argument("--repo-id", type=str, default=None, help="Override Hugging Face checkpoint repo_id")
    parser.add_argument("--revision", type=str, default=None, help="Override Hugging Face commit SHA")
    parser.add_argument("--bundle", type=Path, default=policy_dir / "checkpoints/default")
    parser.add_argument("--wan-root", type=Path, default=policy_dir / "checkpoints/Wan2.1-I2V-14B-480P")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Download/check small checkpoint metadata without tensors or encoders",
    )
    args = parser.parse_args(argv)
    result = download_and_verify_assets(
        bundle_dir=args.bundle,
        wan_root=args.wan_root,
        manifest_path=args.manifest,
        repo_id=args.repo_id,
        revision=args.revision,
        verify_only=args.verify_only,
        metadata_only=args.metadata_only,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
