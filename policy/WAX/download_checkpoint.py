#!/usr/bin/env python3
"""Fetch an approved checkpoint revision or verify an existing artifact."""
import argparse
import json
import sys
from pathlib import Path

from checkpoint_identity import MANIFEST_SHA256, assert_checkpoint_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Destination or existing final_model directory")
    parser.add_argument("--repo-id", help="Approved Hugging Face model repository")
    parser.add_argument("--revision", help="Immutable commit of the published model repository")
    args = parser.parse_args()
    if bool(args.repo_id) != bool(args.revision):
        parser.error("--repo-id and --revision are required together")
    if args.repo_id:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=args.repo_id, revision=args.revision, local_dir=args.directory,
            allow_patterns=["config.json", "RoboDojo/*"],
        )
        index = args.directory / "config.json"
        if index.is_file():
            entry = json.loads(index.read_text(encoding="utf-8"))["checkpoints"]["RoboDojo"]
            if entry["path"] != "RoboDojo" or entry["manifest_sha256"] != MANIFEST_SHA256:
                raise ValueError("The repository index does not match this RoboDojo checkpoint")
        args.directory = args.directory / "RoboDojo"

    artifact = args.directory.resolve(strict=True)
    assert_checkpoint_manifest(artifact)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime"))
    from wax.eval.inference_artifact_manifest import load_artifact_manifest

    manifest, files = load_artifact_manifest(artifact)
    print(f"Verified {manifest['manifest_sha256']}\n{files['model_weights']}")


if __name__ == "__main__":
    main()
