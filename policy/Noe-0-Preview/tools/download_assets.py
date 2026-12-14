from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parents[1]


def checked_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if path == root.resolve() or root.resolve() not in path.parents:
        raise ValueError(f"Asset path escapes destination: {relative}")
    return path


def validate_entry(entry: dict) -> None:
    if (
        not isinstance(entry.get("url"), str)
        or urlparse(entry["url"]).scheme != "https"
    ):
        raise ValueError("Asset URL is unpublished: provide a public HTTPS archive URL")
    if not re.fullmatch(r"[a-fA-F0-9]{64}", entry.get("sha256") or ""):
        raise ValueError("A published SHA256 is required")
    if not entry.get("required_files"):
        raise ValueError("required_files must describe the installed asset")


def install_archive(archive: Path, entry: dict, root: Path) -> Path:
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"].lower():
        raise ValueError("Archive SHA256 mismatch; destination has not been modified")
    destination = checked_path(root, entry["destination"])
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing assets: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".noe-extract-", dir=destination.parent
    ) as scratch:
        extracted = Path(scratch)
        with tarfile.open(archive, "r:*") as source:
            for member in source.getmembers():
                if member.name not in (".", "./"):
                    checked_path(extracted, member.name)
                if not member.isfile() and not member.isdir():
                    raise ValueError(
                        f"Archive links and special files are unsupported: {member.name}"
                    )
            source.extractall(extracted, filter="data")
        for relative in entry["required_files"]:
            if not checked_path(extracted, relative).is_file():
                raise FileNotFoundError(f"Archive is missing required file: {relative}")
        extracted.rename(destination)
    return destination


def install_legacy_archives(args, manifest: dict) -> None:
    assets = manifest["assets"]
    selected = args.asset or list(assets)
    for name in selected:
        validate_entry(assets[name])
        checked_path(PROJECT, assets[name]["destination"])
    if args.check:
        print(json.dumps({"status": "PASS", "assets": selected}))
        return
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for name in selected:
        entry = assets[name]
        if checked_path(PROJECT, entry["destination"]).exists():
            raise FileExistsError(
                f"Refusing to replace existing assets: {entry['destination']}"
            )
        with tempfile.TemporaryDirectory(
            prefix="noe-download-", dir=args.cache_dir
        ) as scratch:
            archive = Path(scratch) / "asset.tar"
            with (
                urlopen(entry["url"], timeout=120) as response,
                archive.open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream)
            destination = install_archive(archive, entry, PROJECT)
        print(
            json.dumps(
                {"asset": name, "destination": str(destination), "status": "PASS"}
            )
        )


def verify_checkpoint(path: Path, entry: dict) -> None:
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Unexpected checkpoint size: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"Checkpoint SHA256 mismatch: {path}")


def prepare_ready(weights: Path) -> None:
    import torch

    payload = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    contract = payload["contract"]
    if (
        contract["format"] != "open_wam_model_weights_v1"
        or contract["update"] != 110000
    ):
        raise ValueError("Expected the 110K-step pretrained weights")
    manifest = {"contract": contract, "files": {"model.pt": weights.stat().st_size}}
    ready = weights.with_name("READY")
    if ready.exists():
        if json.loads(ready.read_bytes()) != manifest:
            raise ValueError(f"Existing READY does not match {weights}")
        return
    with tempfile.TemporaryDirectory(dir=weights.parent) as scratch:
        staged = Path(scratch) / "READY"
        staged.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
        os.link(staged, ready)


def install_checkpoint(manifest: dict, mode: str) -> Path:
    from filelock import FileLock
    from huggingface_hub import hf_hub_download

    entry = manifest["assets"][mode]
    target = PROJECT / entry["destination"]
    if mode == "posttrain" and os.environ.get("NOE_PARENT_CHECKPOINT"):
        target = Path(os.environ["NOE_PARENT_CHECKPOINT"]).expanduser() / "model.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".download.lock"):
        if target.exists():
            verify_checkpoint(target, entry)
        else:
            # Stage on the destination filesystem so a 37 GB file is installed
            # atomically without a second copy. Interrupted downloads can resume.
            staging = target.parent / ".noe-download"
            downloaded = Path(
                hf_hub_download(
                    manifest["model_repo"],
                    entry["filename"],
                    revision=manifest["revision"],
                    local_dir=staging,
                    endpoint="https://huggingface.co",
                )
            )
            try:
                verify_checkpoint(downloaded, entry)
            except ValueError:
                downloaded.unlink()
                raise
            os.link(downloaded, target)
            downloaded.unlink()
        if mode == "posttrain":
            prepare_ready(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the pinned Noe checkpoints")
    parser.add_argument("mode", nargs="?", choices=["eval", "posttrain", "wan21"])
    parser.add_argument(
        "--manifest", type=Path, default=PROJECT / "configs/assets.json"
    )
    parser.add_argument("--asset", action="append", help="Select an individual asset")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT / ".asset-downloads",
        help="Cache directory for legacy archive manifests",
    )
    parser.add_argument(
        "--check", action="store_true", help="Check the manifest without downloading"
    )
    args = parser.parse_args()
    if args.asset and args.mode:
        parser.error("use either a workflow or --asset")
    manifest = json.loads(args.manifest.read_text())
    if manifest["schema_version"] == 1:
        if args.mode:
            parser.error("workflow modes require the checkpoint manifest (version 2)")
        return install_legacy_archives(args, manifest)
    if manifest["schema_version"] != 2:
        parser.error("unsupported asset manifest version")
    aliases = {"pretrain_110k": "posttrain", "posttrain_10580": "eval"}
    selected = [
        aliases.get(a, a)
        for a in (args.asset or ([args.mode] if args.mode else manifest["assets"]))
    ]
    for mode in selected:
        entry = manifest["assets"].get(mode)
        if entry is None:
            parser.error(f"unknown asset: {mode}")
        revision = entry.get("revision", manifest["revision"])
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Expected a pinned Hugging Face revision")
        if mode != "wan21" and (
            not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) or entry["bytes"] <= 0
        ):
            raise ValueError("Expected checkpoint size and SHA256")
        if args.check:
            print(f"{mode}: manifest OK")
        elif mode == "wan21":
            from huggingface_hub import snapshot_download

            print(
                snapshot_download(
                    entry["repo"],
                    revision=revision,
                    allow_patterns=[
                        "vae/*",
                        "text_encoder/*",
                        "tokenizer/*",
                        "image_encoder/*",
                        "image_processor/*",
                    ],
                    local_dir=os.environ.get("NOE_WAN21_ASSETS")
                    or PROJECT / entry["destination"],
                )
            )
        else:
            print(install_checkpoint(manifest, mode))


if __name__ == "__main__":
    main()
