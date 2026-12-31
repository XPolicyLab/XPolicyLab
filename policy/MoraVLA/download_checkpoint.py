import argparse
import hashlib
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
FILES = {name: digest for digest, name in (line.split() for line in (HERE / "SHA256SUMS").read_text().splitlines())}


def verify_file(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[path.name]:
            raise ValueError(f"Checkpoint checksum mismatch for {path.name}")


def verify(root):
    for name in FILES:
        verify_file(root / name)
    print("Verified MoraVLA checkpoint")


def stage(source, dest, *, repo_id=None, revision=None, local_files_only=False):
    if (source is None) == (repo_id is None):
        raise ValueError("Choose one of a local source or a Hugging Face repository")
    if repo_id is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
            raise ValueError("Use a full 40-character Hugging Face model commit SHA")
    elif revision is not None or local_files_only:
        raise ValueError("--revision and --local-files-only require --repo-id")
    if dest.exists():
        verify(dest)
        return
    if repo_id is not None:
        from huggingface_hub import snapshot_download

        source = snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            allow_patterns=list(FILES),
            local_files_only=local_files_only,
        )
    origin = urlsplit(source)
    if origin.scheme and (
        origin.username is not None or origin.password is not None or origin.query or origin.fragment
    ):
        raise ValueError("Do not pass credentials or signed URLs. Use the authenticated Hub client.")
    if origin.scheme not in ("", "https"):
        raise ValueError("Use an authorized local directory or HTTPS base URL")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        for name in FILES:
            src = (
                urlopen(source.rstrip("/") + "/" + name, timeout=120)
                if source.startswith("https://")
                else (Path(source) / name).open("rb")
            )
            target = Path(tmp) / name
            with src, target.open("xb") as out:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
            verify_file(target)
        Path(tmp).rename(dest)
    print("Verified MoraVLA checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch the eight frozen MoraVLA files or verify a local checkpoint.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--repo-id", help="Hugging Face model repository, e.g. <organization>/MoraVLA-RoboDojo")
    group.add_argument("--source", help="Authorized local directory or HTTPS prefix")
    group.add_argument("--verify", type=Path, help="Verify a local bundle without copying")
    parser.add_argument("--revision", help="Full model repository commit SHA, required with --repo-id")
    parser.add_argument("--local-files-only", action="store_true", help="Use the local Hugging Face cache only")
    parser.add_argument("--destination", type=Path, default=HERE / "checkpoints/MoraVLA")
    args = parser.parse_args()
    if args.verify:
        if args.revision or args.local_files_only:
            parser.error("--revision and --local-files-only require --repo-id")
        verify(args.verify)
    else:
        stage(
            args.source,
            args.destination,
            repo_id=args.repo_id,
            revision=args.revision,
            local_files_only=args.local_files_only,
        )
