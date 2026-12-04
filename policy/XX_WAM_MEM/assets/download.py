"""Fetch and verify the exact Hub files used by EffectWAM Large s020000."""
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "haocui/xx-wam-mem-0.5-preview"
REVISION = "22b36d80aa5f439b79381b9b4875c908bd7ee80b"


def matches(path, oid):
    if not path.is_file():
        return False
    if len(oid) == 40:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    else:
        digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == oid


def main(root):
    inventory = json.loads(Path(__file__).with_name("hub-files.json").read_text())
    for name, oid in inventory.items():
        target = root / name
        if not matches(target, oid):
            hf_hub_download(REPO, name, revision=REVISION, local_dir=root,
                            force_download=target.exists())
            if not matches(target, oid):
                raise ValueError(f"Hub object verification failed for {name}")
        print(f"Verified {name}", flush=True)
    print(f"Verified {len(inventory)} files at {REPO}@{REVISION}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser().resolve())
