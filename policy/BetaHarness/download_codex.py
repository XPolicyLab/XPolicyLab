"""Install the evaluated public Codex CLI without changing an existing binary."""
import argparse
import hashlib
import os
from pathlib import Path
import tarfile
import tempfile
import urllib.request

from release_check import CLI_DIGEST

URL = "https://github.com/openai/codex/releases/download/rust-v0.167.0/codex-x86_64-unknown-linux-musl.tar.gz"
ARCHIVE_SHA256 = "9d64836106d5b374e90ee4454c7ebcde7ca7106558bd7e41a34b9f26ebda251a"
MEMBER = "codex-x86_64-unknown-linux-musl"


def install(destination):
    destination = Path(destination).expanduser().absolute()
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != CLI_DIGEST:
            raise FileExistsError(f"refusing to replace a different executable: {destination}")
        print("Verified existing Codex CLI:", destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="betaharness-codex-") as work:
        archive = Path(work) / "codex.tar.gz"
        with urllib.request.urlopen(URL, timeout=120) as response, archive.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Codex archive checksum mismatch")
        with tarfile.open(archive) as bundle:
            member = bundle.getmember(MEMBER)
            if not member.isfile():
                raise ValueError("Codex release member is not a regular file")
            payload = bundle.extractfile(member).read()
        if hashlib.sha256(payload).hexdigest() != CLI_DIGEST:
            raise ValueError("Codex executable differs from the evaluated binary")
        with destination.open("xb") as out:
            out.write(payload)
        os.chmod(destination, 0o755)
    print("Installed verified Codex CLI 0.167.0:", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    install(parser.parse_args().destination)
