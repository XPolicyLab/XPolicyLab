"""Operator-only installer for published video triplets. Never used by Model."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SOURCE = "datasets/RoboDojo-Benchmark/RoboDojo"
REVISION = "7289160159f99f9a65d3dc56921b053e14676326"
MANIFEST = HERE / "assets/official_demos.json"
PATTERN = re.compile(r"data/RoboDojo/[A-Za-z0-9][A-Za-z0-9_]{0,127}/arx_x5/preview_video/"
                     r"episode_0000000_cam_(?:head|left_wrist|right_wrist)\.mp4")
MAX_BYTES = 32 << 20


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def entries():
    data = json.loads(MANIFEST.read_bytes())
    require((data["repo"], data["revision"]) == (SOURCE, REVISION), "unrecognized source")
    paths = set()
    folders = Counter()
    for row in data["files"]:
        path = row["path"]
        require(PATTERN.fullmatch(path) and path not in paths, "expected a unique official video")
        require(type(row["bytes"]) is int and 32 <= row["bytes"] <= MAX_BYTES and
                re.fullmatch(r"[a-f0-9]{64}", row["sha256"]), "bad video pin")
        paths.add(path)
        folders[str(PurePosixPath(path).parent)] += 1
    require(folders and set(folders.values()) == {3}, "expected camera triplets")
    return data["files"]


def _directory(root, create):
    # No link traversal, even in the supplied root. An existing installation
    # is never replaced or edited by the downloader.
    require(root.is_absolute() and ".." not in root.parts, "use an absolute data root")
    for parent in (*reversed(root.parents), root):
        if create:
            parent.mkdir(exist_ok=True)
        meta = parent.lstat()
        require(stat.S_ISDIR(meta.st_mode) and not getattr(meta, "st_file_attributes", 0) & 1024,
                "invalid video directory")


def verify(path, row):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size == row["bytes"] and
            not getattr(info, "st_file_attributes", 0) & 1024, "unexpected file or size: "+str(path))
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) |
                          getattr(os, "O_NOFOLLOW", 0)), "rb") as stream:
        require(os.path.samestat(info, os.fstat(stream.fileno())), "changed input")
        require(stream.read(8)[4:] == b"ftyp", "expected ISO-BMFF MP4")
        stream.seek(0)
        require(hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"],
                "official video checksum mismatch: "+str(path))


def ensure(row, root, verify_only):
    path = row["path"]
    require(PATTERN.fullmatch(path), "unexpected resource path")
    destination = root.joinpath(*PurePosixPath(path).parts[2:])
    _directory(destination.parent, not verify_only)
    if destination.exists() or destination.is_symlink() or verify_only:
        verify(destination, row)
        return "verified"
    url = f"https://huggingface.co/{SOURCE}/resolve/{REVISION}/{path}"
    with tempfile.TemporaryDirectory(prefix=".download-", dir=destination.parent) as temp:
        tmp = Path(temp)/destination.name
        with urlopen(url, timeout=60) as src, tmp.open("xb") as output:
            require(src.geturl().startswith("https://"), "insecure redirect")
            remaining = row["bytes"]
            while block := src.read(1 << 18):
                remaining -= len(block)
                require(remaining >= 0, "oversized example")
                output.write(block)
        verify(tmp, row)
        # Publish once. Concurrent installers cannot overwrite someone else's file.
        try:
            os.link(tmp, destination)
        except FileExistsError:
            verify(destination, row)
    return "downloaded"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=os.getenv("BETAHARNESS_DATA_ROOT") or HERE/"official/data/RoboDojo")
    p.add_argument("--verify-only", action="store_true", help="offline, read-only, no directory creation")
    p.add_argument("--decode", action="store_true", help="also exercise the installed policy's video decoder")
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 9))
    args = p.parse_args()
    root = args.root.expanduser()
    manifest = entries()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        counts = Counter(pool.map(lambda r: ensure(r, root, args.verify_only), manifest))
    print("Official video checks", dict(counts))
    if args.decode:
        from betaharness.demo_reference import Demo, example_folder
        names = sorted({PurePosixPath(row["path"]).parts[2] for row in manifest})
        for name in names:
            path = example_folder(root, name)
            require(path == example_folder(root, name+"_random"), "bad public path binding")
            demo = Demo(path)
            try:
                require(demo.info["loaded"] and set(demo.boards) == {"goal", "phases"}, "cannot decode "+name)
            finally:
                demo.close()
        print("Decoded reference triplets", len(names))


if __name__ == "__main__":
    main()
