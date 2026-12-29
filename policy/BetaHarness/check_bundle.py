"""Offline verification and optional source export for the pinned research wheel."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
import zipfile

HERE = Path(__file__).resolve().parent


def digest(b):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip("=")


def require(test, problem):
    if not test:
        raise ValueError(problem)


def load():
    folder = HERE/"frozen"
    expected, name = (folder/"policy.sha256").read_text("utf8").split()
    require(Path(name).name == name and name.endswith(".whl"), "invalid wheel name")
    data = (folder/name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "wheel checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        require(len(set(names)) == len(names) and z.testzip() is None, "damaged archive")
        require(all(not PurePosixPath(k).is_absolute() and "\\" not in k and ":" not in k and
                    ".." not in PurePosixPath(k).parts and not k.endswith("/") for k in names), "unsafe name")
        content = {k: z.read(k) for k in names}
    record, = [k for k in names if k.endswith(".dist-info/RECORD")]
    rows = list(csv.reader(io.StringIO(content[record].decode())))
    require(len(rows) == len(names) and {r[0] for r in rows} == set(names), "RECORD membership")
    for relative, checksum, n in rows:
        if relative == record:
            require(not checksum and not n, "RECORD cannot hash itself")
        else:
            b = content[relative]
            require(checksum == digest(b) and str(len(b)) == n, "RECORD mismatch "+relative)
            if relative.endswith(".py"):
                compile(b, relative, "exec")
    for key in ("demo_reference.py", "finish_critic.py", "preview_cad.py", "_preview.so", "preview_kernel.c",
                "x5_assets/preview_lod.npz", "review_link.py", "history_review.py", "fieldguide/x5.md"):
        require("betaharness/"+key in content, "missing "+key)
    return content, data


def repack(files):
    """Reproduce container metadata. Native binary and mesh remain pinned inputs."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for path, data in sorted(files.items()):
            info = zipfile.ZipInfo(path, (2026, 12, 28, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if path.endswith(".sh") else 0o100644) << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="export all wheel contents to a new directory")
    parser.add_argument("--repack", action="store_true", help="compare ZIP bytes using this Python/zlib build")
    args = parser.parse_args()
    content, original = load()
    print("Wheel", hashlib.sha256(original).hexdigest(), len(content), "files, RECORD verified")
    if args.source:
        args.source.mkdir(mode=0o700, parents=True, exist_ok=False)
        for path, data in content.items():
            target = args.source/path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(data)
    if args.repack:
        require(repack(content) == original, "ZIP bytes differ, check the Python/zlib build")
        print("Byte-identical wheel repack")


if __name__ == "__main__":
    main()
