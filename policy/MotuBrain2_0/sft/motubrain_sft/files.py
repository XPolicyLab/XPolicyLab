"""Stable JSON and local atomic publication for small artifacts."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha256(path):
    with Path(path).open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def write_json(path, data):
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)
