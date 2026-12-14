"""Deterministic artifact bytes and streaming file hashes, without data IO.

Provenance:
    Internal source: archived NOE extraction (F058).
    Source SHA256: 5d368869d384c85cdd6f58ee61be398ba6d4d789bc652860801f0ffba2f9c739.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F058 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import hashlib
import json
import os
from pathlib import Path


def canonical_bytes(value) -> bytes:
    """Retain the source ``canonical_bytes`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::canonical_bytes; see module provenance (F058).
    """
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha256_file(path: Path) -> str:
    """Retain the source ``sha256_file`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::sha256_file; see module provenance (F058).
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def content_digest(value) -> str:
    """Retain the source ``content_digest`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::content_digest; see module provenance (F058).
    """
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def write_json(path: Path, value) -> None:
    """Create one canonical JSON artifact without replacing an existing file.

    Provenance:
        Extracted from archived NOE source::write_json; see module provenance (F058).
    """
    with path.open("xb") as stream:
        stream.write(canonical_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
