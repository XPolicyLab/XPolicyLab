"""Source and installed-runtime identities used by launch and fleet plans.

Provenance:
    Internal source: archived NOE extraction (F069).
    Source SHA256: c892cc7a6cd21999b85e22a54b060a0eddb9c25e09b585356102d89214fb9810.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F069 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import sys
from importlib.metadata import version
from pathlib import Path

from .artifacts import content_digest, sha256_file


def runtime_identity() -> str:
    """Retain the source ``runtime_identity`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::runtime_identity; see module provenance (F069).
    """
    import torch

    packages = (
        "torch",
        "deepspeed",
        "diffusers",
        "transformers",
        "safetensors",
        "numpy",
        "pyarrow",
        "av",
        "pillow",
        "einops",
    )
    return content_digest(
        {
            "python": sys.version,
            "packages": {name: version(name) for name in packages},
            "torch_cuda": torch.version.cuda,
        }
    )


def source_identity() -> str:
    """Retain the source ``source_identity`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::source_identity; see module provenance (F069).
    """
    base = Path(__file__).resolve().parent.parent
    directories = ("noe", "model/modules/wam", "dataloader", "utils")
    files = [p for d in directories for p in (base / d).rglob("*.py")]
    files.append(base / "training/train_wam.py")
    files.extend((base.parents[1] / "noe_robotwin").glob("*.py"))
    return content_digest(
        {str(p.relative_to(base.parents[1])): sha256_file(p) for p in files}
    )
