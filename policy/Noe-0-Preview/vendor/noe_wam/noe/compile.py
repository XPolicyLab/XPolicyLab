"""Minimal compiler configuration for the native RoboTwin trainer.

Provenance:
    Internal source: archived NOE extraction (F062).
    Source SHA256: 831921f9303501f90396749d0e2d70cbcd0ed92d29f590db2942d89cb9368b32.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: Combined _rank_triton_cache and _configure_compiler into a standalone helper.
    Audit record: F062 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import os
import tempfile
from pathlib import Path


def configure_compiler(rank: int) -> dict:
    """Retain the source ``_rank_triton_cache + _configure_compiler`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::_rank_triton_cache + _configure_compiler; see module
        provenance (F062).
    """
    base = Path(
        os.environ.get("TRITON_CACHE_DIR")
        or Path(tempfile.gettempdir()) / f"noe_triton_{os.getuid()}"
    )
    name = f"rank_{rank:05d}"
    cache = str(base if base.name == name else base / name)
    os.environ["TRITON_CACHE_DIR"] = cache
    import torch._inductor.config as config

    config.compile_threads = int(os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "1"))
    return {"triton_cache": cache, "compile_threads": config.compile_threads}
