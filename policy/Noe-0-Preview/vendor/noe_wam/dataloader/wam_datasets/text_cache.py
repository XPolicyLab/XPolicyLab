"""T5 text embedding loaders for WAM.

Provenance:
    Internal source: archived NOE extraction (F034).
    Source SHA256: 3ccdb761d9645cbfa14b26c703d11d917970d598bba38e02277c8fd57af301da.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F034 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import torch


def _load_t5_payload(
    path: str | os.PathLike,
    *,
    context_len: int,
    expected_prompt: Optional[str] = None,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load and validate one precomputed FastWAM T5 payload.

    Provenance:
        Extracted from archived NOE source::_load_t5_payload; see module provenance (F034).
    """
    cache_path = Path(path).expanduser()
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing T5 embedding file: {cache_path}")

    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(
            f"T5 embedding payload must be a dict, got {type(payload).__name__} "
            f"in {cache_path}"
        )
    if expected_prompt is not None:
        stored_prompt = payload.get("prompt")
        if stored_prompt is None:
            raise ValueError(
                f"T5 override payload must record its prompt in {cache_path}"
            )
        if str(stored_prompt) != expected_prompt:
            raise ValueError(
                "T5 override prompt mismatch: "
                f"configured={expected_prompt!r}, stored={stored_prompt!r}, "
                f"path={cache_path}"
            )

    context = payload.get("context")
    context_mask = payload.get("mask")
    if not torch.is_tensor(context) or context.ndim != 2:
        shape = tuple(context.shape) if torch.is_tensor(context) else None
        raise ValueError(
            f"Cached context must be a 2D tensor [L, D], got {shape} in {cache_path}"
        )
    if context.shape[0] != int(context_len):
        raise ValueError(
            f"Cached context_len mismatch: expected {context_len}, "
            f"got {context.shape[0]} in {cache_path}"
        )
    if not torch.is_tensor(context_mask) or context_mask.ndim != 1:
        shape = tuple(context_mask.shape) if torch.is_tensor(context_mask) else None
        raise ValueError(
            f"Cached mask must be a 1D tensor [L], got {shape} in {cache_path}"
        )
    if context_mask.shape[0] != context.shape[0]:
        raise ValueError(
            f"Cached mask length {context_mask.shape[0]} does not match context "
            f"length {context.shape[0]} in {cache_path}"
        )

    context = context.clone()
    context_mask = context_mask.bool().clone()
    if normalize:
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)
    return context, context_mask


class T5TextEmbeddingCache:
    """Loads precomputed T5 embeddings from disk using SHA-256 hash of the prompt.

    Provenance:
        Extracted from archived NOE source::T5TextEmbeddingCache; see module provenance (F034).
    """

    def __init__(self, cache_dir: str, context_len: int = 128):
        """Retain the source ``T5TextEmbeddingCache.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5TextEmbeddingCache.__init__; see module
            provenance (F034).
        """
        self.cache_dir = cache_dir
        self.context_len = context_len

    def path_for_prompt(self, prompt: str) -> str:
        """Return the sole cache path used for ``prompt``.

        Provenance:
            Extracted from archived NOE source::T5TextEmbeddingCache.path_for_prompt; see module
            provenance (F034).
        """
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return os.path.join(
            self.cache_dir,
            f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt",
        )

    def load_raw(self, prompt: str):
        """Load and validate the unmodified cache payload for auditing.

        Provenance:
            Extracted from archived NOE source::T5TextEmbeddingCache.load_raw; see module
            provenance (F034).
        """
        cache_path = self.path_for_prompt(prompt)
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Generate it with `python scripts/precompute_text_embeds.py` "
                "(see script docstring; set DIFFSYNTH_MODEL_BASE_PATH, e.g. /mnt/model/wm)."
            )
        return _load_t5_payload(
            cache_path,
            context_len=self.context_len,
            normalize=False,
        )

    def __call__(self, prompt: str):
        """Return the exact context/mask consumed by FastWAM training.

        Provenance:
            Extracted from archived NOE source::T5TextEmbeddingCache.__call__; see module
            provenance (F034).
        """
        context, context_mask = self.load_raw(prompt)
        context[~context_mask] = 0.0
        return context, torch.ones_like(context_mask)


class T5EmbeddingOverride:
    """A single precomputed T5 embedding shared by every dataset sample.

    Provenance:
        Extracted from archived NOE source::T5EmbeddingOverride; see module provenance (F034).
    """

    def __init__(self, path: str, *, context_len: int, expected_prompt: str):
        """Retain the source ``T5EmbeddingOverride.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5EmbeddingOverride.__init__; see module provenance
            (F034).
        """
        self.path = str(Path(path).expanduser())
        self.prompt = str(expected_prompt)
        self.context, self.context_mask = _load_t5_payload(
            self.path,
            context_len=context_len,
            expected_prompt=self.prompt,
        )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Retain the source ``T5EmbeddingOverride.__call__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5EmbeddingOverride.__call__; see module provenance
            (F034).
        """
        return self.context, self.context_mask


def resolve_t5_override(
    config: Optional[Mapping[str, Any]],
    *,
    context_len: int,
    prompt_template: str,
    override_instruction: Optional[str] = None,
) -> tuple[Optional[str], Optional[T5EmbeddingOverride]]:
    """Validate a dataset T5 override and return its task and loader.

    Provenance:
        Extracted from archived NOE source::resolve_t5_override; see module provenance (F034).
    """
    override_config = dict(config or {})
    if not override_config:
        return override_instruction, None
    if override_instruction is not None:
        raise ValueError(
            "t5_override and override_instruction cannot both be configured"
        )

    task = str(override_config.get("task") or "").strip()
    path = str(override_config.get("path") or "").strip()
    if not task or not path:
        raise ValueError("t5_override requires non-empty task and path")
    override = T5EmbeddingOverride(
        path,
        context_len=int(context_len),
        expected_prompt=prompt_template.format(task=task),
    )
    return task, override
