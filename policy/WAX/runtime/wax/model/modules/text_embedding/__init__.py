"""Text embedding modules (text encoders, tokenizers).

Build a text encoder or tokenizer by name with :func:`build_text_encoder` /
:func:`build_tokenizer`.  Built-in names:

- ``"transformers_umt5"`` — HuggingFace ``UMT5EncoderModel`` + ``AutoTokenizer``
  (default; compatible with Wan-AI/Wan2.2-TI2V-5B-Diffusers).
"""

from __future__ import annotations

from typing import Any

import torch


def build_text_encoder(key: str, **kwargs: Any) -> torch.nn.Module:
    """Build a text encoder by *key*."""
    if key == "transformers_umt5":
        from wax.model.modules.text_embedding.transformers_t5 import TransformersT5Encoder

        return TransformersT5Encoder(**kwargs)
    raise ValueError(f"Unknown text encoder: {key!r}")


def build_tokenizer(key: str, **kwargs: Any) -> Any:
    """Build a tokenizer by *key*."""
    if key == "transformers_umt5":
        from wax.model.modules.text_embedding.transformers_t5 import TransformersTokenizer

        return TransformersTokenizer(**kwargs)
    raise ValueError(f"Unknown tokenizer: {key!r}")


__all__ = ["build_text_encoder", "build_tokenizer"]
