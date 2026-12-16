from __future__ import annotations

from typing import Any
from .simple_x1_contract import EEF_MOTION_SPECIAL_TOKEN


def install_eef_motion_special_token(
    tokenizer: Any, model: Any, *, token: str = EEF_MOTION_SPECIAL_TOKEN
) -> int:
    """Install one structural EEF-motion marker and align model embeddings.

    Qwen3-VL's embedding matrix is padded beyond the base tokenizer length, so
    the normal baseline consumes an already allocated row and does not change
    parameter count. The resize branch keeps the contract correct for a
    compatible tokenizer/model pair without that reserve.
    """
    value = str(token)
    if not value or value.strip() != value:
        raise ValueError("EEF motion special token must be a non-empty stripped string")
    if not value.startswith("<|") or not value.endswith("|>"):
        raise ValueError("EEF motion marker must use the <|...|> special-token form")
    tokenizer.add_special_tokens({"additional_special_tokens": [value]}, False)
    encoded = tokenizer.encode(value, add_special_tokens=False)
    if len(encoded) != 1:
        raise RuntimeError(f"EEF motion special token must encode to one ID, got {encoded!r}")
    token_id = int(encoded[0])
    if value not in set(tokenizer.all_special_tokens):
        raise RuntimeError("EEF motion marker was not registered as a special token")
    embeddings = model.get_input_embeddings()
    num_embeddings = int(embeddings.num_embeddings)
    if token_id >= num_embeddings or len(tokenizer) > num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
        embeddings = model.get_input_embeddings()
        num_embeddings = int(embeddings.num_embeddings)
    if token_id >= num_embeddings:
        raise RuntimeError(
            f"Qwen input embeddings do not cover the EEF motion special token: token_id={token_id}, rows={num_embeddings}"
        )
    return token_id
