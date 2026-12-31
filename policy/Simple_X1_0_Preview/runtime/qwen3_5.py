from __future__ import annotations

import sys


def _apply_qwen35_padding_mask(hidden_states, attention_mask):
    if (
        attention_mask is not None
        and attention_mask.shape[1] > 1
        and (attention_mask.shape[1] == hidden_states.shape[1])
    ):
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)
    return hidden_states


def _install_qwen35_padding_fix(model_class):
    import transformers

    if transformers.__version__ == "5.8.1":
        sys.modules[
            model_class.__module__
        ].apply_mask_to_padding_states = _apply_qwen35_padding_mask
