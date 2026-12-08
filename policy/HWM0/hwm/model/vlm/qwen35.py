"""Qwen3.5 backbone for the text encoder and planner."""

import torch
from torch import nn
from transformers import AutoProcessor, GenerationConfig
from transformers.utils import cached_file

from ...processing.tokenizer import QwenPromptPreparer
from ..loading import build_model_for_loading

try:
    from transformers import Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextRotaryEmbedding,
        Qwen3_5VisionRotaryEmbedding,
    )
except ImportError as import_error:
    raise ImportError(
        "Qwen3.5 model class is unavailable. Please install transformers >= 5.2.0 or check your transformers version."
    ) from import_error

def _fresh_buffers(module, device):
    # Recompute from configuration, never upcast already rounded BF16 values.
    with torch.device(device):
        if isinstance(module, Qwen3_5TextRotaryEmbedding):
            reference = Qwen3_5TextRotaryEmbedding(module.config, device=device)
        else:
            reference = Qwen3_5VisionRotaryEmbedding(module.dim, module.theta)
    return reference._buffers


class _FP32RotaryBuffers:
    def _apply(self, fn, recurse=True):
        original = {name: value for name, value in self._buffers.items() if value is not None}
        result = super()._apply(fn, recurse=recurse)
        fresh = None
        for name, value in original.items():
            destination = self._buffers[name].device
            if value.is_meta and destination.type != "meta":
                if fresh is None:
                    fresh = _fresh_buffers(self, destination)
                self._buffers[name] = fresh[name]
            else:
                # Preserve the pre-conversion values; .float() on the converted
                # buffer would retain BF16 rounding. Device migration still occurs.
                self._buffers[name] = value.to(device=destination, dtype=torch.float32)
        return result


class FP32Qwen35TextRotaryEmbedding(_FP32RotaryBuffers, Qwen3_5TextRotaryEmbedding):
    """Native Qwen text RoPE math with dtype-stable nonpersistent buffers."""


class FP32Qwen35VisionRotaryEmbedding(_FP32RotaryBuffers, Qwen3_5VisionRotaryEmbedding):
    """Native Qwen vision RoPE math with dtype-stable nonpersistent buffers."""


def protect_qwen35_rope(model: torch.nn.Module) -> int:
    """Protect a freshly constructed/loaded Qwen, without global HF patches.

    Parameter names, state-dict keys, forward math and nonpersistent-buffer
    semantics stay native. Call before training or generation; already rounded
    initialization buffers are rebuilt from configuration. Repeated calls are
    no-ops, preserving any native dynamic-RoPE updates during execution.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, _FP32RotaryBuffers):
            count += 1
            continue
        if type(module) is Qwen3_5TextRotaryEmbedding:
            protected_type = FP32Qwen35TextRotaryEmbedding
        elif type(module) is Qwen3_5VisionRotaryEmbedding:
            protected_type = FP32Qwen35VisionRotaryEmbedding
        else:
            continue
        if any(value is not None and value.dtype != torch.float32 for value in module._buffers.values()):
            fresh = _fresh_buffers(module, module.inv_freq.device)
            for name in module._buffers:
                if name in fresh:
                    module._buffers[name] = fresh[name]
        # Change only this instance; native constructors remain untouched.
        module.__class__ = protected_type
        count += 1
    return count


class Qwen35(nn.Module):
    """Load one bundle component. Planner EMA weights are assigned by HWM0."""

    def __init__(self, path, text, torch_dtype, *, from_config=False):
        super().__init__()
        model_id = str(path)
        attn_implementation = "flash_attention_2"
        if from_config:
            hf_config = Qwen3_5ForConditionalGeneration.config_class.from_pretrained(model_id)

            def skeleton():
                result = Qwen3_5ForConditionalGeneration._from_config(
                    hf_config,
                    attn_implementation=attn_implementation,
                    dtype=torch_dtype,
                )
                # Protect nonpersistent rotary buffers before any dtype conversion.
                protect_qwen35_rope(result)
                return result

            model = build_model_for_loading(skeleton, torch_dtype=torch_dtype, on_meta=True)
            # Parameter registration on meta can break tied embedding aliases.
            model.tie_weights()
            # _from_config does not restore generation_config.json. RynnBrain's
            # chat EOS is listed there, but not in the base model's EOS setting.
            if cached_file(model_id, "generation_config.json", _raise_exceptions_for_missing_entries=False):
                model.generation_config = GenerationConfig.from_pretrained(model_id)
        else:
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                model_id,
                attn_implementation=attn_implementation,
                dtype=torch_dtype,
            )
            protect_qwen35_rope(model)

        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "right"
        self.model = model
        self.compute_dtype = torch_dtype
        self.prompt = QwenPromptPreparer(
            processor, text.tokenizer_max_len, text.system_prompt, text.chat_template,
            text.add_generation_prompt, text.feature_selection, text.enable_thinking,
        )

    def _autocast(self):
        device = next(self.model.parameters()).device
        return torch.autocast(device.type, dtype=self.compute_dtype, enabled=device.type == "cuda")

    def generate(self, **inputs):
        with self._autocast():
            return self.model.generate(**inputs)

    def encode_prompt_inputs(self, inputs, selected, device):
        """Return selected prompt tokens from the final decoder layer and their mask."""
        with self._autocast():
            hidden = self.model(
                **{k: v.to(device) for k, v in inputs.items()},
                output_hidden_states=True, use_cache=False, logits_to_keep=1,
            ).hidden_states[-1]
        selected = selected.to(device)
        lengths = selected.sum(1)
        width = int(lengths.max())
        mask = torch.arange(width, device=hidden.device)[None] < lengths[:, None]
        embeddings = hidden.new_zeros((hidden.shape[0], width, hidden.shape[-1]))
        embeddings[mask] = hidden[selected]
        return embeddings, mask
