"""Public WAM with differentiable operators, checkpointing and optional LoRA."""

from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from motubrain2.checkpoints.io import load_model
from motubrain2.model import ModelConfig, WorldActionModel
from motubrain2.model import operators, transformer


_original_scaled_rms = operators.scaled_rms
_original_attention = operators.attention
_original_affine_rms = operators.AffineRMSNorm.forward
DEFAULT_LORA_TARGETS = ("qkv", "projection", "up", "down")


def training_scaled_rms(x, scale, offset, *, packed):
    if not torch.is_grad_enabled():
        return _original_scaled_rms(x, scale, offset, packed=packed)
    normalized = F.rms_norm(x.float(), (x.size(-1),), eps=1e-6)
    factor = scale.float() + offset if packed else (scale + offset).float()
    return (normalized * factor).to(x.dtype)


def training_attention(q, k, v, valid, *, packed):
    if not torch.is_grad_enabled():
        return _original_attention(q, k, v, valid, packed=packed)
    mask = None if valid is None else valid[:, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def training_affine_rms(self, x, *, packed=False):
    if not torch.is_grad_enabled():
        return _original_affine_rms(self, x, packed=packed)
    return F.rms_norm(x.float(), self.normalized_shape, self.weight.float(), self.eps).to(x.dtype)


def enable_training_operators():
    # The pinned transformer imports these functions by name. Install at the
    # call site once, not in a forward context that ends before recomputation.
    transformer.scaled_rms = operators.scaled_rms = training_scaled_rms
    transformer.attention = operators.attention = training_attention
    operators.AffineRMSNorm.forward = training_affine_rms


def checkpoint_blocks(model):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    for i, block in enumerate(model.blocks):
        # This wrapper strips its own prefix from state dicts, including DCP FQNs.
        model.blocks[i] = checkpoint_wrapper(
            block, checkpoint_fn=checkpoint, use_reentrant=False
        )


class LoRALinear(nn.Linear):
    """Retain the original affine keys and add only the two trainable factors."""

    def __init__(self, base, rank, alpha):
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + self.scale * F.linear(F.linear(x, self.lora_a), self.lora_b)


def enable_lora(model, rank, alpha, targets=DEFAULT_LORA_TARGETS):
    if rank < 1 or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    layers = [(name, layer) for name, layer in model.named_modules()
              if name.startswith("blocks.") and isinstance(layer, nn.Linear)
              and any(name == target or name.endswith("." + target) for target in targets)]
    if not layers:
        raise ValueError("LoRA target selection matched no transformer linear layers")
    model.requires_grad_(False)
    scales = {}
    for name, layer in layers:
        parent, leaf = name.rsplit(".", 1)
        replacement = LoRALinear(layer, rank, alpha)
        setattr(model.get_submodule(parent), leaf, replacement)
        scales[name] = replacement.scale
    return scales


def merge_and_unload(state, scales):
    """Fold all deltas in FP32, then round once to native BF16 (no adapter keys)."""
    for layer, scale in scales.items():
        weight = state[f"{layer}.weight"]
        a = state.pop(f"{layer}.lora_a")
        b = state.pop(f"{layer}.lora_b")
        state[f"{layer}.weight"] = torch.addmm(weight.float(), b.float(), a.float(), alpha=scale).bfloat16()
    for name, value in state.items():
        state[name] = (value.bfloat16() if value.is_floating_point() else value).contiguous()
    return state


def drop_captions(condition, null_text, probability):
    if probability == 0:
        return condition
    text, valid = condition["text"], condition["text_valid"]
    if text.size(1) > len(null_text):
        raise ValueError("The caption token budget exceeds the learned null-text prefix")
    selected = torch.rand(text.size(0), device=text.device) < probability
    replace_rows = selected[:, None] & valid
    return {**condition, "text": torch.where(replace_rows[..., None], null_text[:text.size(1)].to(text), text)}


def put_null_text(condition, model, probability):
    return drop_captions(condition, model.null_text, probability) if probability else condition


def bundle_path(source, revision=None):
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, revision=revision, allow_patterns=["config.json", "model.safetensors"]))


def initialize(source, recipe, *, revision=None) -> WorldActionModel:
    model = load_model(bundle_path(source, revision))
    config: ModelConfig = model.config
    if config.action_dim != 55:
        raise ValueError("SFT requires the native Canonical55 action width")
    model.config = replace(config, action_frequency_scale=recipe["action_frequency_scale"])
    if recipe["flow"].get("p_uncond", 0) and not config.null_text_length:
        raise ValueError("Caption dropout requires a checkpoint with learned null text")
    enable_training_operators()
    return model.train()
