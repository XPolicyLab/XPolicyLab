from accelerate import init_empty_weights
from safetensors.torch import load_file

from .network import MoraVLACore


def load_core(root, config, tokenizer):
    """Load a strict MoraVLA state dict with the training precision boundaries."""
    token = tokenizer.token_to_id("<|fim_pad|>")
    if (
        token is None
        or config.text_config.vocab_size != tokenizer.get_vocab_size()
        or tokenizer.get_vocab_size() != 251927
    ):
        raise ValueError("Tokenizer vocabulary or placeholder token does not match the MoraVLA checkpoint")
    with init_empty_weights():
        core = MoraVLACore(config, token)
    weights = load_file(root / "model.safetensors", device="cuda:0")
    state = {k.removeprefix("model."): v for k, v in weights.items()}
    state["backbone.und_expert.model.language_model.embed_tokens.weight"] = state[
        "backbone.und_expert.lm_head.weight"
    ]
    core.load_state_dict(state, strict=True, assign=True)
    core.requires_grad_(False)
    for name, param in core.backbone.named_parameters():
        if not name.startswith(
            ("und_expert.", "act_expert.", "non_joint_self_attentions.", "state_action_embedding.")
        ):
            continue
        if (
            name.endswith(
                (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "language_model.norm.weight",
                    ".A_log",
                    ".dt_bias",
                )
            )
            or ".condition_proj." in name
        ):
            continue
        param.copy_(param.bfloat16())
    core.float().cuda().eval()
    return core
