"""One-to-one checkpoint -> module parameter mapping. No interpolation or initialization."""
import re
from pathlib import Path
import torch
from safetensors import safe_open

COMPONENT_PREFIXES = ("video_backbone.vae.model.", "video_backbone.text_encoder.")


# Optional feature tensors: per-camera embedding, grouped-action embedding, history readers.
FEATURE_KEYS = {"video_backbone.view_embedding": "view_embedding",
                "action_backbone.group_embedding": "action_group_embedding"}
READER_PREFIX = "dynamic_history_reader."


def target_key(key):
    if key.startswith(COMPONENT_PREFIXES):
        return None
    if key in FEATURE_KEYS:
        return FEATURE_KEYS[key]
    if key.startswith(READER_PREFIX):
        return key
    if key.startswith("proprio_encoder."):
        return key.replace("proprio_encoder.", "state_encoder.", 1)
    if key.startswith("action_backbone."):
        k = key[len("action_backbone."):]
        if k.startswith(("action_encoder.", "action_decoder.")):
            return k
        side, condition = "action_expert", "action_condition_embedder."
    elif key.startswith("video_backbone.dit."):
        k = key[len("video_backbone.dit."):]
        if k.startswith("patch_embedding."):
            return k
        if k.startswith("head.head."):
            return k.replace("head.head.", "proj_out.", 1)
        if k == "head.modulation":
            return "scale_shift_table"
        side, condition = "visual_expert", "condition_embedder."
    else:
        raise ValueError("Unrecognized parameter: " + key)
    roots = {
        "text_embedding.0.": "text_embedder.linear_1.",
        "text_embedding.2.": "text_embedder.linear_2.",
        "time_embedding.mlp.0.": "time_embedder.linear_1.",
        "time_embedding.mlp.2.": "time_embedder.linear_2.",
        "time_embedding.0.": "time_embedder.linear_1.",
        "time_embedding.2.": "time_embedder.linear_2.",
        "time_projection.proj.1.": "time_proj.",
        "time_projection.1.": "time_proj.",
    }
    for prefix, dst in roots.items():
        if k.startswith(prefix):
            return condition + dst + k[len(prefix):]
    match = re.fullmatch(r"blocks\.(\d+)\.(.*)", k)
    if not match:
        raise ValueError("No GWP mapping for " + key)
    index, suffix = match.groups()
    if suffix == "modulation":
        suffix = "scale_shift_table"
    elif suffix.startswith(("context_attn_norm.", "norm3.")):
        suffix = "norm2." + suffix.split(".", 1)[1]
    elif suffix.startswith("ffn.0."):
        suffix = "ffn.net.0.proj." + suffix[len("ffn.0."):]
    elif suffix.startswith("ffn.2."):
        suffix = "ffn.net.2." + suffix[len("ffn.2."):]
    else:
        for src, dst in (("self_attn.", "attn1."), ("cross_attn.", "attn2.")):
            if suffix.startswith(src):
                rest = suffix[len(src):]
                name, tail = rest.split(".", 1)
                proj = {"q":"to_q", "k":"to_k", "v":"to_v", "o":"to_out.0",
                        "norm_q":"norm_q", "norm_k":"norm_k"}
                suffix = dst + proj[name] + "." + tail
                break
        else:
            raise ValueError("No GWP block mapping for " + key)
    return f"blocks.{index}.{side}.{suffix}"


def is_feature_key(name):
    return name in FEATURE_KEYS.values() or name.startswith(READER_PREFIX)


def fresh_feature_state(model):
    """Initial values of feature tensors a foundation checkpoint lacks (CPU copies).

    Embeddings start at zero and readers keep their constructor initialization
    (zero residual gates), so the migrated model starts with unchanged outputs.
    Meta tensors are rebuilt on CPU with the same module constructors.
    """
    state = {}
    for name, value in model.state_dict().items():
        if not is_feature_key(name):
            continue
        if name in FEATURE_KEYS.values():
            state[name] = torch.zeros(value.shape, dtype=value.dtype)
    reader = getattr(model, "dynamic_history_reader", None)
    if reader is not None:
        if any(p.device.type == "meta" for p in reader.parameters()):
            from .history_reader import build_history_reader
            cfg = model.config
            reader = build_history_reader(
                cfg.dynamic_history, num_layers=cfg.num_layers,
                video_dim=cfg.num_attention_heads * cfg.attention_head_dim, action_dim=cfg.action_expert_dim)
        state.update({READER_PREFIX + k: v.detach().cpu().clone() for k, v in reader.state_dict().items()})
    return state


def map_state(source, model, *, initialize_features=False):
    target = model.state_dict()
    result, source_for = {}, {}
    for key, value in source.items():
        mapped = target_key(key)
        if mapped is None:
            continue
        if mapped in result:
            raise ValueError("Duplicate mapping: " + mapped)
        if mapped not in target or value.shape != target[mapped].shape:
            raise ValueError(f"Incompatible tensor {key} -> {mapped}: {tuple(value.shape)}")
        result[mapped] = value
        source_for[mapped] = key
    if initialize_features:
        # Explicit migration (e.g. a single-token foundation into a left/right, history-reader
        # model): only feature tensors absent from the checkpoint are introduced; all others stay strict.
        for key, value in fresh_feature_state(model).items():
            if key not in result:
                result[key] = value.to(target[key].dtype)
                source_for[key] = "<initialized>"
    if set(result) != set(target):
        raise ValueError("Incomplete GWP mapping: " + str(sorted(set(target) - set(result))))
    return result, source_for


def weight_files(filename):
    """The safetensors file itself, or every shard listed in a ``*.safetensors.index.json``."""
    path = Path(filename)
    if path.name.endswith(".index.json"):
        import json
        shards = sorted(set(json.loads(path.read_text())["weight_map"].values()))
        return [path.parent / shard for shard in shards]
    return [path]


def read_tensors(filename, keep):
    """Read the tensors whose names satisfy ``keep`` from one file or from all shards."""
    tensors = {}
    for shard in weight_files(filename):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            tensors.update({k: f.get_tensor(k) for k in f.keys() if keep(k)})
    return tensors


def load_transformer(model, filename, *, assign=False, initialize_features=False):
    source = read_tensors(filename, lambda k: not k.startswith(COMPONENT_PREFIXES))
    mapped, mapping = map_state(source, model, initialize_features=initialize_features)
    model.load_state_dict(mapped, strict=True, assign=assign)
    return {"strict": True, "mapped_tensors": len(mapped), "source_for": mapping,
            "initialized": sorted(k for k, v in mapping.items() if v == "<initialized>"),
            "component_policy": "VAE loaded separately; frozen text encoder has a separate identity check"}


def load_vae(filename):
    # Reuse the existing GWP Wan2.2 VAE implementation.
    from wan.modules.vae2_2 import WanVAE_
    with torch.device("meta"):
        model = WanVAE_(dim=160, dec_dim=256, z_dim=48, temperal_downsample=[False, True, True])
    prefix = "video_backbone.vae.model."
    sd = {k[len(prefix):]: v for k, v in read_tensors(filename, lambda k: k.startswith(prefix)).items()}
    model.load_state_dict(sd, strict=True, assign=True)
    return model.requires_grad_(False).eval()


def load_text_encoder(filename):
    from wan.modules.t5 import umt5_xxl
    model = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16, device="meta")
    prefix = "video_backbone.text_encoder."
    sd = {k[len(prefix):]: v for k, v in read_tensors(filename, lambda k: k.startswith(prefix)).items()}
    model.load_state_dict(sd, strict=True, assign=True)
    return model.requires_grad_(False).eval()


def vae_scale(config_path=None, *, dtype, device):
    import json
    if config_path is None:
        config_path = Path(__file__).resolve().parents[3] / 'configs/wan_vae.json'
    cfg=json.loads(Path(config_path).read_text())
    # Form the reciprocal in FP32 before casting to the VAE dtype.
    mean=torch.tensor(cfg["latents_mean"],dtype=torch.float32)
    inverse_std=1.0/torch.tensor(cfg["latents_std"],dtype=torch.float32)
    return [mean.to(device=device,dtype=dtype),inverse_std.to(device=device,dtype=dtype)]
