"""Shared reference text and video encoding primitives.

Provenance:
    Internal source: archived NOE extraction (F065).
    Source SHA256: e7f1cd6d2db50fd504ae9140152282020444026e87c5098056876ba5d2e09504.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F065 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch


def configure_reference_vae(vae):
    """Apply channels-last and implicit-padding execution settings.

    Provenance:
        Extracted from archived NOE source::configure_reference_vae; see module provenance
        (F065).
    """
    from noe_wam.model.modules.wam.wan_video_vae import CausalConv3d

    for module in vae.native.model.encoder.modules():
        if isinstance(module, CausalConv3d) and module.padding == (0, 0, 0):
            module.use_implicit_spatial_padding()
    for module in vae.native.modules():
        if isinstance(module, torch.nn.Conv3d):
            module.weight.data = module.weight.data.contiguous(
                memory_format=torch.channels_last_3d
            )


def load_reference_text(assets, *, device, dtype, text_length):
    """Retain the source ``load_reference_text`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::load_reference_text; see module provenance (F065).
    """
    from noe_wam.model.modules.wam.wan_video_text_encoder import (
        HuggingfaceTokenizer,
        T5Attention,
        WanTextEncoder,
    )

    with torch.device("meta"):
        text = WanTextEncoder()
    weights = torch.load(
        assets / "models_t5_umt5-xxl-enc-bf16.pth",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    text.load_state_dict(weights, strict=True, assign=True)
    text.to(device=device, dtype=dtype).eval().requires_grad_(False)
    for module in text.modules():
        if isinstance(module, T5Attention):
            module.exact_fusions = True
    tokenizer = HuggingfaceTokenizer(
        str(assets / "google" / "umt5-xxl"),
        seq_len=text_length,
        clean="whitespace",
        local_files_only=True,
    )
    return text, tokenizer


@torch.no_grad()
def encode_reference_text(encoder, prompts):
    """Retain the source ``encode_reference_text`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::encode_reference_text; see module provenance
        (F065).
    """
    unique = list(dict.fromkeys(prompts))
    ids, mask = encoder.tokenizer(unique, return_mask=True, add_special_tokens=True)
    length = ids.shape[1]
    longest = max(int(mask.sum(dim=1).max()), 1)
    keep = min(length, ((longest + 63) // 64) * 64)
    device = next(encoder.text.parameters()).device
    active_mask = mask[:, :keep].to(device, dtype=torch.bool)
    encoded = encoder.text(ids[:, :keep].to(device), active_mask)
    hidden = encoded if isinstance(encoded, torch.Tensor) else encoded.last_hidden_state
    hidden = hidden.masked_fill(~active_mask.unsqueeze(-1), 0)
    hidden = torch.nn.functional.pad(hidden, (0, 0, 0, length - keep))
    lookup = {prompt: i for i, prompt in enumerate(unique)}
    inverse = torch.tensor([lookup[prompt] for prompt in prompts], device=device)
    return hidden.index_select(0, inverse)


@torch.no_grad()
def encode_reference_batch(
    encoder,
    canvas,
    spatial,
    video_valid,
    prompts,
    proprio,
    action,
    action_valid,
    action_forward_valid,
    suppress,
):
    """Preserve float pixels and use the full-clip first latent as condition.

    Provenance:
        Extracted from archived NOE source::encode_reference_batch; see module provenance
        (F065).
    """
    from .joint import EncodedObservation
    from .objective import EncodedBatch

    if (
        canvas.ndim != 5
        or canvas.shape[1:] != (3, 13, 384, 320)
        or not canvas.is_floating_point()
    ):
        raise ValueError("Expected float [B,3,13,384,320] canvas")
    chunks = []
    parameter = next(encoder.vae.parameters())
    for raw in canvas.split(encoder.vae_microbatch):
        values = raw.to(parameter.device, parameter.dtype, non_blocking=True)
        values = values.contiguous(memory_format=torch.channels_last_3d)
        z = (
            encoder.vae.encode(values)
            .latent_dist.mode()
            .to(encoder.device, torch.float32)
        )
        chunks.append(((z - encoder.mean) / encoder.std).to(encoder.dtype))
    video = torch.cat(chunks).contiguous()
    spatial = (
        torch.nn.functional.adaptive_avg_pool2d(
            spatial.to(encoder.device, torch.float32), video.shape[-2:]
        )
        >= 0.999
    )
    text = encode_reference_text(encoder, prompts)
    # Cross-attention includes the zero-padded positions, and always
    # includes its first normalized proprio token.
    text_mask = torch.ones(text.shape[:2], device=encoder.device, dtype=torch.bool)
    proprio = proprio.to(encoder.device, encoder.dtype)
    clip = None
    if encoder.clip is not None:
        # I2V conditions on the clean first RGB canvas, never future frames.
        first_rgb = (
            ((canvas[:, :, :1] + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
        )
        clip = encoder.encode_image_context(first_rgb).to(encoder.device, encoder.dtype)
    observation = EncodedObservation(
        first_latent=video[:, :, :1],
        clip=clip,
        text=text.to(encoder.device, encoder.dtype),
        text_mask=text_mask.to(encoder.device, torch.bool),
        proprio=proprio,
        proprio_mask=torch.ones_like(proprio, dtype=torch.bool),
        unmasked_cross_attention=True,
    )
    return EncodedBatch(
        observation,
        video,
        action.to(encoder.device, encoder.dtype),
        action_valid.to(encoder.device),
        video_valid.to(encoder.device),
        action_loss_suppress=suppress.to(encoder.device),
        video_loss_spatial_valid=spatial[:, :, None],
        action_forward_valid=action_forward_valid.to(encoder.device),
    )
