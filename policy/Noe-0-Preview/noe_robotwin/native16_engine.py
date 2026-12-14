"""Native NOE WAM training and controller interfaces for the paired RoboTwin runs.

Provenance:
    Internal source: archived NOE extraction (F009).
    Source SHA256: 0f4dc74a824a24dbbe0fac4bbae7b4e214f651256abb2ca4968612cb0bed948d.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F009 in docs/CODE_PROVENANCE.md.
    NOE adaptation: reconstruct the parent model from the selected YAML instead of intent.json.
"""

from pathlib import Path
import json
import torch

from .config import parent_model_config

from noe_wam.noe.encoding import FrozenEncoders


def load_model(
    checkpoint,
    device,
    *,
    config,
    compile_blocks=False,
    vae_microbatch=None,
    verify_only=False,
):
    """Retain the source ``load_model`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::load_model; see module provenance (F009).
    """
    checkpoint = Path(checkpoint)
    native_weights = (
        checkpoint
        if checkpoint.is_file()
        else checkpoint / "native/mp_rank_00_model_states.pt"
    )
    if checkpoint.is_file() and (
        checkpoint.name != "mp_rank_00_model_states.pt"
        or checkpoint.parent.name != "native"
    ):
        raise ValueError(f"Expected native model weights: {checkpoint}")
    if (
        not checkpoint.is_file()
        and not (checkpoint / "READY").is_file()
        and not native_weights.is_file()
    ):
        raise ValueError(f"Expected native model weights: {checkpoint}")
    cfg = parent_model_config(config)
    profiles = cfg["action_projection"].get("profiles", [])
    if cfg["action_layout"] != "eef16" or "agilex" not in profiles:
        raise ValueError(
            "RoboTwin reference requires EEF16 and the original AgileX projection"
        )
    from noe_wam.noe.joint import JointDiT
    from noe_wam.noe.model import backbone_spec, build_video_backbone
    from noe_wam.noe.objective import FlowObjective
    from noe_wam.model.modules.wam.action_dit import ActionDiT

    spec = backbone_spec(cfg["backbone"])
    with torch.device("meta"):
        video = build_video_backbone(cfg["backbone"])
        action = ActionDiT(
            hidden_dim=1024,
            action_dim=16,
            ffn_dim=4096,
            text_dim=4096,
            freq_dim=256,
            eps=1e-6,
            num_heads=spec.num_heads,
            attn_head_dim=spec.head_dim,
            num_layers=spec.num_layers,
            projection_profiles=profiles,
        )
        denoiser = JointDiT(
            video,
            action,
            mode=cfg["mode"],
            text_dim=4096,
            checkpoint_layers=cfg["checkpoint_layers"],
            compile_blocks=False,
            attention_backend=cfg["attention_backend"],
        )
    with torch.device("cpu"):
        from noe_wam.model.modules.wam.action_dit import precompute_freqs_cis

        action.freqs = precompute_freqs_cis(spec.head_dim, end=1024)
        model = FlowObjective(denoiser)
    manifest = (
        json.loads((checkpoint / "READY").read_text())
        if checkpoint.is_dir() and (checkpoint / "READY").is_file()
        else None
    )
    if (
        manifest is not None
        and manifest["contract"]["format"] == "open_wam_model_weights_v1"
    ):
        payload = torch.load(
            checkpoint / "model.pt", map_location="cpu", mmap=True, weights_only=True
        )
        if payload["contract"] != manifest["contract"]:
            raise ValueError("Model checkpoint contract differs from READY")
        state = payload["model"]
    else:
        payload = torch.load(
            native_weights, map_location="cpu", mmap=True, weights_only=False
        )
        state = payload["module"]
    model.load_state_dict(state, strict=True, assign=True)
    if verify_only:
        return dict(
            backbone=cfg["backbone"],
            parameters=len(state),
            spatial_stride=spec.spatial_stride,
            profile="agilex",
        )
    model.to(device=device, dtype=torch.bfloat16)
    if compile_blocks:
        model.denoiser.mot.enable_compiled_blocks()
    encoders = FrozenEncoders.from_pretrained(
        Path(cfg["assets"]),
        device=device,
        text_device=device,
        vae_microbatch=min(
            cfg["vae_microbatch"], vae_microbatch or cfg["vae_microbatch"]
        ),
        view_fusion="pixel",
        prediction_views="all",
        text_batch_optimized=cfg["text_batch_optimized"],
        reuse_head_latent=cfg["reuse_head_latent"],
        vae_dtype=cfg["vae_dtype"],
        backbone=cfg["backbone"],
        text_assets=cfg["text_assets"],
        reference_text=True,
    )
    return model, encoders, ("agilex" if profiles else None)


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
    forward_valid,
    suppress,
):
    """Preserve float pixels and use the full-clip first latent as condition.

    Provenance:
        Extracted from archived NOE source::encode_reference_batch; see module
        provenance (F009).
    """
    from noe_wam.noe.reference_text import encode_reference_text
    from noe_wam.noe.joint import EncodedObservation
    from noe_wam.noe.objective import EncodedBatch

    if (
        canvas.ndim != 5
        or canvas.shape[1:] != (3, 9, 384, 320)
        or not canvas.is_floating_point()
    ):
        raise ValueError("Expected float [B,3,9,384,320] canvas")
    chunks = []
    parameter = next(encoder.vae.parameters())
    for raw in canvas.split(encoder.vae_microbatch):
        values = raw.to(
            parameter.device, parameter.dtype, non_blocking=True
        ).contiguous(memory_format=torch.channels_last_3d)
        z = (
            encoder.vae.encode(values)
            .latent_dist.mode()
            .to(encoder.device, torch.float32)
        )
        chunks.append(((z - encoder.mean) / encoder.std).to(encoder.dtype))
    video = torch.cat(chunks).contiguous()
    if spatial is None:
        spatial = torch.ones((canvas.shape[0], 1, *canvas.shape[-2:]), dtype=torch.bool)
    spatial = (
        torch.nn.functional.adaptive_avg_pool2d(
            spatial.to(encoder.device, torch.float32), video.shape[-2:]
        )
        >= 0.999
    )
    text = encode_reference_text(encoder, prompts)
    text_mask = torch.ones(text.shape[:2], device=encoder.device, dtype=torch.bool)
    proprio = proprio.to(encoder.device, encoder.dtype)
    clip = None
    if encoder.clip is not None:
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
        action_forward_valid=forward_valid.to(encoder.device),
    )


def encode_batch(encoders, row, profile):
    """Retain the source ``encode_batch`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::encode_batch; see module provenance (F009).
    """
    batch = encode_reference_batch(
        encoders,
        row["rgb"],
        row.get("spatial_valid"),
        row["video_valid"],
        row["prompt"],
        row["proprio"],
        row["action"],
        row["action_valid"],
        row["action_forward_valid"],
        row["action_loss_suppress"],
    )
    batch.observation.action_profiles = (
        (profile,) * len(row["prompt"]) if profile else None
    )
    return batch
