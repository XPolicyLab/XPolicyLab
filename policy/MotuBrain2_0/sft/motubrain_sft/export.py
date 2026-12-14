"""Publish a native BF16 bundle after gathering the full state on rank zero."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from huggingface_hub.utils import HFValidationError, validate_repo_id
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from motubrain2.checkpoints.io import write_config

from .files import sha256, write_json
from .model_wrapper import merge_and_unload
from .profiles import active_mask, export_profile


def _hub_id(value):
    if not isinstance(value, str) or value.startswith((".", "/", "~")):
        return "local"
    try:
        validate_repo_id(value)
    except HFValidationError:
        return "local"
    return "local" if Path(value).exists() else value


def _init_metadata(source, bundle, revision):
    hub_id = _hub_id(source)
    result = dict(source=hub_id, config_sha256=sha256(bundle / "config.json"),
                  weights_sha256=sha256(bundle / "model.safetensors"))
    if hub_id != "local":
        revision = bundle.name if bundle.parent.name == "snapshots" else revision
        if revision and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", revision) and ".." not in revision:
            result["revision"] = revision
    return result


def _encoder_metadata(settings, text_limit):
    vae_precision = settings["vae_precision"]
    text_precision = settings.get("text_precision", "bf16_fp32_autocast")
    if vae_precision not in ("bf16", "fp32") or text_precision not in ("bf16", "bf16_fp32_autocast"):
        raise ValueError("Unsupported encoder precision")
    result = dict(vae_precision=vae_precision, text_precision=text_precision, text_max_length=int(text_limit))
    for encoder in ("wan", "text_encoder", "da3"):
        if encoder in settings:
            result[encoder] = _hub_id(settings[encoder])
    if result.get("wan") not in (None, "local"):
        for key in ("wan_file", "wan_subfolder"):
            value = settings.get(key)
            if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]*", value) and ".." not in value:
                result[key] = value
    return result


def export_bundle(output, model, config, recipe, profile, stats, lora_scales, run, *,
                  metadata, label_coverage=None):
    state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if run.rank != 0:
        return
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    profile_name = recipe["profile_name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", profile_name):
        raise ValueError("Exported profile_name must be an identifier")
    weights_source = metadata["weights_source"]
    if weights_source not in ("ema", "live"):
        raise ValueError("Export weights must be EMA or live")
    encoder_settings = metadata["encoders"]
    text_limit = profile.get("max_text_tokens", encoder_settings.get("text_max_length",
                                                                     config.null_text_length or 4096))
    encoders = _encoder_metadata(encoder_settings, text_limit)
    init = _init_metadata(metadata["init"], metadata["init_bundle"], metadata.get("revision"))
    training = {key: int(metadata["training"][key]) for key in ("step", "updates", "global_batch")}
    training["profile_name"] = profile_name
    with TemporaryDirectory(prefix=".export-", dir=output.parent) as work:
        stage = Path(work) / "bundle"
        stage.mkdir()
        seen = np.asarray(stats["mask"], dtype=bool).reshape(-1, config.action_dim).any(axis=0)
        if label_coverage is not None:
            seen &= label_coverage
        profile, wire = export_profile(profile, recipe, seen)
        embodiment = recipe["embodiment"]
        write_json(stage / "profile.json", profile)
        write_json(stage / "action_normalization.json", stats)
        write_config(stage, config, {embodiment: profile})
        save_file(merge_and_unload(state, lora_scales), stage / "model.safetensors")

        def descriptor(name):
            return {"path": name, "sha256": sha256(stage / name)}

        api = profile["rwi"]
        contract = dict(
            runner="rwi", training_profile=profile_name,
            profile=descriptor("profile.json"), action_stats=descriptor("action_normalization.json"),
            model_action_mask=active_mask(profile["action"]).tolist(),
            wire_state_dim=api["state_dim"], wire_action_dim=api["action_dim"],
            action_steps=profile["action_steps"], state_layout=wire, action_layout=wire,
            prompt_template=api["prompt_template"],
        )
        write_json(stage / "sampling.json", dict(
            weights_source=weights_source, init=init, encoders=encoders, training=training,
            solver="euler", steps=30, video_shift=6.0, action_shift=1.0,
            io_contract=dict(schema_version=1, model_dim=config.action_dim,
                             weights={"model.safetensors": sha256(stage / "model.safetensors")},
                             embodiments={embodiment: contract}),
        ))
        stage.rename(output)
