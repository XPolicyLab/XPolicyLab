"""Load a public native bundle and its pinned profile into RawPolicy."""

import json
from pathlib import Path
import secrets

from motubrain2.checkpoints.io import load_model, split_config
from motubrain2.data.raw import RawProcessor
from motubrain2.data.robot import RobotActionProfile
from motubrain2.inference.policy import RawPolicy
from motubrain2.inference.sampling import sampling_options
import torch

from .cli import encoder_settings as resolve_encoder_settings
from .encoders import FrozenEncoders
from .files import sha256


def load_native_policy(root, *, device, embodiment, encoder_settings=None, seed=None):
    root = Path(root)
    sampling_path = root / "sampling.json"
    sampling = json.loads(sampling_path.read_text()) if sampling_path.is_file() else {}
    contract = sampling.get("io_contract", {}).get("embodiments", {}).get(embodiment)
    directory = root
    if contract is not None:
        descriptor = contract["profile"]
        path = root / descriptor["path"]
        if sha256(path) != descriptor["sha256"]:
            raise ValueError(f"Profile SHA-256 mismatch: {path}")
        profile = json.loads(path.read_text())
        directory = path.parent
        stats = contract.get("action_stats")
        if stats and sha256(root / stats["path"]) != stats["sha256"]:
            raise ValueError("Action normalization SHA-256 mismatch")
        if "prompt_template" in contract:
            profile.setdefault("rwi", {})["prompt_template"] = contract["prompt_template"]
    else:
        _, profiles = split_config(json.loads((root / "config.json").read_text()))
        if embodiment in profiles:
            profile = profiles[embodiment]
        elif (root / "profile.json").is_file():
            profile = json.loads((root / "profile.json").read_text())
        else:
            raise ValueError(f"No native profile for {embodiment} in {root}")

    model = load_model(root).to(device=device, dtype=torch.bfloat16 if torch.device(device).type == "cuda" else None)
    overrides = {k: v for k, v in (encoder_settings or {}).items() if v not in (None, "local")}
    recorded = {k: v for k, v in sampling.get("encoders", {}).items() if v not in (None, "local")}
    if "wan" in overrides or "wan" not in recorded:
        recorded.pop("wan_file", None)
        recorded.pop("wan_subfolder", None)
        recorded.pop("wan_config", None)
    settings = resolve_encoder_settings({
        "vae_precision": sampling.get("vae_precision", "bf16"),
        **recorded,
        **overrides,
    })
    encoders = FrozenEncoders(model.config, profile, settings, device)
    actions = RobotActionProfile(profile["action"], model.config.action_dim, base_dir=directory)
    processor = RawProcessor(model.config, profile, actions, encoders.video, encoders.text, encoders.geometry)
    return RawPolicy(model, processor, device, sampling_options(root),
                     seed=secrets.randbits(63) if seed is None else seed, increment_seed=seed is not None)
