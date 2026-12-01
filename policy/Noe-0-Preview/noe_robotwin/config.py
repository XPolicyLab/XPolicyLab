from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


_PATH_FIELDS = {
    "runtime": (
        "checkpoint",
        "parent_checkpoint",
        "inference_norm_stats",
        "video_assets",
        "text_assets",
    ),
    "training": ("output_root",),
    "data": ("split_manifest", "episode_ids"),
}


def _resolve_path(value: str, base_dir: Path) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base_dir / path).resolve())


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    value = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    # Previously saved training recipes use the original adapter name.
    if value.get("policy_name") not in ("Noe-0-Preview", "Noe_RoboTwin"):
        raise ValueError("policy_name must be Noe-0-Preview")
    value["policy_name"] = "Noe-0-Preview"
    for section, keys in _PATH_FIELDS.items():
        for key in keys:
            entry = value.get(section, {}).get(key)
            if entry is not None:
                value[section][key] = _resolve_path(entry, config_path.parent)
    dataset = value["datasets"]["vla_data"]
    for key in ("dataroot_dir", "pretrained_norm_stats", "text_embedding_cache_dir"):
        if dataset.get(key) is not None:
            dataset[key] = _resolve_path(dataset[key], config_path.parent)
    tasks = dataset.pop("dataset_tasks", None)
    if tasks is not None:
        if dataset.get("dataset_dirs"):
            raise ValueError("Use either dataset_tasks or dataset_dirs, not both")
        if len(tasks) != len(set(tasks)) or any(
            Path(task).name != task for task in tasks
        ):
            raise ValueError("dataset_tasks must contain unique directory names")
        dataset["dataset_dirs"] = [
            str(Path(dataset["dataroot_dir"]) / task) for task in tasks
        ]
    else:
        dataset["dataset_dirs"] = [
            _resolve_path(entry, config_path.parent)
            for entry in dataset["dataset_dirs"]
        ]
    return value


def relocated_split_manifest(config: dict[str, Any]) -> dict:
    manifest = json.loads(Path(config["data"]["split_manifest"]).read_text())
    roots = [Path(entry) for entry in config["datasets"]["vla_data"]["dataset_dirs"]]
    destinations = {root.name: str(root) for root in roots}
    if len(destinations) != len(roots):
        raise ValueError("Dataset root names must be unique")
    source_roots = set()

    def relocate(value):
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key == "root":
                    source = Path(item)
                    if source.name not in destinations:
                        raise ValueError(f"Unknown split-manifest root: {source}")
                    source_roots.add(source)
                    result[key] = destinations[source.name]
                else:
                    result[key] = relocate(item)
            return result
        return value

    relocated = relocate(manifest)
    if {root.name for root in source_roots} != set(destinations):
        raise ValueError(
            "Split manifest must cover exactly the configured dataset roots"
        )
    if len({root.parent for root in source_roots}) != 1:
        raise ValueError("Only a single mount-prefix relocation is allowed")
    return relocated


def validate_runtime_paths(
    config: dict[str, Any], *, checkpoint: str | Path | None = None
) -> None:
    runtime = config["runtime"]
    for name, value in {
        "datasets.vla_data.pretrained_norm_stats": config["datasets"]["vla_data"][
            "pretrained_norm_stats"
        ],
        "runtime.inference_norm_stats": runtime.get("inference_norm_stats")
        or config["datasets"]["vla_data"]["pretrained_norm_stats"],
    }.items():
        if not Path(value).is_file():
            raise FileNotFoundError(f"{name} does not exist: {value}")
    for key in ("video_assets", "text_assets"):
        if not Path(runtime[key]).is_dir():
            raise FileNotFoundError(f"runtime.{key} does not exist: {runtime[key]}")
    if checkpoint is None:
        raise ValueError(
            "Select a checkpoint using NOE_CHECKPOINT_PATH or checkpoint_path"
        )
    checkpoint_path = Path(checkpoint)
    if checkpoint_path.is_file():
        if (
            checkpoint_path.name != "mp_rank_00_model_states.pt"
            or checkpoint_path.parent.name != "native"
        ):
            raise ValueError(f"Expected a native model-state file: {checkpoint_path}")
        return
    ready = checkpoint_path / "READY"
    if not ready.is_file():
        if (checkpoint_path / "native/mp_rank_00_model_states.pt").is_file():
            return
        raise FileNotFoundError(
            f"checkpoint model weights do not exist: {checkpoint_path}"
        )
    manifest = json.loads(ready.read_text())
    weights = (
        "model.pt"
        if manifest["contract"]["format"] == "open_wam_model_weights_v1"
        else "native/mp_rank_00_model_states.pt"
    )
    if not (checkpoint_path / weights).is_file():
        raise FileNotFoundError(checkpoint_path / weights)


def require_contract(config: dict[str, Any]) -> None:
    model = config["model"]
    training = config["training"]
    if model["action_layout"] != "eef16" or model["action_horizon"] != 32:
        raise ValueError("RoboTwin contract requires EEF16 action chunks of length 32")
    if model["camera_order"] != ["head_camera", "left_camera", "right_camera"]:
        raise ValueError("Camera order differs from the audited three-camera contract")
    parent = model.get("parent")
    required = (
        "backbone",
        "action_projection_profiles",
        "mode",
        "checkpoint_layers",
        "attention_backend",
        "vae_microbatch",
        "text_batch_optimized",
        "reuse_head_latent",
        "vae_dtype",
    )
    if not isinstance(parent, dict) or any(key not in parent for key in required):
        raise ValueError(
            "model.parent must define the parent architecture and encoder settings"
        )
    if model["action_projection_profile"] != "agilex":
        raise ValueError("RoboTwin requires the agilex action projection profile")
    profiles = parent["action_projection_profiles"]
    if (
        not isinstance(profiles, list)
        or not all(isinstance(item, str) for item in profiles)
        or len(profiles) != len(set(profiles))
        or "agilex" not in profiles
    ):
        raise ValueError(
            "model.parent.action_projection_profiles must include the selected profile without duplicates"
        )
    if training["global_batch"] % training["microbatch"]:
        raise ValueError("global_batch must be divisible by microbatch")
    if training["backend"] != "deepspeed_zero2_bf16":
        raise ValueError("The audited training contract requires ZeRO-2 BF16")
    dataset = config["datasets"]["vla_data"]
    visual = dataset.get("visual_augmentation") or {}
    if visual is True or (isinstance(visual, dict) and visual.get("enabled")):
        raise ValueError("visual_augmentation must remain disabled")


def parent_model_config(config: dict[str, Any]) -> dict[str, Any]:
    require_contract(config)
    model = config["model"]
    parent = model["parent"]
    runtime = config["runtime"]
    return {
        "backbone": parent["backbone"],
        "action_layout": model["action_layout"],
        "action_projection": {"profiles": list(parent["action_projection_profiles"])},
        "mode": parent["mode"],
        "checkpoint_layers": parent["checkpoint_layers"],
        "attention_backend": parent["attention_backend"],
        "assets": runtime["video_assets"],
        "text_assets": runtime["text_assets"],
        "vae_microbatch": parent["vae_microbatch"],
        "text_batch_optimized": parent["text_batch_optimized"],
        "reuse_head_latent": parent["reuse_head_latent"],
        "vae_dtype": parent["vae_dtype"],
    }
