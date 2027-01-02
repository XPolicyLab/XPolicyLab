"""Resolve one SYNWorld-V1-Duo snapshot and read its inference configuration."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from operator import index
from pathlib import Path

from XPolicyLab.utils.checkpoint_resolver import (
    DEFAULT_EXPLICIT_KEYS,
    resolve_checkpoint_root,
)

from . import CONTROL_HZ, EXECUTION_HORIZON, PREDICTION_HORIZON, REPLAN_STRIDE


def resolve_checkpoint(model_cfg: dict, policy_dir: Path, *, include_vlm: bool = False) -> Path:
    """Prefer local checkpoints and download VLM files only for a managed local server."""
    name = str(model_cfg.get("ckpt_name") or "").strip()
    explicit = any(str(model_cfg.get(key) or "").strip() for key in DEFAULT_EXPLICIT_KEYS)
    repo = model_cfg.get("hf_repo_id")
    if name or explicit:
        try:
            return resolve_checkpoint_root(model_cfg, policy_dir / "checkpoints")
        except FileNotFoundError:
            # Bare owner/name is the Hub shorthand. Use ./owner/name to force a local path.
            if (
                explicit
                or name.startswith("checkpoints/")
                or not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", name)
            ):
                raise
            repo = name
    if not repo:
        raise ValueError("Supply a local checkpoint path or a Hugging Face repo ID")

    from huggingface_hub import constants, snapshot_download

    snapshot = snapshot_download(
        repo_id=repo,
        revision=model_cfg.get("hf_revision") or os.getenv("HF_REVISION"),
        local_files_only=constants.HF_HUB_OFFLINE,
        ignore_patterns=None if include_vlm else ["vlm/*"],
    )
    return Path(snapshot)


def read_json(path: Path) -> dict:
    """Read a JSON object from a model component."""
    return json.loads(path.read_bytes())


def _relative(name: str) -> Path:
    """Reject paths escaping the model directory while allowing Hub blob symlinks."""
    path = Path(name)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative model asset path, got {name!r}")
    return path


@dataclass(frozen=True)
class Checkpoint:
    """Validated model and preprocessing metadata for a local snapshot."""

    root: Path
    config: dict
    processor: dict

    def component(self, name: str) -> Path:
        """Locate a component used by the action model."""
        return self.root / self.config["components"][name]

    def statistics(self) -> dict:
        """Verify and parse the single set of action normalization parameters."""
        entry = self.processor["normalization"]
        path = self.component("stats") / _relative(entry["file"])
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Statistics checksum mismatch for {path}")
        return json.loads(data)

    @classmethod
    def load(cls, root: Path) -> Checkpoint:
        """Validate the versioned X5 inference contract before loading any weights."""
        config = read_json(root / "config.json")
        if config.get("model_type") != "synworld_v1_duo" or config.get("schema_version") != 2:
            raise ValueError(f"Expected a SYNWorld-V1-Duo schema v2 snapshot at {root}")
        if (
            config["robot"] != "arx_x5"
            or config["action_type"] != "joint"
            or config["torch_dtype"] != "bfloat16"
            or config["action_dim"] != 71
            or config["control_dim"] != 14
            or config["control_frequency_hz"] != CONTROL_HZ
            or index(config["prediction_horizon"]) != PREDICTION_HORIZON
            or config["execute_horizon"] != EXECUTION_HORIZON
            or config["replan_stride"] != REPLAN_STRIDE
            or config["position_video_fps"] != CONTROL_HZ / 4
            or config["position_action_fps"] != CONTROL_HZ
        ):
            raise ValueError("Unsupported SYNWorld-V1-Duo control layout or time grid")
        for name in ("wam", "vae", "text_encoder", "tokenizer", "stats"):
            path = root / _relative(config["components"][name])
            if not path.is_dir():
                raise FileNotFoundError(path)
        processor = read_json(root / _relative(config["processor_config"]))
        if processor.get("schema_version") != 2:
            raise ValueError("Expected a SYNWorld-V1-Duo schema v2 processor")
        video = processor["video"]
        # These values feed Python deque, array indices and tensor splits directly.
        if (
            index(processor["action"]["observation_ticks"]) != 251
            or index(processor["text"]["max_length"]) != 512
            or list(map(index, video["vae_segment_lengths"])) != [1, 9, 9]
            or list(map(index, video["sparse_tick_offsets"])) != list(range(-250, -49, 25))
            or list(map(index, video["recent_tick_offsets"])) != list(range(-32, 1, 4))
            or list(map(index, video["history_latent_tick_offsets"])) != [-250, -150, -50, -32, -16, 0]
            or video["position_stride_ticks"] != 16
            or video["future_latent_positions"] != [1, 2]
        ):
            raise ValueError("Incompatible SYNWorld-V1-Duo text, video or action history layout")
        return cls(root, config, processor)
