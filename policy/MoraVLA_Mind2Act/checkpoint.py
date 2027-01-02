"""Construct a Mind2Act policy and the identity verified by its official client."""

import hashlib
from pathlib import Path
import re
import subprocess

from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from .profiles import HERE as POLICY
from .mind2act.policy import Mind2ActPolicy, validate_config, read_stats
from .mind2act.public_memory import HORIZON

# Wire version required by the stock evaluator, separate from this server's Git revision.
PROTOCOL = "xpolicylab-ws@128e626278ef753fa8a86b16e3425a6359388b4c"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(cfg, root, backbone_config):
    revision = (
        cfg.get("source_commit")
        or subprocess.check_output(["git", "-C", str(POLICY), "rev-parse", "HEAD"], text=True).strip()
    )
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected a full Git commit ID")
    config = hashlib.sha256(f"pitch={cfg['pitch']}".encode())
    assets = [
        backbone_config,
        root / "config.yaml",
        root / "tokenizer.json",
        root / "processor_config.json",
        POLICY / "mind2act" / "X5A.urdf",
        *sorted(POLICY.glob("*.py")),
        POLICY / "deploy.yml",
        *sorted((POLICY / "mind2act").glob("*.py")),
    ]
    for path in assets:
        config.update(digest(path).encode())
    return {
        "model": cfg.get("model_id") or f"mind2act/MoraVLA/{root.name}",
        "protocol_version": PROTOCOL,
        "source_commit": revision,
        "checkpoint_sha256": digest(root / "model.safetensors"),
        "stats_sha256": digest(root / "dataset_statistics.json"),
        "config_sha256": config.hexdigest(),
        "action_horizon": HORIZON,
    }


def build_policy(cfg):
    if not cfg.get("backbone_config"):
        raise ValueError("Mind2Act requires backbone_config (Qwen3.5-4B config.json)")
    backbone = Path(cfg["backbone_config"]).expanduser()
    if not backbone.is_file():
        raise FileNotFoundError(backbone)
    root = resolve_checkpoint_root(cfg, POLICY / "checkpoints", policy_dir=POLICY)
    validate_config(root)
    read_stats(root)
    info = identity(cfg, root, backbone)
    pitch = "auto" if cfg["pitch"] == "auto" else int(cfg["pitch"])
    return Mind2ActPolicy(root, backbone, info, pitch)
