"""Configuration and package resource loader for Galbot-RUA."""
from __future__ import annotations

from importlib import resources
from typing import Any
import yaml


def resource(rel_path: str) -> str:
    return resources.files("galbot_rua").joinpath(rel_path).read_text(encoding="utf-8")


def defaults() -> dict[str, Any]:
    return yaml.safe_load(resource("configs/default.yaml"))
