"""The settings of ``deploy.yml``, checked. That file explains each one.

The evaluation client uses its own copy of the file, because it runs Codex and holds the access to
the model. The policy server only checks its copy and names the case.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from XPolicyLab.utils.load_file import load_yaml

DEPLOY_YML = Path(__file__).with_name("deploy.yml")


@dataclass(frozen=True)
class Settings:
    model: str
    effort: str | None
    auth: str
    auth_file: Path
    api_base: str | None
    api_format: str
    api_key_env: str
    codex_bin: str
    codex_config: Path
    shell: bool
    shell_python: str
    shell_image_history: bool
    shell_folder_mb: float
    shell_cpus: int
    view_image_pixels: int
    step_limit_scale: float
    time_limit_s: float
    chat_timeout_s: float
    end_wait_s: float
    auto_compact_tokens: int | None
    retries: int
    retry_wait_s: float
    max_steps_per_call: int
    max_waypoints: int
    jpeg_quality: int
    decimals: int
    narrate: bool
    record_dir: Path | None

    @classmethod
    def load(cls, ckpt_name: str) -> Settings:
        """The settings of this machine's ``deploy.yml`` for an evaluation of ``ckpt_name``."""
        return cls.from_deployment({**load_yaml(DEPLOY_YML), "ckpt_name": ckpt_name})

    @classmethod
    def from_deployment(cls, config: Mapping[str, Any]) -> Settings:
        """Read the content of ``deploy.yml``, where ``ckpt_name`` names the model unless ``model`` does."""
        names = [item.name for item in fields(cls)]
        missing = [name for name in names if name not in config]
        if missing:
            raise ValueError(f"deploy.yml has no {', '.join(missing)}")
        values = {name: config[name] for name in names}
        for name in ("auth_file", "codex_config", "shell_python", "record_dir"):
            needed = name in ("codex_config", "shell_python")
            if not isinstance(values[name], str) and (needed or values[name] is not None):
                raise ValueError(f"{name} must be a path, got {values[name]!r}")
        login = values["auth_file"] or Path(os.environ.get("CODEX_HOME") or "~/.codex") / "auth.json"
        values["auth_file"] = Path(login).expanduser()
        values["codex_config"] = Path(__file__).parent / Path(values["codex_config"]).expanduser()
        values["shell_python"] = str(Path(__file__).parent / Path(values["shell_python"]).expanduser())
        if values["record_dir"]:
            values["record_dir"] = Path(values["record_dir"]).expanduser()
        if values["model"] is None:
            values["model"] = config.get("ckpt_name")
        return cls(**values)

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("ckpt_name, the third argument of eval.sh, or model must name the model")
        kinds = {"str": (str,), "str | None": (str, type(None)), "int": (int,), "int | None": (int, type(None)),
                 "float": (int, float), "bool": (bool,)}
        for item in fields(self):
            value = getattr(self, item.name)
            if item.type in kinds and type(value) not in kinds[item.type]:
                raise ValueError(f"{item.name} must be of type {item.type}, got {value!r}")
        base = urlsplit(str(self.api_base or ""))
        if base.username is not None or base.query or base.fragment:
            # The address is in Codex's command line and in the record.
            raise ValueError("api_base must be a plain address without a login or a query")
        if self.auth == "api_key":
            if base.scheme not in ("http", "https") or not base.hostname or not self.api_key_env:
                raise ValueError("auth api_key needs an http(s) api_base and an api_key_env")
        elif self.auth != "subscription":
            raise ValueError("auth must be subscription or api_key")
        if self.api_format not in ("responses", "chat"):
            raise ValueError("api_format must be responses or chat")
        if self.api_format == "chat" and self.auth != "api_key":
            raise ValueError("api_format chat needs auth api_key")
        if self.shell_folder_mb < 100:
            raise ValueError("shell_folder_mb must be at least 100, because it also limits Codex's own files")
        if self.auto_compact_tokens is not None and self.auto_compact_tokens < 1:
            raise ValueError("auto_compact_tokens must be at least 1, or null")
        if min(self.shell_cpus, self.max_steps_per_call, self.max_waypoints) < 1:
            raise ValueError("shell_cpus, max_steps_per_call and max_waypoints must be at least 1")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must lie between 1 and 100")
        if not all(0 <= value < math.inf for value in (self.decimals, self.retries, self.retry_wait_s)):
            raise ValueError("decimals, retries and retry_wait_s must be finite and not negative")
        positive = ("step_limit_scale", "time_limit_s", "chat_timeout_s", "end_wait_s", "shell_folder_mb",
                    "view_image_pixels")
        if not all(0 < getattr(self, name) < math.inf for name in positive):
            raise ValueError(f"{', '.join(positive)} must be finite and positive")

    def agent_time(self, used_s: float) -> dict[str, float]:
        """What the model is told about its time, of which it has used ``used_s``."""
        limit = self.time_limit_s
        return {"used": round(used_s), "limit": limit, "remaining": max(round(limit - used_s), 0)}
