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
    effort: str
    auth: str
    auth_file: Path
    api_base: str | None
    api_key_env: str
    codex_bin: str
    codex_config: Path
    time_limit_s: float
    end_wait_s: float
    retries: int
    retry_wait_s: float
    max_steps_per_call: int
    max_waypoints: int
    jpeg_quality: int
    decimals: int
    narrate: bool
    record_dir: Path | None

    @classmethod
    def load(cls, model: str) -> Settings:
        """The settings of this machine's ``deploy.yml`` for the Codex model ``model``."""
        return cls.from_deployment({**load_yaml(DEPLOY_YML), "ckpt_name": model})

    @classmethod
    def from_deployment(cls, config: Mapping[str, Any]) -> Settings:
        """Read the content of ``deploy.yml``, where ``ckpt_name`` names the model."""
        names = [item.name for item in fields(cls) if item.name != "model"]
        missing = [name for name in names if name not in config]
        if missing:
            raise ValueError(f"deploy.yml has no {', '.join(missing)}")
        values = {name: config[name] for name in names}
        for name in ("auth_file", "codex_config", "record_dir"):
            if not isinstance(values[name], str) and (values[name] is not None or name == "codex_config"):
                raise ValueError(f"{name} must be a path, got {values[name]!r}")
        login = values["auth_file"] or Path(os.environ.get("CODEX_HOME") or "~/.codex") / "auth.json"
        values["auth_file"] = Path(login).expanduser()
        values["codex_config"] = Path(__file__).parent / Path(values["codex_config"]).expanduser()
        if values["record_dir"]:
            values["record_dir"] = Path(values["record_dir"]).expanduser()
        return cls(model=config.get("ckpt_name"), **values)

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("ckpt_name, the third argument of eval.sh, must name the Codex model")
        kinds = {"str": (str,), "int": (int,), "float": (int, float), "bool": (bool,)}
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
        if min(self.max_steps_per_call, self.max_waypoints) < 1:
            raise ValueError("max_steps_per_call and max_waypoints must be at least 1")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must lie between 1 and 100")
        if not all(0 <= value < math.inf for value in (self.decimals, self.retries, self.retry_wait_s)):
            raise ValueError("decimals, retries and retry_wait_s must be finite and not negative")
        if not all(0 < value < math.inf for value in (self.time_limit_s, self.end_wait_s)):
            raise ValueError("time_limit_s and end_wait_s must be finite and positive")
