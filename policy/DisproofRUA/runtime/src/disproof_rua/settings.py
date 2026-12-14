"""Configuration dataclasses, defaults and loading; no run lifecycle logic."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
from pathlib import Path
import sys
from typing import Any, Mapping


@dataclass(frozen=True)
class Settings:
    codex_path: Path
    model: str
    base_url: str = ''
    api_key: str = field(default='', repr=False)
    api_key_pool: Path | None = None
    codex_auth_file: Path | None = None
    reasoning_effort: str | None = None
    adapter_path: Path | None = None
    adapter_config: dict[str, Any] = field(default_factory=dict)
    private_paths: tuple[Path, ...] = ()
    enabled: bool = True
    codex_sha256: str | None = None
    runtime_python: str = sys.executable
    agent_python: str | None = None
    agent_user: str | None = None
    max_requests: int | None = 500
    max_actions: int | None = 256
    action_timeout_s: float = 60
    device_startup_timeout_s: float = 180
    case_timeout_s: float | None = 3600
    max_output_tokens: int | None = 8192
    model_context_window: int | None = None
    model_auto_compact_token_limit: int | None = None
    provider_read_timeout_s: float = 330
    tool_images_as_user_messages: bool = False
    save_trace: bool = False

    def __post_init__(self) -> None:
        required = ("model", "runtime_python")
        if self.codex_auth_file is None:
            required += ("base_url",)
            if self.api_key_pool is None:
                required += ("api_key",)
            elif self.api_key:
                raise ValueError('Select a single API key or an API key pool')
        elif self.base_url or self.api_key or self.api_key_pool:
            raise ValueError('Local Codex login must not be combined with API credentials')
        elif self.max_output_tokens is not None:
            raise ValueError('Local Codex manages output tokens; set max_output_tokens to null')
        if self.codex_auth_file is not None and not isinstance(self.codex_auth_file, Path):
            raise TypeError('codex_auth_file must be a Path')
        if self.api_key_pool is not None and not isinstance(self.api_key_pool, Path):
            raise TypeError('api_key_pool must be a Path')
        if self.reasoning_effort not in (None, 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'):
            raise ValueError('Unsupported reasoning_effort')
        for name in required:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing configuration: {name}")
        if self.agent_python is not None and (not isinstance(self.agent_python, str) or not self.agent_python.strip()):
            raise ValueError('agent_python must select a prepared interpreter')
        if self.agent_user is not None and (not isinstance(self.agent_user, str) or not self.agent_user.strip()):
            raise ValueError('agent_user must name a prepared Linux account')
        if not isinstance(self.codex_path, Path):
            raise TypeError("Executable path must be a Path")
        for name in ("max_requests", "max_actions", "max_output_tokens",
                     "model_context_window", "model_auto_compact_token_limit"):
            value = getattr(self, name)
            if value is None:
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (self.model_context_window is not None and self.model_auto_compact_token_limit is not None
                and self.model_auto_compact_token_limit >= self.model_context_window):
            raise ValueError('The compaction threshold must be smaller than the context window')
        for name in ("action_timeout_s", "device_startup_timeout_s", "case_timeout_s", "provider_read_timeout_s"):
            value = getattr(self, name)
            if name == 'case_timeout_s' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
                raise ValueError(f"{name} must be a positive finite duration")
        if type(self.tool_images_as_user_messages) is not bool:
            raise TypeError('tool_images_as_user_messages must be a boolean')
        if type(self.save_trace) is not bool:
            raise TypeError('save_trace must be a boolean')
        if type(self.enabled) is not bool:
            raise TypeError("enabled must be a boolean")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Settings:
        values = {item.name: data[item.name] for item in fields(cls) if item.name in data}
        values["codex_path"] = Path(data["codex_path"]).expanduser()
        if data.get('adapter_path'):
            values['adapter_path'] = Path(data['adapter_path']).expanduser()
        if data.get('codex_auth_file'):
            values['codex_auth_file'] = Path(data['codex_auth_file']).expanduser()
        if data.get('api_key_pool'):
            values['api_key_pool'] = Path(data['api_key_pool']).expanduser()
        values['private_paths'] = tuple(Path(p).expanduser() for p in data.get('private_paths', ()))
        return cls(**values)


def load_settings(path: Path = Path(".disproof_rua/private.json")) -> Settings:
    return Settings.from_dict(json.loads(path.read_text()))


@dataclass(frozen=True)
class RuntimeSettings:
    adapter_path: Path
    adapter_config: dict[str, Any]
    case_timeout_s: float | None = 3600
    max_actions: int | None = 256
    action_timeout_s: float = 60
    save_trace: bool = False

    def __post_init__(self) -> None:
        if type(self.save_trace) is not bool:
            raise TypeError('save_trace must be a boolean')
        if self.max_actions is not None and (type(self.max_actions) is not int or self.max_actions <= 0):
            raise ValueError("max_actions must be a positive integer")
        for name in ("action_timeout_s", "case_timeout_s"):
            value = getattr(self, name)
            if name == 'case_timeout_s' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
                raise ValueError(f"{name} must be a positive finite duration")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeSettings:
        values = {item.name: data[item.name] for item in fields(cls) if item.name in data}
        values["adapter_path"] = Path(data["adapter_path"])
        return cls(**values)
