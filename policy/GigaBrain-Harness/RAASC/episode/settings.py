"""Run configuration, read from deploy.yml; any field can be overridden with an environment variable named GIGABRAIN_RAASC_<FIELD>.

``loop_profile`` picks a group of defaults first (PROFILES); deploy.yml and the environment still override each setting of it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

#: loop profiles; unbounded: no limit on replies and the clock texts (wall-clock time left after
#: each call, the continuation note).  images_bytes_max: run limit
PROFILES: dict[str, dict[str, Any]] = {
    "": {},
    "unbounded": {"max_turns": 0, "images_bytes_max": 30_000_000, "clock_texts": True},
}
_KEYS: dict[str, str] = {}  #: keys read from the environment, by variable name (the variable itself is removed)


@dataclass
class Settings:
    #: "openai" (chat completions), "responses" (the Responses API, reasoning sent back) or "anthropic" (Messages API, for Claude)
    api: str = "openai"
    api_base: str = "https://api.example.com/v1"
    system_in: str = "developer"  #: responses only: the system prompt as a developer message (cached) or in "instructions"
    api_key_file: str = "~/.config/raasc/api-key"  #: empty: the key comes from the environment variable api_key_env
    api_key_env: str = "OPENAI_API_KEY"
    ca_file: str = ""  #: a private CA for the gateway's certificate (empty: the usual ones)
    model: str = "gpt-6-astra"
    reasoning_effort: str = "high"
    thinking_display: str = "summarized"  #: Anthropic only: what the thinking blocks show ("summarized" or "omitted")
    max_tokens: int = 8192
    loop_profile: str = ""  #: "" (this loop's own defaults) or "unbounded" (see PROFILES)
    # limits of an episode
    max_turns: int = 100  #: 0: no limit (time, steps and the gateway still end the episode)
    budget_s: float = 5400.0
    clock_texts: bool = False  #: the unbounded profile's texts: time left after each call, the continuation note, no reply count
    # the picture window (episode/dialogue.py): the start pictures and the newest ones, at most images_max pictures and
    # images_bytes_max bytes of data URIs per request
    images_max: int = 50  #: run limit, at most IMAGES_PER_REQUEST (episode/loop.py)
    images_bytes_max: int = 10_000_000  #: run limit: data-URI bytes per request
    jpeg_quality: int = 90  #: run limit: JPEG quality of a picture sent
    # one cell
    cell_cpu_s: float = 120.0
    cell_idle_s: float = 150.0
    cell_total_s: float = 1800.0
    #: "" = managed (the policy server starts its own SAM3 service), a URL = an external one, "none" = no perception
    sam3_url: str = ""
    sam3_python: str = ""  #: the interpreter (or wrapper script) that runs services/sam3_server.py; empty: this one
    sam3_checkpoint: str = ""  #: empty: <policy dir>/checkpoints/sam3.pt
    sam3_gpu: str = ""  #: CUDA_VISIBLE_DEVICES of the service; empty: the policy's own
    sam3_start_s: float = 600.0  #: how long a start (or an external service) may take to answer /health
    sam3_args: str = ""  #: more arguments for sam3_server.py (split like a shell would, never run by one)
    require_perception: bool = True  #: no perception after the check at the episode's start: the episode ends with an error
    request_timeout_s: float = 900.0
    stream: bool = True  #: gateways often allow only a few non-streaming requests a minute
    #: only for a self-hosted Qwen on vLLM: send each reply's reasoning back with it.  Hosted models do not use it, and a gateway
    #: may refuse the key
    history_reasoning: bool = False
    #: a file of cells to run instead of asking the model, for offline tests (episode/scripted.py)
    script: str = ""

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Settings":
        out = cls()
        profile = str(os.environ.get("GIGABRAIN_RAASC_LOOP_PROFILE", config.get("loop_profile", "")) or "")
        if profile not in PROFILES:
            raise ValueError(f"loop_profile {profile!r} is not supported; the choices are {sorted(PROFILES)}")
        for name, value in PROFILES[profile].items():
            setattr(out, name, value)
        for item in fields(cls):
            default = getattr(out, item.name)
            value = os.environ.get("GIGABRAIN_RAASC_" + item.name.upper(), config.get(item.name, default))
            if value is not None:
                setattr(out, item.name, _as(type(default), value))
        return out

    def api_key(self) -> str:
        """From api_key_file when it is set and exists, else from the environment variable api_key_env, which is then removed from
        this process's environment (so neither the model's cells nor any child process sees it)."""
        if not self.api_key_file:
            return _key_from_env(self.api_key_env or "OPENAI_API_KEY", "")
        path = Path(self.api_key_file).expanduser()
        if path.exists():
            return path.read_text().strip()
        return _key_from_env(self.api_key_env or "OPENAI_API_KEY", f"{path} does not exist and ")

    def as_record(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self) if item.name != "api_key_file"}


def _key_from_env(name: str, where: str) -> str:
    """The key in the environment variable ``name``, which is then removed; a key taken once is kept for the next episodes.
    ``where`` goes in front of the variable's name in the error raised for a missing key."""
    key = os.environ.pop(name, "").strip() or _KEYS.get(name, "")
    if not key:
        raise RuntimeError(f"no API key: {where}{name} is not set")
    _KEYS[name] = key
    return key


def _as(kind: type, value):
    if kind is bool and isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return kind(value)
