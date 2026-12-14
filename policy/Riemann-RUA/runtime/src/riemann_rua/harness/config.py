"""Explicit episode settings, adapted from riemann_rua Settings (Apache-2.0)."""
import os
from pathlib import Path
from dataclasses import dataclass, fields
from typing import Any

@dataclass
class HarnessSettings:
    #: "openai" (chat completions, default for vLLM) or "anthropic" (Messages API)
    api: str = "openai"
    api_base: str = "http://127.0.0.1:18380/v1"
    api_key_file: str = ""
    model_key_env: str = ""
    #: a private CA for the gateway's certificate (empty: the usual ones)
    ca_file: str = ""
    model: str = "Riemann-RUA-27B"
    reasoning_effort: str = ""
    #: Anthropic only: what the thinking blocks show ("summarized" or "omitted")
    thinking_display: str = "summarized"
    max_tokens: int = 24576
    skills: bool = False
    prompt_profile: str = "enhanced"
    ladder: bool = False
    max_turns: int = 200
    budget_s: float = 10800.0
    stagnation_mode: str = "off"
    decision_state: bool = False
    nudges: int = 3
    #: the picture window (runtime/conversation.py): at most images_max pictures and images_bytes_max bytes of
    #: data URIs (as sent) per request; beyond either the oldest go, down to images_low and 70% of the bytes
    images_max: int = 90
    images_low: int = 60
    images_bytes_max: int = 10_000_000
    jpeg_quality: int = 90
    cell_cpu_s: float = 120.0
    cell_idle_s: float = 150.0
    cell_total_s: float = 1800.0
    #: Pure-RGB evaluation keeps depth disabled (False); perception uses calibrated RGB cameras only.
    depth: bool = False
    local_seg: bool = True
    request_timeout_s: float = 600.0
    #: stream the replies (disabled by default for deterministic vLLM serving)
    stream: bool = False
    #: Send each reply's reasoning trace back into the OpenAI message history (off by default).
    history_reasoning: bool = False
    #: motion speed profile (clean/ik.py SPEEDS): "v1" single static joint velocity profile
    motion: str = "v1"
    #: Scripted replay is disabled on this eval-only submission branch (kept empty).
    script: str = ""

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "HarnessSettings":
        """Explicit configuration wins; RIEMANN_RUA_<NAME> fills omitted fields."""
        out = cls()
        for f in fields(cls):
            value = cfg.get(f.name, getattr(out, f.name))
            env = os.environ.get("RIEMANN_RUA_" + f.name.upper())
            if env is not None and (f.name not in cfg or (f.name in {"api_base", "model", "model_key_env", "api_key_file"} and not str(value or "").strip())):
                value = env
            if value is None:
                continue
            kind = type(getattr(out, f.name))
            if kind is bool and isinstance(value, str):
                value = value.strip().lower() in ("1", "true", "yes", "on")
            setattr(out, f.name, kind(value))
        if out.stagnation_mode not in {"off", "shadow", "enforce"}:
            raise ValueError("stagnation_mode must be off, shadow, or enforce")
        return out

    def api_key(self):
        """Read only explicitly configured credentials; never search a home default."""
        if self.model_key_env:
            value = os.environ.get(self.model_key_env, "")
            if value:
                return value
        if self.api_key_file:
            try:
                value = Path(self.api_key_file).expanduser().read_text().strip()
            except OSError as error:
                raise ValueError("Configured model credential file is unavailable") from error
            if not value:
                raise ValueError("Configured model credential file is empty")
            return value
        if self.model_key_env:
            raise ValueError("Configured model credential environment variable is missing")
        from urllib.parse import urlsplit
        parsed = urlsplit(self.api_base)
        host = (parsed.hostname or "").strip().lower()
        if parsed.scheme != "http" and host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("A hosted model needs an explicit api_key_env or api_key_file")
        return "local-no-auth"


# A harness profile owns execution/observation/skill limits. Provider identity,
# credentials and generation settings always come from the separate model file.
_MODEL_FIELDS = frozenset({
    "api", "api_base", "api_key_file", "model_key_env", "ca_file", "model",
    "reasoning_effort", "thinking_display", "max_tokens", "request_timeout_s",
    "stream", "history_reasoning",
})
_PROFILE_ALIASES = {
    "max_turns": "max_model_turns", "budget_s": "actor_wall_timeout_s",
    "images_max": "max_context_images", "cell_cpu_s": "python_timeout_s",
}


def build_settings(spec, model, script=None):
    """Build complete known settings; canonical fields win compatibility aliases.

    Unknown profile keys remain available to the adapter, but never become new
    runtime attributes. Sampling stays in model_config, not the harness profile.
    An explicit CLI script wins a profile script, including an empty override.
    """
    profile = spec.get("harness", {}) or {}
    known = {field.name for field in fields(HarnessSettings)}
    options = {key: value for key, value in profile.items()
               if key in known and key not in _MODEL_FIELDS}
    for canonical, alias in _PROFILE_ALIASES.items():
        if canonical not in options and alias in profile:
            options[canonical] = profile[alias]
    # These are the existing CLI defaults, not the lower-level class defaults.
    defaults = {"skills": False, "ladder": False, "prompt_profile": "enhanced", 
                "images_max": 20, "max_turns": 40, "budget_s": 1800}
    for key, value in defaults.items():
        options.setdefault(key, value)
    options.setdefault("images_low", min(14, int(options["images_max"])))
    api = model.get("api", "openai")
    if "api_base" in model:
        api_base = model["api_base"]
    else:
        api_base = model["base_url"]
    options.update({
        "api": api, "api_base": api_base, "model": model["model"],
        "api_key_file": model.get("api_key_file", ""),
        "model_key_env": model.get("model_key_env", model.get("api_key_env", "")),
        "ca_file": model.get("ca_file", ""),
        # Local thinking-enabled profiles use chat_template_kwargs for effort; their empty
        # top-level effort must remain unchanged. Anthropic keeps its original
        # high default and explicit provider effort is forwarded for every API.
        "reasoning_effort": model.get("reasoning_effort", "high" if api == "anthropic" else ""),
        "thinking_display": model.get("thinking_display", "summarized"),
        "stream": model.get("stream", api == "anthropic"),
        "history_reasoning": model.get("history_reasoning", False),
        "max_tokens": model.get("max_tokens", 24576),
        "request_timeout_s": model.get("request_timeout_s", model.get("timeout_s", 180)),
    })
    selected_script = script if script is not None else options.get("script", "")
    options["script"] = str(Path(selected_script).resolve()) if selected_script else ""
    return HarnessSettings.from_config(options)
