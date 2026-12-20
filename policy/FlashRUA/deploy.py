"""Official XPolicyLab/RoboDojo deployment adapter for FlashRUA.

Pure RGB (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) + encoder proprioception.
Zero simulator ground-truth state, zero simulator depth sensor, zero task-name branching.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

POLICY_DIR = Path(__file__).resolve().parent

_DEPLOY_YAML_TO_ENV = {
    "rd_arch": "FLASHRUA_RD_ARCH",
    "model": "FLASHRUA_MODEL",
    "thinking_policy": "FLASHRUA_THINKING_POLICY",
    "thinking_high_level": "FLASHRUA_THINKING_HIGH_LEVEL",
    "hybrid_base_effort": "FLASHRUA_HYBRID_BASE_EFFORT",
    "thinking_max_tokens": "FLASHRUA_THINKING_MAX_TOKENS",
    "history_image_horizon": "FLASHRUA_HISTORY_IMAGE_HORIZON",
    "max_turns": "FLASHRUA_MAX_TURNS",
    "max_seconds": "FLASHRUA_MAX_SECONDS",
    "kv_cache_mode": "FLASHRUA_KV_CACHE_MODE",
    "max_uncached_input_tokens": "FLASHRUA_MAX_UNCACHED_INPUT_TOKENS",
    "max_total_images": "FLASHRUA_MAX_TOTAL_IMAGES",
}


def _apply_deploy_yml_defaults() -> None:
    """Apply `flashrua:` defaults from deploy.yml without overriding explicit environment variables."""
    yml_path = POLICY_DIR / "deploy.yml"
    if not yml_path.is_file():
        return
    try:
        import yaml

        data = yaml.safe_load(yml_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return
    section = data.get("flashrua") if isinstance(data, dict) else None
    if not isinstance(section, dict):
        return
    for key, env_name in _DEPLOY_YAML_TO_ENV.items():
        if key in section and section[key] is not None:
            os.environ.setdefault(env_name, str(section[key]))


def _ensure_flashrua_importable() -> None:
    src_override = os.environ.get("FLASHRUA_SRC", "").strip()
    candidates = [Path(src_override).expanduser()] if src_override else []
    candidates.extend(
        [
            POLICY_DIR / "runtime",
            POLICY_DIR / "src",
            POLICY_DIR.parent.parent / "src",
        ]
    )
    for c in candidates:
        if c and (c / "flashrua" / "__init__.py").is_file():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return
    try:
        import flashrua  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "FlashRUA runtime not found; run `bash policy/FlashRUA/install.sh` or set FLASHRUA_SRC"
        ) from exc


def eval_one_episode(TASK_ENV: Any, model_client: Any = None) -> None:
    _apply_deploy_yml_defaults()
    _ensure_flashrua_importable()
    os.environ.setdefault("FLASHRUA_RD_ARCH", "hybrid_queue")
    from flashrua.env.robodojo.deploy import eval_one_episode as _eval_one

    _eval_one(TASK_ENV, model_client)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any = None) -> None:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise RuntimeError(f"FlashRUA requires eval_batch=false (got num_envs={num_envs})")
    eval_one_episode(TASK_ENV, model_client)
