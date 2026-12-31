"""Settings for the single direct-tool policy packaged by export_policy.py."""
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def deployment_config(overrides):
    deployment = yaml.safe_load((ROOT / "deploy.yml").read_text(encoding="utf-8"))
    policy = yaml.safe_load((ROOT / "configs/Seenton-SparkBrain.yml").read_text(encoding="utf-8"))
    for key in ("model", "effort"):
        if overrides.get(key) is not None and overrides[key] != policy[key]:
            raise ValueError(f"Conflicting {key} for Seenton-SparkBrain")
    config = {**deployment, **policy}
    config.update({key: value for key, value in overrides.items() if key in config and value is not None})
    return config


def effective_runtime_summary(config):
    return {
        "model": config["model"],
        "effort": config["effort"],
        "effective_flags": {"observation_only_compliance": True, "enable_passive_diagnostics": True},
    }
