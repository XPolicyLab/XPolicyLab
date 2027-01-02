"""Validate the public Mind2Act control and transport contract before loading weights."""

from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def load_yaml(path):
    values = yaml.safe_load(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return values


def resolve(config):
    cfg = load_yaml(HERE / "deploy.yml")
    cfg.update({k: v for k, v in config.items() if v is not None})
    if str(cfg["bench_name"]).casefold() != "mind2act" or cfg["policy_name"] != HERE.name:
        raise ValueError("Select the MoraVLA_Mind2Act policy and the Mind2Act benchmark")
    cfg["bench_name"] = "Mind2Act"
    if cfg["protocol"] != "ws" or cfg["eval_batch"]:
        raise ValueError("Mind2Act requires one evaluation stream over WebSocket")
    if (cfg["env_cfg_type"], cfg["action_type"], cfg["control_hz"], cfg["execution_horizon"]) != (
        "arx_x5", "ee", 30, 50
    ):
        raise ValueError("Expected arx_x5, ee, 30 Hz and 50 commands per observation")
    if str(cfg["pitch"]) not in ("auto", "30", "35"):
        raise ValueError("Expected pitch auto, 30 or 35")
    if not isinstance(cfg["port"], int) or not 0 <= cfg["port"] <= 65535:
        raise ValueError("Expected a TCP port between 0 and 65535")
    cfg.pop("seed", None)  # Scene selection is owned by the evaluator.
    return cfg
