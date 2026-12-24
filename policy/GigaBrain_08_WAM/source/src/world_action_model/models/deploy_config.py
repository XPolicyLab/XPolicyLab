"""Read deployment settings without importing an external runtime."""

from pathlib import Path

import yaml


def read_deploy_config(path):
    if path is None:
        return {}
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("Deployment config must contain a mapping")
    inference = config.get("inference", {})
    for key in ("denoise_mode", "inference_mode"):
        if inference.get(key, "sync") != "sync":
            raise ValueError(f"Giga World Policy deployment currently requires {key}=sync")
    if inference.get("inference_delay_steps") is not None:
        raise ValueError("Synchronous execution does not support inference_delay_steps")
    if inference.get("horizon_policy", "fixed") != "fixed":
        raise ValueError("Only horizon_policy=fixed is supported")
    if inference.get("variance_shift_alpha", 1.) != 1. or inference.get("linear_offset", 0.) != 0.:
        raise ValueError("Synchronous denoising requires the default shift/offset controls")
    latch = inference.get("contact_latch")
    if latch is not None:
        if not isinstance(latch, dict) or set(latch) - {"enabled", "grip_horizon", "params"}:
            raise ValueError("contact_latch takes enabled, grip_horizon and params")
        if type(latch.get("enabled", False)) is not bool:
            raise ValueError("contact_latch.enabled must be a boolean")
        grip = latch.get("grip_horizon", 0.)
        if isinstance(grip, bool) or not isinstance(grip, (int, float)) or grip < 0:
            raise ValueError("contact_latch.grip_horizon must be a nonnegative number")
        if latch.get("enabled", False):
            from .contact_latch import latch_parameters
            latch_parameters(latch.get("params"))
    from .deploy_execution import selection_settings
    selection_settings(inference.get("sample_selection"))
    cap = inference.get("max_executed_steps")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 8):
        raise ValueError("max_executed_steps must be null or an integer >= 8")
    robodojo = config.get("robodojo")
    if robodojo is not None:
        if not isinstance(robodojo, dict) or set(robodojo) - {"policy_ik"}:
            raise ValueError("robodojo takes only policy_ik")
        from .robodojo_ik import policy_ik_settings
        policy_ik_settings(robodojo.get("policy_ik"))
    if config.get("optimization", {}).get("save_video", {}).get("enabled", False):
        raise ValueError("Automatic video-file dumping is not supported; use generate(decode_video=True)")
    return config
