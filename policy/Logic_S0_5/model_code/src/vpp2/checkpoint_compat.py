"""Resolve the four Hydra targets embedded in the paired Logic-S0.5 checkpoints."""


ACTION_FORMAT = "vpp2_wan21_action_v1"


def action_config(payload, expected_step=None):
    prefix, suffix, tail = str(payload.get("format", "")).partition("_wan21_action_v1")
    if not prefix.isidentifier() or not suffix or tail:
        raise ValueError("Unsupported action checkpoint format")
    step = payload.get("step")
    if payload.get("training_mode") != "joint" or type(step) is not int or step <= 0:
        raise ValueError("Expected a joint checkpoint with a positive step")
    if step != (11000 if expected_step is None else int(expected_step)):
        raise ValueError("Action checkpoint step differs from the selected release or local export")
    processor = "datasets.lerobot.processors"
    transforms = "datasets.lerobot.transforms"
    targets = {
        f"{prefix}.runtime.create_{prefix}_wan21_14b":
            "vpp2.runtime.create_vpp2_wan21_14b",
        f"{prefix}.{processor}.{prefix}_processor.{prefix.upper()}Processor":
            f"vpp2.{processor}.vpp2_processor.VPP2Processor",
        f"{prefix}.{transforms}.image.ToTensor":
            f"vpp2.{transforms}.image.ToTensor",
        f"{prefix}.{transforms}.action_state_merger.ConcatLeftAlign":
            f"vpp2.{transforms}.action_state_merger.ConcatLeftAlign",
    }

    def resolve(value):
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, dict):
            return {k: targets[v] if k == "_target_" else resolve(v) for k, v in value.items()}
        return value

    return resolve(payload["resolved_config"])


def validate_video_checkpoint(payload, video, path):
    if not video.get("dit") or video.get("step") != payload.get("step"):
        raise ValueError(f"Video tensors missing or paired checkpoint step mismatch: {path}")
