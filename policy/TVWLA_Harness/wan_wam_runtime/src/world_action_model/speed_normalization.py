"""Dimension-aware, portable normalization contract for GWP."""
import hashlib
import json
import numpy as np
from .temporal_sampling import validate_speed_factor


def bundle_digest(bundle):
    return hashlib.sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_bundle(bundle, speeds=None):
    if not isinstance(bundle, dict) or bundle.get("schema_version") != 2:
        raise ValueError("GWP requires a schema-2 normalization bundle")
    dim = bundle.get("action_dim")
    names = bundle.get("active_joint_names", [])
    if type(dim) is not int or dim < 1 or len(names) != dim or len(set(names)) != dim:
        raise ValueError("Invalid action dimension/joint names")
    if any(not isinstance(n, str) or not n for n in names):
        raise ValueError("Joint names must be nonempty strings")
    if bundle.get("horizon") != 48 or bundle.get("action_representation") != "commanded_minus_current_qpos_all_active":
        raise ValueError("Unexpected horizon or action representation")
    if bundle.get("boundary") != "repeat_last_frame_of_start_phase" or bundle.get("sample_starts") != "all_original_valid_frames":
        raise ValueError("Unexpected sampling/boundary policy")
    if bundle.get("norm_padding_policy") != "include":
        raise ValueError("Statistics include repeated padding")
    actual = []
    for key in bundle.get("actions", {}):
        k = validate_speed_factor(int(key))
        if key != str(k):
            raise ValueError("Noncanonical speed key")
        actual.append(k)
    if not actual or (speeds is not None and set(actual) != set(speeds)):
        raise ValueError("Normalization/model speeds differ")
    for stats in [bundle["state"], *bundle["actions"].values()]:
        for key in ("mean", "std", "min", "max", "q01", "q99"):
            value = np.asarray(stats[key], dtype=float)
            if value.shape != (dim,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid {dim}-dimensional statistics: {key}")
        if (np.asarray(stats["std"]) < 0).any() or (np.asarray(stats["q99"]) < np.asarray(stats["q01"])).any():
            raise ValueError("Invalid normalization range")
    return bundle


def select_stats(bundle, speed):
    speed = validate_speed_factor(speed)
    if str(speed) not in bundle["actions"]:
        raise ValueError(f"No statistics for {speed}x")
    return {"norm_stats": {"observation.state": bundle["state"], "action": bundle["actions"][str(speed)]}}


def normalize(value, stats):
    value = np.asarray(value, dtype=np.float32)
    low = np.asarray(stats["q01"], dtype=np.float32)
    scale = np.maximum(np.asarray(stats["q99"], dtype=np.float32) - low, np.float32(1e-8))
    if value.shape[-1] != len(low) or not np.isfinite(value).all():
        raise ValueError("Invalid input for normalization")
    return (value - low) / scale * 2 - 1


def denormalize(value, stats):
    value = np.asarray(value, dtype=np.float32)
    low = np.asarray(stats["q01"], dtype=np.float32)
    scale = np.maximum(np.asarray(stats["q99"], dtype=np.float32) - low, np.float32(1e-8))
    if value.shape[-1] != len(low) or not np.isfinite(value).all():
        raise ValueError("Invalid predicted action")
    return (value + 1) * .5 * scale + low
