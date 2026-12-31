from __future__ import annotations

from typing import Any

import numpy as np


def validate_state(state: Any) -> np.ndarray:
    value = np.asarray(state, dtype=np.float32)
    if value.shape != (16,):
        raise ValueError(
            f"RoboTwin EEF16 state must have shape (16,), got {value.shape}"
        )
    if not np.isfinite(value).all():
        raise ValueError("RoboTwin state contains non-finite values")
    return value


def validate_action(action: Any) -> np.ndarray:
    value = np.asarray(action, dtype=np.float32)
    if value.shape != (32, 16):
        raise ValueError(f"RoboTwin action must have shape (32, 16), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("RoboTwin action contains non-finite values")
    return value


def wxyz_to_xyzw(eef16: Any) -> np.ndarray:
    value = np.asarray(eef16, dtype=np.float32).copy()
    if value.shape[-1] != 16:
        raise ValueError(f"Expected EEF16, got {value.shape}")
    for offset in (0, 8):
        quaternion = value[..., offset + 3 : offset + 7].copy()
        value[..., offset + 3 : offset + 7] = quaternion[..., [1, 2, 3, 0]]
    return value


def xyzw_to_wxyz(eef16: Any) -> np.ndarray:
    value = np.asarray(eef16, dtype=np.float32).copy()
    if value.shape[-1] != 16:
        raise ValueError(f"Expected EEF16, got {value.shape}")
    for offset in (0, 8):
        quaternion = value[..., offset + 3 : offset + 7].copy()
        value[..., offset + 3 : offset + 7] = quaternion[..., [3, 0, 1, 2]]
    return value
