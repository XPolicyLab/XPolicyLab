"""Non-batched standard callback. Local counts describe synchronous returns only."""
from __future__ import annotations

from functools import lru_cache
from types import MappingProxyType
import json
import os
import time
import numpy as np


SIDES = ("left", "right")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


@lru_cache(maxsize=1)
def joint_widths():
    """Read the public embodiment schema in each environment on first use."""
    from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_robot_state_schema
    return MappingProxyType(get_robot_state_schema("joint", get_robot_action_dim_info("arx_x5")))


def _array(vector, width):
    a = np.asarray(vector)
    if a.shape != (width,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("invalid public joint vector")
    return a.copy()


def _camera_matrices(source):
    """Keep only matching public matrices. Image shape is known after framework decoding."""
    try:
        supplied = [k for k in ("extrinsic_matrix", "extrinsics_matrix") if k in source]
        if "intrinsic_matrix" not in source or not supplied:
            return {}
        data = {}
        for key in ("intrinsic_matrix", *supplied):
            matrix = np.asarray(source[key])
            width = 3 if key == "intrinsic_matrix" else 4
            if (matrix.shape != (width, width) or matrix.dtype.kind not in "fiu"
                    or not np.isfinite(matrix).all()):
                return {}
            data[key] = matrix.copy()
        if len(supplied) == 2 and not np.array_equal(data[supplied[0]], data[supplied[1]]):
            return {}
        return data
    except (ValueError, TypeError, OverflowError):
        return {}


def public_frame(raw):
    """Filter before RPC, and repeat on the model side for standard external clients."""
    extra = raw.get("extra_info") or {}
    # Official Debug supplies only a synthetic language placeholder. During
    # evaluation, require the Detail Description and never combine prompt sources.
    description = extra.get("detailed_instruction")
    if "detailed_instruction" not in extra and os.getenv("EVAL_ENV_TYPE") == "debug":
        description = raw.get("instruction")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("a non-empty public instruction is required")
    src = raw["state"]
    state = {name: _array(src[name], width) for name, width in joint_widths().items()}
    for side in SIDES:
        key = side + "_ee_pose"
        if src.get(key) is not None:
            state[key] = _array(src[key], 7)
    vision = {}
    for name in CAMERAS:
        camera = raw["vision"].get(name)
        if camera is None:
            continue
        rgb = camera["color"]
        if isinstance(rgb, (bytes, bytearray)):
            # Only the official server decodes an encoded RGB image.
            image = bytes(rgb)
        else:
            image = np.asarray(rgb)
            if image.dtype != np.uint8 or not (image.ndim == 1 or
                                                (image.ndim == 3 and image.shape[-1] == 3)):
                raise ValueError("invalid public image")
            image = image.copy()
        vision[name] = {"color": image, **_camera_matrices(camera)}
    return {"extra_info": {"detailed_instruction": description}, "state": state, "vision": vision}


def checked(action):
    if not isinstance(action, dict) or action.keys() != joint_widths().keys():
        raise ValueError("one complete joint action required")
    out = {name: _array(action[name], width) for name, width in joint_widths().items()}
    if any(not 0 <= out[a + "_ee_joint_state"][0] <= 1 for a in SIDES):
        raise ValueError("invalid normalized opening")
    return out


def _build_hold_action(obs, last):
    return checked({name: (last[name] if last is not None and "_ee_joint_" in name
                            else obs["state"][name]) for name in joint_widths()})


def eval_one_episode(TASK_ENV, model_client):
    """The framework starts the episode. Retire its worker on every exit."""
    from XPolicyLab.utils.action_chunks import validate_action_chunk
    sent = pending = 0
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            frame = public_frame(TASK_ENV.get_obs())
            model_client.call(func_name="update_obs", obs=frame)
            started = time.monotonic()
            while True:
                requested = time.monotonic()
                batch = model_client.call(func_name="get_action")
                if not (isinstance(batch, list) and not batch and os.getenv("BETAHARNESS_PUBLIC_POLL", "1") == "1"):
                    break
                if time.monotonic() - requested < 45 or time.monotonic() - started >= 3000:
                    raise RuntimeError("invalid pending response")
                print("[BetaHarness] waiting for the current action", flush=True)
            if not isinstance(batch, list) or len(batch) != 1:
                raise RuntimeError("expected one atomic action")
            validate_action_chunk(batch, TASK_ENV)
            action = checked(batch[0])
            pending = 1
            ack = TASK_ENV.take_action(action)
            if isinstance(ack, (bool, np.bool_)) and not ack:
                raise RuntimeError("action rejected")
            sent += 1
            pending = 0
    finally:
        print("[BetaHarness] " + json.dumps({"returned": sent, "unconfirmed": pending}), flush=True)
        model_client.call(func_name="reset")


def eval_one_episode_batch(TASK_ENV, model_client):
    raise NotImplementedError("single environment only")
