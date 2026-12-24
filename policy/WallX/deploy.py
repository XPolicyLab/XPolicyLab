"""Wall-X evaluation loop: batched chunked requests with unified client-held keyframe memory.

The checkpoint predicts a 32-step action chunk and the simulator replays 16 of
those steps before the next request (``replan_steps``). Every simulator step is
recorded locally in ``KFMemClientState``. At ``t=0`` the client sends the full
ring ``[0]`` and receives the server's dynamic ``ring_plan``, ``stm_frames``,
and ``mem_boxes``; on all subsequent steps ``t > 0`` the client sends
``ring_sparse: True`` with only the ring frames the server reads. Zero
``task_id`` branching occurs anywhere in the client or server.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import yaml

from .memory_client import KFMemClientState

#: Camera names RoboDojo environments use for the head camera, in priority order.
FACE_CAMERAS = ("cam_head", "cam_high", "head_camera", "camera_front", "face_view")
_IMAGE_KEYS = ("color", "rgb", "image", "image_rgb")

#: The checkpoint emits this many steps; only the first ``REPLAN_STEPS`` are used.
ACTION_CHUNK = 32
REPLAN_STEPS = 16

#: Action keys Wall-X emits (dual arm, EE pose, native RoboDojo layout).
_EE_ACTION_KEYS = {
    "left_ee_pose": 7,
    "right_ee_pose": 7,
    "left_ee_joint_state": 1,
    "right_ee_joint_state": 1,
}


class _FrameCounter:
    """Fallback frame index for environments that do not report ``sim_frame``."""

    def __init__(self):
        self.value = -1

    def next(self, obs):
        frame = obs.get("sim_frame")
        if not isinstance(frame, bool) and isinstance(frame, (int, np.integer)) and int(frame) >= 0:
            self.value = int(frame)
        else:
            self.value += 1
        return self.value


def _face_image(obs):
    """Head-camera pixels for the client-held frame ring.

    The policy server decodes ``vision`` before the model sees it, but the ring
    travels inside ``kfmem_client_state_v1``, which the server never decodes, so
    an encoded color (JPEG / raw bytes) is decoded here with XPolicyLab's own
    decoder (imported lazily so lightweight clients without ``h5py`` still work).
    Plain arrays pass through untouched.
    """
    vision = obs.get("vision") or {}
    for name in FACE_CAMERAS:
        entry = vision.get(name)
        if entry is None:
            continue
        image = None
        if isinstance(entry, Mapping):
            for key in _IMAGE_KEYS:
                if entry.get(key) is not None:
                    image = entry[key]
                    break
        else:
            image = entry
        if image is None:
            continue
        if (
            isinstance(image, np.ndarray)
            and image.dtype == np.uint8
            and image.ndim == 3
        ):
            return image[..., :3] if image.shape[2] == 4 else image
        from XPolicyLab.utils.process_data import decode_image_bit

        decoded = decode_image_bit(image)
        if isinstance(decoded, np.ndarray) and decoded.ndim == 3 and decoded.shape[2] == 4:
            return decoded[..., :3]
        return decoded
    raise ValueError(
        "observation has no head camera; expected one of " + ", ".join(FACE_CAMERAS)
    )


_ARM_STATE_KEYS = (
    "left_ee_pose",
    "left_ee_joint_state",
    "right_ee_pose",
    "right_ee_joint_state",
)


def _to_numpy(val, dtype):
    if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
        val = val.detach().cpu()
        if str(getattr(val, "dtype", "")) == "torch.bfloat16":
            val = val.float()
        val = val.numpy()
    return np.asarray(val, dtype=dtype).copy()


def _arm_state(obs):
    """Extract lightweight proprioception state for optional state-history ring."""
    raw = obs.get("state", obs) if isinstance(obs, Mapping) else None
    if not isinstance(raw, Mapping):
        return None
    dtype = (
        np.float64
        if os.environ.get("WALLX_POSE_FP64", "").strip().lower() in ("1", "true", "yes", "on")
        else np.float32
    )
    out = {}
    for k in _ARM_STATE_KEYS:
        if k not in raw or raw[k] is None:
            return None
        out[k] = _to_numpy(raw[k], dtype=dtype)
    return out


def _validate_chunk(result, horizon):
    if not isinstance(result, dict):
        raise ValueError("infer must return a mapping")
    actions = result.get("actions")
    if not isinstance(actions, (list, tuple)) or len(actions) != horizon:
        raise ValueError(
            f"infer must return the full {horizon}-step action chunk, "
            f"got {None if actions is None else len(actions)}"
        )
    for step_idx, action in enumerate(actions):
        if not isinstance(action, Mapping) or set(action) != set(_EE_ACTION_KEYS):
            raise ValueError(
                f"action step {step_idx} has unexpected keys: "
                f"{sorted(action) if isinstance(action, Mapping) else type(action).__name__}"
            )
        for name, dim in _EE_ACTION_KEYS.items():
            array = np.asarray(action[name])
            if array.shape != (dim,) or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
                raise ValueError(f"action step {step_idx} has invalid entry: {name}")
    state = result.get("kfmem_state")
    if not isinstance(state, dict):
        raise ValueError("infer must return the updated kfmem_state")
    return list(actions), state


def _episode_prefix():
    return f"xpl-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _validate_horizon_settings(chunk, replan):
    if chunk <= 0 or replan <= 0:
        raise ValueError(
            f"action_chunk_length ({chunk}) and replan_steps ({replan}) must be positive"
        )
    if replan > chunk:
        raise ValueError(f"replan_steps {replan} exceeds action_chunk_length {chunk}")


def eval_one_episode(TASK_ENV, model_client):
    """Run one episode against the Wall-X server."""
    context_key = _episode_prefix()
    capacity = _optional_setting(model_client, "capacity")
    state = KFMemClientState(context_key, capacity=capacity)
    state.reset(model_client.call(func_name="reset"))

    frames = _FrameCounter()
    chunk = _setting(model_client, "action_chunk_length", ACTION_CHUNK)
    replan = _setting(model_client, "replan_steps", REPLAN_STEPS)
    _validate_horizon_settings(chunk, replan)

    actions = []
    since_request = replan  # force a request on the first step
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        frame = frames.next(obs)
        state.record_frame(frame, _face_image(obs), state=_arm_state(obs))

        if since_request >= replan:
            observation = {
                **obs,
                "sim_frame": frame,
                "kfmem_client_state_v1": state.request_state(frame),
                "kfmem_history": state.history(frame),
            }
            result = model_client.call(func_name="infer", obs=observation)
            actions, exported = _validate_chunk(result, chunk)
            state.accept_result(exported)
            since_request = 0

        if not actions:  # pragma: no cover - guarded by _validate_chunk
            raise RuntimeError("action queue drained before the next request")
        TASK_ENV.take_action(actions.pop(0))
        since_request += 1

    model_client.call(func_name="reset")


def _optional_setting(model_client, name):
    """Optional integer setting from model_client override or deploy.yml (None if unset)."""
    value = getattr(model_client, name, None)
    if value is None:
        value = _deploy_config().get(name)
    return None if value is None else int(value)


def _setting(model_client, name, default):
    """Chunk/replan length from this policy's deploy.yml (or explicit override)."""
    value = _optional_setting(model_client, name)
    return default if value is None else value


def _deploy_config():
    path = Path(__file__).resolve().with_name("deploy.yml")
    try:
        with path.open() as handle:
            return yaml.safe_load(handle) or {}
    except OSError:
        return {}


def eval_one_episode_batch(TASK_ENV, model_client):
    """Run one episode in each of the simulator's environments.

    Every environment keeps its own ``KFMemClientState`` and action queue. All
    environments due for a new chunk go to the server in one ``infer_batch``
    call; environments that finish early drop out cleanly.
    """
    base_key = _episode_prefix()
    chunk = _setting(model_client, "action_chunk_length", ACTION_CHUNK)
    replan = _setting(model_client, "replan_steps", REPLAN_STEPS)
    _validate_horizon_settings(chunk, replan)
    capacity = _optional_setting(model_client, "capacity")
    init_state = model_client.call(func_name="reset")

    envs = {}
    for env_idx in TASK_ENV.get_running_env_idx_list():
        context_key = f"{base_key}-e{env_idx}"
        state = KFMemClientState(context_key, capacity=capacity)
        state.reset(init_state)
        envs[env_idx] = {
            "key": context_key,
            "state": state,
            "frames": _FrameCounter(),
            "actions": [],
            "since_request": replan,  # force a request on the first step
        }

    while not TASK_ENV.is_episode_end():
        running = [e for e in TASK_ENV.get_running_env_idx_list() if e in envs]
        if not running:
            break
        due, requests = [], []
        for env_idx, obs in zip(running, TASK_ENV.get_obs_batch(running)):
            env = envs[env_idx]
            frame = env["frames"].next(obs)
            env["state"].record_frame(frame, _face_image(obs), state=_arm_state(obs))
            if env["since_request"] < replan:
                continue
            due.append(env_idx)
            requests.append(
                {
                    **obs,
                    "sim_frame": frame,
                    "kfmem_client_state_v1": env["state"].request_state(frame),
                    "kfmem_history": env["state"].history(frame),
                }
            )

        if requests:
            results = model_client.call(func_name="infer_batch", obs=requests)
            if not isinstance(results, list) or len(results) != len(requests):
                raise ValueError("infer_batch must return one result per observation")
            for env_idx, result in zip(due, results):
                actions, exported = _validate_chunk(result, chunk)
                envs[env_idx]["state"].accept_result(exported)
                envs[env_idx]["actions"] = actions
                envs[env_idx]["since_request"] = 0

        step_actions = []
        for env_idx in running:
            if not envs[env_idx]["actions"]:  # pragma: no cover - guarded by _validate_chunk
                raise RuntimeError(f"env {env_idx}: action queue drained")
            step_actions.append(envs[env_idx]["actions"].pop(0))
        TASK_ENV.take_action_batch(step_actions, running)
        for env_idx in running:
            envs[env_idx]["since_request"] += 1

    model_client.call(func_name="reset")
