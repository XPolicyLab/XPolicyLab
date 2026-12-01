# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/runtime/remote_observation.py.
# Changes: missing camera matrices are computed on the policy side (innerloop.base.calibration) instead of
# refusing the observation; matrices the evaluator supplies win and are checked against the policy-side ones;
# the evaluator's step count and limit (added by robodojo/policy/deploy.py) are kept; the policy-side matrices
# come from the platform's camera model (innerloop.base.body), whose camera names are the ones read; the arms read are
# the platform's (a one-arm platform sends one arm's state); the evaluator's official task description
# (extra_info.detailed_instruction) is kept as a string, nothing else of extra_info is.
"""Allowlisted standard observations: RGB, robot state, the instruction, the official task description and camera
calibration. Every other field of an observation is dropped here."""

from __future__ import annotations

import copy

import numpy as np

from . import body as robot_body
from . import calibration as calib
from .protocol import ARMS

CAMERAS = calib.CAMERAS
#: Key of deploy.py's status block in ``additional_info``.
STATUS_KEY = "innerloop"


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _check_matrix(camera, key, value, shape):
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError("Invalid camera calibration: " + camera + "." + key)
    if key == "intrinsic_matrix" and abs(np.linalg.det(value)) < 1e-9:
        raise ValueError("Singular camera intrinsics")
    if key == "extrinsic_matrix":
        t = value
        if (not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-4)
                or np.linalg.det(t[:3, :3]) < 0.99):
            raise ValueError("Extrinsics must be a camera-to-world rigid transform")


def clean_observation(obs, dims, cameras=None, arms=None):
    """The policy's view of one evaluator observation; raises ValueError on malformed input.

    ``cameras`` is the platform's camera model and ``arms`` its arms (default: those of the body this process drives,
    innerloop.base.body); ``dims`` gives each arm's joint and gripper sizes in the order of ``arms``."""
    cameras = cameras or robot_body.active().cameras
    arms = tuple(arms or getattr(robot_body.active(), "arms", ARMS))
    state, vision = {}, {}
    for i, arm in enumerate(arms):
        for key, size in [(f"{arm}_arm_joint_state", dims["arm_dim"][i]), (f"{arm}_ee_joint_state", dims["ee_dim"][i]),
                          (f"{arm}_ee_pose", 7)]:
            value = array(obs["state"][key]).astype(float).reshape(-1)
            if value.size != size or not np.isfinite(value).all():
                raise ValueError("Invalid robot observation: " + key)
            state[key] = value.copy()
        if not 0 <= state[f"{arm}_ee_joint_state"][0] <= 1:
            raise ValueError("Gripper command must be normalized to [0,1]")
        reading_key = f"{arm}_gripper_reading"
        if reading_key in obs["state"]:  # a platform that measures its fingers (RoboVoLo); RoboDojo sends none
            reading = array(obs["state"][reading_key]).astype(float).reshape(-1)
            if reading.size != 1 or not np.isfinite(reading).all() or not 0 <= reading[0] <= 1:
                raise ValueError("Invalid robot observation: " + reading_key)
            state[reading_key] = reading.copy()
        if abs(np.linalg.norm(state[f"{arm}_ee_pose"][3:]) - 1) > 0.01:
            raise ValueError("Invalid end-effector quaternion")
    names = tuple(getattr(cameras, "names", CAMERAS))
    shapes = {}
    for camera in names:
        rgb = array(obs["vision"][camera]["color"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected decoded uint8 RGB: " + camera)
        shapes[camera] = rgb.shape
    policy_side = calib.policy_calibration(state, shapes, cameras)
    supplied = {}
    for camera in names:
        source = obs["vision"][camera]
        dest = {"color": array(source["color"]).copy()}
        for key, aliases, shape in [("intrinsic_matrix", ("intrinsic_matrix",), (3, 3)),
                                    ("extrinsic_matrix", ("extrinsic_matrix", "extrinsics_matrix"), (4, 4))]:
            values = [array(source[k]).astype(float) for k in aliases if k in source]
            for value in values:
                _check_matrix(camera, key, value, shape)
            if any(not np.allclose(values[0], v, atol=1e-8) for v in values[1:]):
                raise ValueError("Conflicting camera calibration aliases")
            if values:
                dest[key] = values[0].copy()
                supplied.setdefault(camera, {})[key] = values[0].copy()
            else:
                dest[key] = policy_side[camera][key].copy()
        vision[camera] = dest
    full = {c: v for c, v in supplied.items() if len(v) == 2}
    check = calib.reprojection_disagreement(full, policy_side) if full else {}
    frequency = float(obs.get("additional_info", {}).get("frequency", 25))
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Invalid control frequency")
    instruction = obs.get("instruction", obs.get("instructions", ""))
    if not isinstance(instruction, (str, list)) or (isinstance(instruction, list) and any(not isinstance(x, str) for x in instruction)):
        raise ValueError("Invalid instruction")
    extra = obs.get("extra_info")
    detailed = extra.get("detailed_instruction") if isinstance(extra, dict) else None
    status = obs.get("additional_info", {}).get(STATUS_KEY) or {}
    info = {"frequency": frequency}
    for key in ("step", "step_limit"):
        try:
            if status.get(key) is not None:
                info[key] = int(status[key])
        except (TypeError, ValueError):
            pass
    return {"state": state, "vision": vision, "instruction": copy.deepcopy(instruction),
            "detailed_instruction": detailed if isinstance(detailed, str) else "", "additional_info": info,
            "calibration_source": {c: ("observation" if c in full else "policy") for c in names},
            "calibration_check_px": check}
