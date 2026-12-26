# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/harness/observations.py and harness/model_context.py.
# Changes: staging copies only the published JPEGs and observation.json (no .rgb.npy); the workspace path the
# planner sees is relative to its work directory; calibration provenance stays visible to the planner.
"""Stage exact observation files into the workspace and build the planner's compact view of them."""

from __future__ import annotations

import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path

from ..base.io_utils import read_json

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
POSE_FIELDS = ("grasp_point", "tool_axis", "jaw_axis", "gripper_pose_points", "flange_point", "fingertip_center",
               "distal_pad_bbox_center", "home_grasp_point", "home_tool_axis", "home_jaw_axis")


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_observation(root: Path, work: Path, req: dict):
    """Copy one published observation into ``work/observations/<id>/`` after checking every file's hash."""
    source = Path(root) / "observations" / req["observation_id"]
    m = read_json(source / "manifest.json")
    if not m or any(m.get(k) != req[k] for k in ("run_id", "request_id", "observation_id", "kind")):
        raise RuntimeError("Observation manifest attribution mismatch")
    target = Path(work) / "observations" / req["observation_id"]
    target.mkdir(parents=True, exist_ok=True)
    for item in m["files"].values():
        name = item["name"]
        if Path(name).name != name or digest(source / name) != item["sha256"]:
            raise RuntimeError("Observation source integrity mismatch: " + name)
        shutil.copy2(source / name, target / name)
        if digest(target / name) != item["sha256"]:
            raise RuntimeError("Observation workspace copy integrity mismatch: " + name)
    shutil.copy2(source / "manifest.json", target / "manifest.json")
    return source, m, read_json(target / "observation.json")


def _pose_display(value):
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, list):
        return [_pose_display(item) for item in value]
    return value


def model_observation(observation: dict, observation_id: str, checking: bool = False) -> dict:
    """The observation as the planner reads it: pose vectors rounded to 5 decimals, bookkeeping dropped."""
    visible = deepcopy(observation)
    visible.pop("calibration", None)  # loaded by geom from observation.json at full precision
    visible.pop("run_id", None)
    visible.pop("capture_unix_s", None)
    visible.pop("task_description", None)  # shown once, under its own heading of the round context
    for arm in ("left", "right"):
        state = visible.get("state", {}).get(arm, {})
        for key in POSE_FIELDS:
            if key in state:
                state[key] = _pose_display(state[key])
        state.pop("flange_point", None)
        state.pop("distal_pad_bbox_center", None)
    if not checking:
        visible["workspace"] = {"state_file": f"observations/{observation_id}/observation.json"}
    return visible


def model_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str)
