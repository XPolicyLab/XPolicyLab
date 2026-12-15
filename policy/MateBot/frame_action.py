"""Read the current frame or write a validated motion graph for the host."""

import json
import math
import os
from pathlib import Path
from runpy import run_path


SEGMENT_LIMIT = 32
PICK_LIMIT = 96
PICK_STEP_MINIMUMS = (8, 8, 8, 10)
PICK_STEP_DEFAULTS = (20, 16, 14, 24)


def validate_nodes(nodes, max_steps=SEGMENT_LIMIT):
    if not isinstance(nodes, list) or not nodes or len(nodes) > 32:
        raise ValueError("Provide 1 to 32 nodes")
    for node in nodes:
        if not isinstance(node, dict) or node.get("arm") not in {"left", "right"}:
            raise ValueError("Select the left or right arm")
        if set(node) - {"arm", "steps", "grip", "xyz", "q", "yaw", "tilt", "mode"}:
            raise ValueError("Unsupported motion field")
        if type(node.get("steps")) is not int or not 1 <= node["steps"] <= 32:
            raise ValueError("Each node needs 1 to 32 steps")
        if not {"grip", "xyz", "q"} & node.keys() or {"xyz", "q"} <= node.keys():
            raise ValueError("Provide a jaw command or a single motion representation")
        if "grip" in node and not 0 <= node["grip"] <= 1:
            raise ValueError("Grip must be between 0 and 1")
        for key, width in (("xyz", 3), ("q", 6)):
            if key in node and (len(node[key]) != width or not all(math.isfinite(v) for v in node[key])):
                raise ValueError(f"Invalid {key} vector")
        mode = node.get("mode")
        if "mode" in node and (mode not in {"line", "transit"} or "xyz" not in node):
            raise ValueError("Line and transit modes require a world-space target")
        if mode == "line" and node["steps"] < 2:
            raise ValueError("Line mode requires at least two steps")
        if not all(math.isfinite(node.get(key, 0)) for key in ("yaw", "tilt")):
            raise ValueError("Invalid wrist angle")
    if sum(node["steps"] for node in nodes) > max_steps:
        raise ValueError(f"A segment can use at most {max_steps} control steps")


def project(camera, points):
    if not isinstance(points, list) or not 1 <= len(points) <= 8:
        raise ValueError("Provide 1 to 8 pixel and world-height triples")
    intrinsics, transform = camera.get("intrinsic_matrix"), camera.get("extrinsic_matrix")
    if intrinsics is None or transform is None:
        raise ValueError("The selected camera has no calibration")
    output = []
    for u, v, height in points:
        if not all(math.isfinite(x) for x in (u, v, height)):
            raise ValueError("Projection inputs must be finite")
        if not 0 <= u < camera["width"] or not 0 <= v < camera["height"]:
            raise ValueError("Pixel lies outside the current image")
        ray = [(u - intrinsics[0][2]) / intrinsics[0][0],
               -(v - intrinsics[1][2]) / intrinsics[1][1], -1]
        direction = [sum(row[i] * ray[i] for i in range(3)) for row in transform[:3]]
        if abs(direction[2]) < 1e-7:
            raise ValueError("Camera ray is parallel to the requested world plane")
        distance = (height - transform[2][3]) / direction[2]
        if distance <= 0:
            raise ValueError("Requested plane is behind the camera")
        output.append([round(transform[i][3] + distance * direction[i], 5) for i in range(3)])
    return output


def prepare_pick(spec, obs):
    """Expand one RGB-grounded grasp while preserving its contact orientation."""
    arm = spec["arm"]
    if arm not in {"left", "right"}:
        raise ValueError("Select the left or right arm")
    goal = spec["xyz"]
    if len(goal) != 3 or not all(math.isfinite(v) for v in goal):
        raise ValueError("Provide a finite grasp center")
    clearance = spec.get("clearance_m", 0.10)
    lift = spec.get("lift_m", 0.13)
    if not 0.025 <= clearance <= 0.25 or not 0.04 <= lift <= 0.25:
        raise ValueError("Use clearance 0.025–0.25 m and lift 0.04–0.25 m")
    durations = spec.get("phase_steps", PICK_STEP_DEFAULTS)
    if len(durations) != 4 or any(type(n) is not int or not lower <= n <= SEGMENT_LIMIT
                                  for n, lower in zip(durations, PICK_STEP_MINIMUMS)):
        raise ValueError(f"Provide approach, lower, close and lift durations ≥ {PICK_STEP_MINIMUMS}")
    pose = {"arm": arm, "yaw": spec["yaw"], "tilt": spec.get("tilt", 0)}
    nodes = []
    if obs["state"][f"{arm}_ee_joint_state"][0] < 0.9:
        nodes.append({"arm": arm, "grip": 1, "steps": 8})
    nodes.extend([
        {**pose, "xyz": [*goal[:2], goal[2] + clearance], "steps": durations[0], "mode": "transit"},
        {**pose, "xyz": goal, "steps": durations[1], "mode": "line", "grip": 1},
        {"arm": arm, "grip": 0, "steps": durations[2]},
        {**pose, "xyz": [*goal[:2], goal[2] + lift], "steps": durations[3], "mode": "line", "grip": 0},
    ])
    return nodes


def run(args, root=None):
    root = Path(root if root is not None else os.environ["MATEBOT_ACTION_INPUT"])
    obs = json.loads((root / "obs.json").read_text())
    if args["op"] == "observe":
        return {key: obs[key] for key in ("step", "total_steps", "remaining_steps", "cameras", "state", "last_motion")}
    if args["op"] == "locate":
        if __package__:
            from .visual_grounding import triangulate
        else:
            triangulate = run_path(str(root / "visual_grounding.py"))["triangulate"]
        return {"step": obs["step"], **triangulate(obs["cameras"], json.loads(args["matches"]))}
    if args["op"] == "project":
        camera = obs["cameras"][args.get("camera", "cam_head")]
        return {"step": obs["step"], "xyz": project(camera, json.loads(args["points"]))}
    if args["op"] == "pick":
        nodes = prepare_pick(json.loads(args["pick"]), obs)
        max_steps = PICK_LIMIT
    elif args["op"] == "submit":
        nodes = json.loads(args["nodes"])
        max_steps = SEGMENT_LIMIT
    else:
        raise ValueError("Choose observe, project, pick, or submit")
    validate_nodes(nodes, max_steps)
    controls = sum(node["steps"] for node in nodes)
    remaining = obs.get("remaining_steps")
    if remaining is not None and controls > remaining:
        raise ValueError(f"Plan needs {controls} steps, current budget is {remaining}")
    path = root / "submitted.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"step": obs["step"], "nodes": nodes, "operation": args["op"]}, allow_nan=False))
    tmp.replace(path)
    return {"step": obs["step"], "controls": controls}


if __name__ == "__main__":
    print(json.dumps(run(json.loads(os.environ["ACTION_ARGS"]))))
