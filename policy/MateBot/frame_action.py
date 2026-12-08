"""Read the current frame or write a validated motion graph for the host."""

import json
import math
import os
from pathlib import Path


def validate_nodes(nodes):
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
        if "mode" in node and (node["mode"] != "line" or "xyz" not in node or node["steps"] < 2):
            raise ValueError("Line mode requires a world-space target and at least two steps")
        if not all(math.isfinite(node.get(key, 0)) for key in ("yaw", "tilt")):
            raise ValueError("Invalid wrist angle")
    if sum(node["steps"] for node in nodes) > 32:
        raise ValueError("A segment can use at most 32 control steps")


def run(args):
    root = Path(os.environ["MATEBOT_ACTION_INPUT"])
    obs = json.loads((root / "obs.json").read_text())
    if args["op"] == "observe":
        return {key: obs[key] for key in ("step", "cameras", "state", "last_motion")}
    if args["op"] != "submit":
        raise ValueError("Choose observe or submit")
    nodes = json.loads(args["nodes"])
    validate_nodes(nodes)
    path = root / "submitted.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"step": obs["step"], "nodes": nodes}, allow_nan=False))
    tmp.replace(path)
    return {"step": obs["step"], "controls": sum(node["steps"] for node in nodes)}


if __name__ == "__main__":
    print(json.dumps(run(json.loads(os.environ["ACTION_ARGS"]))))
