"""The scene as you have measured it: the things a move must not bump, and the things in the hands.

The motion layer knows the robot and the table. It knows of the things on the table only what is registered
here, from your own measurements in the images::

    scene.add(name, center, size, yaw_deg=0, shape='box')
        Register a thing, or replace the one of that name. ``center`` is the middle of its volume in world metres.
        ``size`` is its full extent along its own x, its own y and the vertical; ``yaw_deg`` turns its x from the
        world x about the vertical. ``shape='cylinder'`` takes size [diameter, diameter, height].
    scene.remove(name)        the thing is gone from the table (taken away, or it was a mistake)
    scene.things()            {name: {...}} of what is registered
    scene.hold(arm, size, offset=(0, 0, 0), name=None)
        The thing now in that hand, as a box in the hand's frame: ``size`` is its full extent along (tool axis,
        jaw axis, their cross product), ``offset`` its centre from the grasp point in the same axes. With ``name``
        of a registered thing, that thing leaves the table list: it now moves with the hand.
    scene.release(arm, name=None)
        The hand has let go. Its thing is registered again where the hand is now, as the upright box that encloses
        it, under ``name`` (default: the name it was held under).
    scene.drop(arm)           forget the thing in that hand without registering it anywhere
    scene.held()              {'left': {...} or None, 'right': {...} or None}

Every action group is then checked against the list: a moving arm and the thing it holds must keep a few
millimetres from every registered thing that the group does not name in its ``touch`` list. A refused group names
the thing, the part of the arm and the point. Registered sizes are your estimates: give a thing its true outline,
a little generous, and move it in the list when it moves on the table.
"""
import json
import os
from pathlib import Path

import numpy as np

import observation_io as _obs

_FILE = Path.cwd() / "scene" / "scene.json"
_ARMS = ("left", "right")


def _load():
    try:
        data = json.loads(_FILE.read_text())
    except (OSError, ValueError):
        data = {}
    return {"obstacles": list(data.get("obstacles") or []),
            "held": {arm: (data.get("held") or {}).get(arm) for arm in _ARMS}}


def _save(data):
    _FILE.parent.mkdir(exist_ok=True)
    scratch = _FILE.with_suffix(".tmp")
    scratch.write_text(json.dumps(data))
    os.replace(scratch, _FILE)
    return data


def _triple(value, what):
    out = [float(v) for v in np.asarray(value, float).reshape(-1)]
    if len(out) != 3 or not all(np.isfinite(out)):
        raise ValueError(f"{what}: three finite numbers are required")
    return out


def _arm(arm):
    if arm not in _ARMS:
        raise ValueError("arm is 'left' or 'right'")
    return arm


def add(name, center, size, yaw_deg=0.0, shape="box"):
    """Register a thing on the table, or replace the one of that name. Returns its entry."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name: a short name is required")
    if shape not in ("box", "cylinder"):
        raise ValueError("shape is 'box' or 'cylinder'")
    size = _triple(size, "size")
    if min(size) <= 0:
        raise ValueError("size: full extents in metres, all positive")
    entry = {"name": name.strip(), "center": _triple(center, "center"), "size": size, "yaw_deg": float(yaw_deg),
             "shape": shape}
    data = _load()
    data["obstacles"] = [item for item in data["obstacles"] if item.get("name") != entry["name"]] + [entry]
    _save(data)
    return entry


def remove(name):
    """Take a thing off the list. Returns whether it was there."""
    data = _load()
    kept = [item for item in data["obstacles"] if item.get("name") != name]
    found = len(kept) != len(data["obstacles"])
    data["obstacles"] = kept
    _save(data)
    return found


def clear():
    """Forget every registered thing and both held things."""
    _save({"obstacles": [], "held": {arm: None for arm in _ARMS}})


def things():
    return {item["name"]: item for item in _load()["obstacles"]}


def held():
    return _load()["held"]


def hold(arm, size, offset=(0.0, 0.0, 0.0), name=None):
    """Declare the thing now in a hand (a box in the hand's frame). Returns its entry."""
    size = _triple(size, "size")
    if min(size) <= 0:
        raise ValueError("size: full extents in metres, all positive")
    data = _load()
    entry = {"name": None if name is None else str(name).strip(), "size": size, "offset": _triple(offset, "offset")}
    data["held"][_arm(arm)] = entry
    if entry["name"]:
        data["obstacles"] = [item for item in data["obstacles"] if item.get("name") != entry["name"]]
    _save(data)
    return entry


def drop(arm):
    """Forget the thing in a hand without registering it anywhere."""
    data = _load()
    data["held"][_arm(arm)] = None
    _save(data)


def release(arm, name=None):
    """The hand has let go: register its thing where the hand is now, as the upright box that encloses it."""
    data = _load()
    item = data["held"].get(_arm(arm))
    if item is None:
        return None
    state = _obs.state()["state"][arm]
    tool, jaw = np.asarray(state["tool_axis"], float), np.asarray(state["jaw_axis"], float)
    rotation = np.stack([tool, jaw, np.cross(tool, jaw)], axis=1)
    half = np.asarray(item["size"], float) / 2
    corners = np.array([[i, j, k] for i in (-1.0, 1.0) for j in (-1.0, 1.0) for k in (-1.0, 1.0)]) * half
    world = np.asarray(state["grasp_point"], float) + (np.asarray(item["offset"], float) + corners) @ rotation.T
    low, high = world.min(axis=0), world.max(axis=0)
    data["held"][arm] = None
    label = (name or item.get("name") or f"released by {arm}").strip()
    entry = {"name": label, "center": ((low + high) / 2).tolist(), "size": np.maximum(high - low, 0.004).tolist(),
             "yaw_deg": 0.0, "shape": "box"}
    data["obstacles"] = [other for other in data["obstacles"] if other.get("name") != label] + [entry]
    _save(data)
    return entry
