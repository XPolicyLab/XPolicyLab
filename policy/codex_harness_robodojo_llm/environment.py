"""One episode of an XPolicyLab evaluation client, as parts and fields.

The client hands ``deploy.py`` a ``TASK_ENV`` whose values are named by arm, such as
``left_ee_pose``. The tools and the model use ``{part: {field: [numbers]}}`` instead, such as
``{"left_arm": {"ee_pose": [...]}}``. ``Environment`` translates between the two, counts the
steps, and writes the document and the robot description that the model reads.

It drives the client as the loops of other policies do, with ``get_obs``, ``take_action`` and
``is_episode_end``. Besides that it reads the step limit and the configuration of the robot and
the cameras. The model gets these, but not the task's name, objects, the layout, rewards or the
success flag. For the record of the episode, the layout and the client's result folder are read
as well.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np

from XPolicyLab.utils.process_data import decode_image_bit, get_robot_state_schema

POSE = ["x", "y", "z", "qw", "qx", "qy", "qz"]

NOTES = {
    "RoboDojo": (
        "In `env`, +x points to the robot's right, +y forward and +z up. The scene stands still "
        "between control steps.\n\n"
        "Use the same field for both arms. RoboDojo uses inverse kinematics for pose targets. If a "
        "solve fails, that arm gets no new joint target. Other commands still run and the step counts.\n\n"
        "The reading of a gripper is its last target, kept within 0.2 of the measured opening. Fingers "
        "that an object stops further than that from the target read above it."
    ),
}
"""What the model has to know about a benchmark and cannot read from its observations."""

State = dict[str, dict[str, np.ndarray]]


class Environment:
    """The running episode of ``task_env``. ``case`` names its bench, task and robot."""

    def __init__(self, task_env: Any, case: Mapping[str, Any]) -> None:
        self._env, self._case = task_env, case
        self.limit = _step_limit(task_env)
        self.used = 0
        # RoboDojo takes joint or pose targets at any step, the debug client one of them only.
        fixed = getattr(task_env, "action_type", None)
        self._names: dict[str, tuple[str, str]] = {}
        # The size of each field that an action may have.
        self.action_spec: dict[str, dict[str, int]] = {}
        for action_type in ("joint", "ee"):
            schema = get_robot_state_schema(action_type, task_env.robot_action_dim_info)
            for name, size in schema.items():
                part, field = self._names[name] = _path(name)
                if fixed in (None, action_type):
                    self.action_spec.setdefault(part, {})[field] = size
        self.done = bool(task_env.is_episode_end())
        self._read()
        extra = self._observation.get("extra_info") or {}
        self.task = "\n\n".join(filter(None, (self.instruction, extra.get("detailed_instruction"))))

    def is_gripper(self, part: str) -> bool:
        """Whether ``part`` is one opening, not a hand with several joints."""
        return not is_arm(part) and self.action_spec[part]["joint_state"] == 1

    # ---- the episode -------------------------------------------------------------------------

    def step(self, action: State) -> None:
        """Run one control step with ``action``, which has one field for every part."""
        names = {path: name for name, path in self._names.items()}
        self._env.take_action({
            names[part, field]: value for part, fields in action.items() for field, value in fields.items()
        })
        self.used += 1
        self.done = bool(self._env.is_episode_end())
        self._read()

    def _read(self) -> None:
        """Take the observation of this step. RoboDojo adds a frame to its video each time."""
        self._observation = self._env.get_obs()
        values = self._observation["state"]
        self.state: State = {}
        for name, (part, field) in self._names.items():
            if name in values:
                reading = np.asarray(values[name], dtype=float).reshape(-1)
                self.state.setdefault(part, {})[field] = reading

    @property
    def instruction(self) -> str:
        return str(self._observation.get("instruction") or "").strip()

    @property
    def cameras(self) -> list[str]:
        return [name for name, camera in self._observation["vision"].items() if "color" in camera]

    def image(self, camera: str) -> np.ndarray:
        """The RGB image of ``camera`` at the latest step."""
        return np.asarray(decode_image_bit(self._observation["vision"][camera]["color"]))

    @property
    def case(self) -> dict[str, Any]:
        """Which episode this is. The layout is for the record only, the model does not get it."""
        layouts = getattr(self._env, "env_seeds", None)
        names = ("bench_name", "task_name", "env_cfg_type", "seed")
        return {**{name: self._case.get(name) for name in names},
                "layout_id": int(layouts[0]) if layouts else None}

    @property
    def save_dir(self) -> Path:
        """The client's folder for the results of this evaluation."""
        return Path(getattr(self._env, "save_dir", None) or "eval_result").resolve()

    # ---- what the model reads about it -------------------------------------------------------

    def describe_robot(self) -> dict[str, Any]:
        """The parts with their joints and links, the arms' URDFs, and what each component of a field belongs to."""
        arms = _arms(self._env)
        parts: dict[str, dict[str, Any]] = {}
        for part, fields in self.action_spec.items():
            arm = arms.get(_arm(part))
            if is_arm(part):
                entry = {"kind": "arm", "joint_dim": self.state[part]["joint_state"].size}
                if arm is not None:
                    entry.update(joint_names=list(arm.arm_joints_name), base_link=arm.base_link,
                                 ee_link=arm.ee_link_name, base_position=_floats(arm.default_root_pos),
                                 base_rotation_wxyz=_floats(arm.default_root_rot),
                                 urdf=Path(arm.urdf_path).name)
            else:
                kind = "gripper" if self.is_gripper(part) else "hand"
                entry = {"kind": kind, "control_dim": fields["joint_state"]}
                if arm is not None:
                    entry["joint_names"] = list(arm.gripper_joints_name)
            parts[part] = entry
        links = {name: camera["mount_link"].split("/", 1)[-1]
                 for name, camera in _camera_config(self._env).items() if camera.get("mount_link")}
        return {
            "name": self._case.get("env_cfg_type"),
            "embodiment": "dual_arm" if len(parts) == 4 else "single_arm",
            "is_mobile": False,
            "base_frame": "env",
            "parts": parts,
            "urdf": {Path(arm.urdf_path).name: _urdf(arm.urdf_path) for arm in arms.values()},
            "camera_links": links,
            "control_mapping": [
                _mapping(part, field, parts[part], self.action_spec[part])
                for part, fields in self.state.items() for field in fields
            ],
        }

    def document(self) -> str:
        """The task, the timing, every field and the robot, in Markdown."""
        robot = self.describe_robot()
        rate = (self._observation.get("additional_info") or {}).get("frequency")
        timing = [f"{rate:g} Hz control"] if rate else []
        rows = {row["path"]: row for row in robot["control_mapping"]}
        columns = ("shape", "unit", "frame", "names")
        sections = [
            f"# {self._case.get('bench_name')} environment",
            "Units are SI unless a field says otherwise.",
            f"Robot `{robot['name']}`. Timing: {', '.join([*timing, f'step budget {self.limit} steps'])}.",
            "## Observation",
            "`get_obs` reads the state and the cameras of the latest control step.",
            _table(("Path", "Shape", "Unit", "Frame", "Components", "Source"),
                   [(f"`state/{path}`", *(row[key] for key in columns), row["source"])
                    for path, row in rows.items()]),
            _table(("Camera", "Mount link", "Image"),
                   [(f"`{name}`", robot["camera_links"].get(name), f"RGB {list(self.image(name).shape)}")
                    for name in self.cameras]),
            "## Action",
            "Every value is an absolute target. A part with several fields takes one of them at a time.",
            _table(("Path", "Shape", "Unit", "Frame", "Components", "Bounds"),
                   [(f"`action/{path}`", *(row[key] for key in columns), row["bounds"])
                    for path, row in rows.items() if row["in_action"]]),
            "## Robot",
            _table(("Part", "Kind", "Joints in order", "Base link", "Base position in `env`", "EE link"),
                   [(f"`{name}`", *(part.get(key) for key in
                                    ("kind", "joint_names", "base_link", "base_position", "ee_link")))
                    for name, part in robot["parts"].items()]),
            robot["urdf"] and "`get_robot_description` returns the joints of the URDF, which also show where the "
            "fingers and the wrist camera sit relative to the EE link.",
            *(f"`{name}` is nominally at {_floats(camera['pos'])} m in `env`, with XYZ Euler angles "
              f"{_floats(camera['ori'])} degrees in the USD mount convention."
              for name, camera in _camera_config(self._env).items() if not camera.get("mount_link")),
            "## Conventions",
            "- A pose is `[x, y, z, qw, qx, qy, qz]` with the position in m, in `env`, the fixed origin "
            "of the scene. `ee_pose` is the pose of the EE link.\n"
            "- The opening of a gripper is 0 when closed and 1 when fully open.",
            NOTES.get(self._case.get("bench_name"), ""),
            "## Instruction",
            self.task,
        ]
        return "\n\n".join(filter(None, sections)) + "\n"


# ---- the client's names and configuration ----------------------------------------------------


def _step_limit(task_env: Any) -> int:
    """The step budget, which RoboDojo and the debug client name differently."""
    for name in ("step_lim", "episode_step_limit"):
        if hasattr(task_env, name):
            return int(getattr(task_env, name))
    raise AttributeError(f"{type(task_env).__name__} has no step limit")


def _path(name: str) -> tuple[str, str]:
    """``("left_arm", "ee_pose")`` for ``left_ee_pose``, ``("left_ee", "joint_state")`` for ``left_ee_joint_state``."""
    if name.endswith("ee_pose"):
        return name.removesuffix("ee_pose") + "arm", "ee_pose"
    return name.removesuffix("_joint_state"), "joint_state"


def is_arm(part: str) -> bool:
    """Whether ``part`` is an arm rather than a gripper or hand."""
    return part.endswith("arm")


def _arm(part: str) -> str:
    """The arm that ``part`` is, or that carries the end effector ``part``."""
    return part if is_arm(part) else part.removesuffix("ee") + "arm"


def _arms(task_env: Any) -> dict[str, Any]:
    """The policy's arms by name, without those that play an opponent. The debug client has none."""
    manager = getattr(task_env, "robot_manager", None)
    return {} if manager is None else {arm.arm_name: arm for arm in manager.robot_list if arm.type == "target"}


def _urdf(path: str) -> dict[str, Any]:
    """The joints of a URDF file: which links they connect, where, and how they move."""
    robot = ElementTree.parse(path).getroot()
    joints = []
    for node in robot.findall("joint"):
        joint = {"name": node.get("name"), "type": node.get("type"),
                 "parent": node.find("parent").get("link"), "child": node.find("child").get("link")}
        # What a file leaves out has these values by the URDF specification.
        origin, axis, limit = (getattr(node.find(tag), "attrib", {}) for tag in ("origin", "axis", "limit"))
        joint["origin_xyz"] = _floats(origin.get("xyz", "0 0 0").split())
        joint["origin_rpy"] = _floats(origin.get("rpy", "0 0 0").split())
        if joint["type"] != "fixed":
            joint["axis"] = _floats(axis.get("xyz", "1 0 0").split())
        if limit:
            joint["limit"] = _floats((limit.get("lower", 0), limit.get("upper", 0)))
        joints.append(joint)
    return {"units": "m, rad", "joints": joints}


def _camera_config(task_env: Any) -> dict[str, Mapping[str, Any]]:
    config = getattr(task_env, "camera_config", None) or {}
    return {name: item["camera"] for name, item in config.items() if isinstance(item, Mapping) and "camera" in item}


def _mapping(part: str, field: str, entry: Mapping[str, Any], action: Mapping[str, int]) -> dict[str, Any]:
    """One field: its unit and frame, and the joints or the link that its components belong to."""
    row = {"path": f"{part}/{field}", "in_state": True, "in_action": field in action, "frame": None, "bounds": None}
    joints = entry.get("joint_names")
    if field == "ee_pose":
        return {**row, "shape": [7], "names": POSE, "link": entry.get("ee_link"), "frame": "env",
                "unit": "m", "source": "measured"}
    if entry["kind"] == "gripper":
        return {**row, "shape": [1], "names": ["opening"], "joints": joints, "unit": "normalized",
                "bounds": [0, 1], "source": "commanded"}
    source = "measured" if entry["kind"] == "arm" else "commanded"
    size = entry.get("joint_dim") or entry["control_dim"]
    names = joints or [f"joint{index}" for index in range(1, size + 1)]  # the debug client names none
    return {**row, "shape": [size], "names": names, "joints": joints, "unit": "rad", "source": source}


# ---- formatting ------------------------------------------------------------------------------


def _floats(values: Iterable[Any]) -> list[float]:
    return [float(value) for value in values]


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """A Markdown table whose empty cells read ``-``."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(_cell, line)) + " |" for line in lines)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(map(_cell, value)) + "]"
    return f"{value:g}" if isinstance(value, float) else str(value)
