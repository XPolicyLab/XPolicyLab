"""The tools Claude Code uses on one episode.

``take_action`` runs a list of waypoints, each reached in a number of control steps. All of them
are completed and checked before the first one runs. A mistake in the arguments goes back to the
model and nothing moves. An error of the simulator is raised.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from XPolicyLab.utils.process_data import encode_image_bit

from .environment import Environment, State, is_arm
from .settings import Settings
from .shell import excess, keep_observation, read_inside

INSTRUCTIONS = (
    "You control a simulated robot through your tools. Call get_doc first. Plan safe trajectories "
    "yourself: split long or delicate moves into intermediate take_action waypoints that stay clear of "
    "objects, and check `arrival` in each result before assuming a move reached its target. Pass "
    "take_action only what changes. It holds any part you omit, and a gripper keeps its last target "
    "across later calls. Your thinking time for this episode is limited to {time_limit_s:g} seconds. "
    "Results from get_obs and take_action report it in `agent_time_s`. When it runs out, you can no "
    "longer act and the robot holds still. Call finish when the task is complete or cannot be completed."
)
"""What the model is told first. ``str.format`` fills in the setting ``time_limit_s``."""

NARRATE = (
    " Before every tool call, write one or two short sentences: what you see in the latest images "
    "and state, and what you will do next and why."
)
"""Added to ``INSTRUCTIONS`` with the setting ``narrate``."""

SHELL = (
    " For calculations such as rotations and frame transforms, you also have a `run_shell` tool with python3. It "
    "includes the standard library, NumPy, SciPy, OpenCV (cv2), Pillow, scikit-image, scikit-learn, Shapely, "
    "Matplotlib, and transforms3d. Do not rely on any other packages; none can be installed. Running commands "
    "uses the same time budget and at most {cpus} CPUs. Commands start in your own working directory. Files "
    "you write there, such as scripts and images, persist until the episode ends, up to {folder_mb:g} MB. Use "
    "paths relative to this directory. Its read-only images/ subdirectory holds the latest image received from "
    "each camera, such as images/cam_head.jpg, and the latest robot state in images/state.json. That file "
    "includes the state's control step, its time in seconds, and each image's control step, which may be "
    "earlier. {history} Use view_image to inspect an image from your working directory, such as an enlarged "
    "section of a camera image. Paths shown next to images in tool results cannot be opened. Use "
    "images/ instead. The shell has no connection to the robot. Results from `run_shell` and "
    "view_image also include `agent_time_s`."
)
"""Added to ``INSTRUCTIONS`` with the setting ``shell``. ``str.format`` fills in the settings
``shell_folder_mb`` and ``shell_cpus`` and one of the next two."""

HISTORY = (
    "Earlier images and states you received in this episode are also stored in images/ by control step, such as "
    "images/step0120_cam_head.jpg and images/step0120_state.json."
)
LATEST = (
    "Each new image overwrites the previous one from that camera, so copy any image you want to compare later."
)

MAX_PIXELS = 50_000_000
"""Of a picture that ``view_image`` opens. A small file can hold a picture that would fill the memory."""


class BadArguments(ValueError):
    """The model's arguments cannot be used."""


def tool_specs(cameras: Sequence[str], settings: Settings) -> list[dict[str, Any]]:
    """MCP tool definitions with the limits of ``settings``."""
    empty = {"type": "object", "properties": {}, "additionalProperties": False}
    observe = {
        "type": "object",
        "properties": {
            "cameras": {"type": "array", "items": {"type": "string", "enum": list(cameras)}}
        },
        "additionalProperties": False,
    }
    waypoint = {
        "type": "object",
        "properties": {
            "action": {
                "type": "object",
                # Some APIs drop the content of an object whose schema does not say what it holds.
                "additionalProperties": {
                    "type": "object",
                    "additionalProperties": {"type": "array", "items": {"type": "number"}},
                },
                "description": "{part: {field: [numbers]}} with fields of get_doc's Action section",
            },
            "steps": {
                "type": "integer",
                "minimum": 1,
                "maximum": settings.max_steps_per_call,
                "description": (
                    "Number of control steps over which to interpolate evenly to the waypoint; more "
                    "steps mean slower motion."
                ),
            },
        },
        "required": ["action", "steps"],
        "additionalProperties": False,
    }
    view = {
        "name": "view_image",
        "description": (
            "Display a JPEG or PNG image from your shell working directory, such as one you cropped, enlarged, or "
            "drew on. Does not advance the simulation."
        ),
        "inputSchema": {
            "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
            "additionalProperties": False,
        },
    }
    return [
        {
            "name": "get_doc",
            "description": (
                "Return the environment document: the task, the control rate and step budget, "
                "every state, camera and action field with its shape, unit and frame, and the "
                "robot's parts. Call this first."
            ),
            "inputSchema": empty,
        },
        {
            "name": "get_robot_description",
            "description": (
                "Return the robot description: name, base frame, parts with their joints and "
                "links, camera mount links, and the joint or link each state and action "
                "component belongs to. `urdf` holds the joints of each arm's URDF, with the gripper "
                "and the wrist camera: the links they connect, the origin in the parent link, the "
                "axis and the limits. It also holds the fingertips, each in the frame of its finger's link. "
                "`calibration` holds the intrinsics and extrinsics of the cameras."
            ),
            "inputSchema": empty,
        },
        {
            "name": "get_obs",
            "description": (
                "Return RGB images from the chosen cameras (all cameras if none are named), each "
                "after a line with its camera's name, and "
                "the robot state at the latest control step, with the steps and the time used and remaining "
                "and whether the episode is done. Does not advance the simulation."
            ),
            "inputSchema": observe,
        },
        {
            "name": "take_action",
            "description": (
                "Execute one or more waypoints in a single call. Each waypoint takes `action`, "
                "containing only the fields to change in the {part: {field: [numbers]}} format from "
                "get_doc's Action section (one of a part's control fields, such as joint_state or "
                "ee_pose), and `steps`, the number of control steps to reach the waypoint. This tool "
                "divides each move evenly across `steps` and sends one target per control step, so "
                "more steps mean slower motion. With ee_pose, position moves in a straight line and "
                "orientation turns along the shortest arc. With joint_state, each joint moves evenly. "
                "Grippers open and close evenly over `steps` as well. Each arm move starts from where "
                "the arm is at that moment; each gripper move starts from the last target it was "
                "sent. If `steps` is too small for the distance, the arm cannot keep up and falls "
                "short of the target, which `arrival` in the result shows. You can omit any part, and "
                "this tool holds it at its target from the previous waypoint. In the first waypoint "
                "of a call, a gripper or hand keeps the last target sent in an earlier call, so a "
                "closed gripper keeps squeezing until you open it, and an arm holds its current "
                "reading. An omitted arm follows the control field given to the other arm; if it has "
                "no target in that field, it holds its reading at that moment. So "
                '{"action": {}, "steps": 1} holds the robot still for one step. One call takes '
                f"at most {settings.max_waypoints} waypoints and {settings.max_steps_per_call} "
                "steps; every step counts toward the step budget. Returns the steps executed, the "
                "steps and the time used and remaining, whether the episode is done and the robot state after "
                "the last step as get_obs reads it. `arrival` compares that state with what you "
                "asked for: how far each arm you moved ended from the last target you gave it, "
                "and the target of each gripper or hand next to its reading. A large error means "
                "that the arm is still moving, is blocked or cannot reach the target, which some "
                "environments skip without an error. A gripper that stays above its target is "
                "stopped by something, normally the object it holds. Equal values do not mean that "
                "it is empty, because a thin object may not show in the reading. "
                "When the episode ends before every waypoint has run its steps, the result also "
                "holds an error naming the one that was cut short. Give "
                "`get_obs` the arguments of the get_obs tool, such as {} for every camera, to also "
                "receive its images after the last step."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "waypoints": {
                        "type": "array",
                        "items": waypoint,
                        "minItems": 1,
                        "maxItems": settings.max_waypoints,
                    },
                    "get_obs": observe,
                },
                "required": ["waypoints"],
                "additionalProperties": False,
            },
        },
        {
            "name": "finish",
            "description": (
                "End your turn when the task is done or cannot be done. The robot then holds "
                "still for the steps that are left, and the episode is scored."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["done", "give_up"]},
                    "summary": {"type": "string"},
                },
                "required": ["status", "summary"],
                "additionalProperties": False,
            },
        },
        *([view] if settings.shell else []),
    ]


class RobotTools:
    """The tools of one episode, run on the calling thread."""

    def __init__(self, env: Environment, settings: Settings) -> None:
        self.env, self.settings = env, settings
        self.specs = tool_specs(env.cameras, settings)
        self.finish: dict[str, str] | None = None
        self._instruction = env.instruction
        # The last targets that ran for grippers and hands, which later calls keep. A reading
        # cannot stand in for them: sent as a target, it releases the grip on an object.
        self._ee_targets: State = {}
        # The last targets that the model gave the arms in the current call.
        self._arm_targets: State = {}
        # The model's own folder, once there is one. See shell.py.
        self.scratch: Path | None = None
        # The control step of the last image of each camera.
        self._image_steps: dict[str, int] = {}
        # How much of time_limit_s the model had used at the current call.
        self._used_s = 0.0

    @property
    def ended(self) -> bool:
        return self.finish is not None or self.env.done

    def call(self, name: str, arguments: Any, used_s: float = 0.0) -> tuple[dict[str, Any] | str, dict[str, bytes]]:
        """Run one call. ``used_s`` is how much of ``time_limit_s`` the model has used, which it is told."""
        self._used_s = used_s
        handlers = {
            "get_doc": self.get_doc,
            "get_robot_description": self.get_robot_description,
            "get_obs": self.get_obs,
            "take_action": self.take_action,
            "finish": self.finish_turn,
            **({"view_image": self.view_image} if self.settings.shell else {}),
        }
        if name not in handlers:
            return _error("UNKNOWN_TOOL", f"No tool {name!r}; the tools are {list(handlers)}."), {}
        arguments = {} if arguments is None else arguments
        if not isinstance(arguments, dict):
            return _error("BAD_ARGUMENTS", "Arguments must be a JSON object."), {}
        if self.scratch is not None and name != "finish" and (problem := excess(self.scratch, self.settings)):
            return _error("FOLDER_FULL", problem), {}
        try:
            return handlers[name](arguments)
        except BadArguments as problem:
            return _error("BAD_ARGUMENTS", str(problem)), {}

    # ---- tools -------------------------------------------------------------------------------

    def get_doc(self, arguments: dict) -> tuple[str, dict[str, bytes]]:
        _only(arguments, (), "get_doc")
        return self.env.document(), {}

    def get_robot_description(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        _only(arguments, (), "get_robot_description")
        return self._plain(self.env.describe_robot()), {}

    def get_obs(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        return self._keep(self._status(), self._images(self._cameras(arguments)))

    def take_action(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        _only(arguments, ("waypoints", "get_obs"), "take_action")
        request = arguments.get("get_obs")
        if request is not None and not isinstance(request, dict):
            raise BadArguments('get_obs must be an object such as {} or {"cameras": [...]}.')
        cameras = [] if request is None else self._cameras(request)
        waypoints = self._waypoints(arguments.get("waypoints"))
        held = start = {**self.env.state, **self._ee_targets}
        for where, given, _ in waypoints:  # find mistakes before anything moves
            held = self._complete(where, given, held)
        before, self._arm_targets = self.env.used, {}
        cut_short = self._run(waypoints, start)
        data = {**cut_short, "executed_steps": self.env.used - before, **self._status(),
                "arrival": self._plain(self._arrival())}
        return self._keep(data, self._images(cameras))

    def view_image(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        _only(arguments, ("path",), "view_image")
        path = arguments.get("path")
        if not isinstance(path, str) or not path:
            raise BadArguments("path must name a picture file in your folder.")
        try:
            content = read_inside(self.scratch, path)
        except (OSError, ValueError) as error:
            raise BadArguments(f"Cannot open {path!r} in your folder: {error}") from error
        width, height = _picture_size(content)
        if width * height > MAX_PIXELS:
            raise BadArguments(f"{path!r} has {width} x {height} pixels, and at most {MAX_PIXELS} can be shown.")
        # decode_image_bit is for the images of XPolicyLab's data. It would swap the colors of a picture that the
        # model saved, which lacks the marker of encode_image_bit.
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR) if width * height else None
        if image is None:
            raise BadArguments(f"{path!r} is not a JPEG or PNG picture that can be shown.")
        height, width = image.shape[:2]
        scale = min(1.0, self.settings.view_image_pixels / max(height, width))
        if scale < 1:
            size = max(round(width * scale), 1), max(round(height * scale), 1)
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        shown = encode_image_bit(np.ascontiguousarray(image[..., ::-1]), self.settings.jpeg_quality)
        data = {
            "width": width,
            "height": height,
            "shown_at_scale": round(scale, 3),
            "agent_time_s": self.settings.agent_time(self._used_s),
        }
        return data, {"view": shown}

    def finish_turn(self, arguments: dict) -> tuple[dict[str, Any], dict[str, bytes]]:
        _only(arguments, ("status", "summary"), "finish")
        status, summary = arguments.get("status"), arguments.get("summary")
        if status not in ("done", "give_up") or not isinstance(summary, str):
            raise BadArguments("finish needs status ('done' or 'give_up') and a summary string.")
        self.finish = {"status": status, "summary": summary}
        return {"accepted": True}, {}

    # ---- after the turn ----------------------------------------------------------------------

    def hold_to_end(self) -> None:
        """Hold the robot still for the steps that are left, as ``take_action`` does with ``{}``."""
        action = self._complete("hold", {}, {**self.env.state, **self._ee_targets})
        while not self.env.done:
            self.env.step(action)

    # ---- waypoints ---------------------------------------------------------------------------

    def _waypoints(self, waypoints: Any) -> list[tuple[str, dict[str, Any], int]]:
        """Each waypoint's name in error messages, the action as given and its steps."""
        limits = self.settings
        if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= limits.max_waypoints:
            raise BadArguments(f"waypoints must be a list of 1 to {limits.max_waypoints} waypoints.")
        given = []
        for index, waypoint in enumerate(waypoints):
            where = f"waypoints[{index}]"
            if not isinstance(waypoint, dict):
                raise BadArguments(f"{where} must be an object with action and steps.")
            _only(waypoint, ("action", "steps"), where)
            action, steps = waypoint.get("action"), waypoint.get("steps")
            if not isinstance(action, dict):
                raise BadArguments(f"{where}.action must be an object; {{}} holds every part.")
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                raise BadArguments(f"{where}.steps must be a positive integer.")
            given.append((where, action, steps))
        total = sum(steps for _, _, steps in given)
        if total > limits.max_steps_per_call:
            raise BadArguments(
                f"The waypoints take {total} steps; one call runs at most {limits.max_steps_per_call}."
            )
        return given

    def _complete(self, where: str, given: Mapping[str, Any], held: State) -> State:
        """The checked action of one waypoint, with one field for every part.

        The parts that ``given`` leaves out stay at ``held``, the targets of the waypoint before.
        An arm without a target there in the field that the other arm uses stays at its latest
        reading in that field.
        """
        checked = {part: self._checked(where, part, fields) for part, fields in given.items()}
        used = {field for part, fields in checked.items() if is_arm(part) for field in fields}
        if len(used) > 1:
            raise BadArguments(f"{where}.action: both arms need the same field, got {sorted(used)}.")
        action: State = {}
        for part, spec in self.env.action_spec.items():
            if part in checked:
                action[part] = checked[part]
                continue
            targets = held[part]
            fields = used if used and is_arm(part) else [name for name in spec if name in targets]
            field = next(iter(fields))
            action[part] = {field: targets[field] if field in targets else self.env.state[part][field]}
        return action

    def _checked(self, where: str, part: str, fields: Any) -> dict[str, np.ndarray]:
        """The one field that a waypoint gives ``part``, as an array."""
        spec = self.env.action_spec
        if part not in spec:
            raise BadArguments(f"{where}.action has no part {part!r}; the parts are {list(spec)}.")
        path = f"{where}.action.{part}"
        if not isinstance(fields, dict) or len(fields) != 1 or not fields.keys() <= spec[part].keys():
            raise BadArguments(
                f"{path} must be {{field: [numbers]}} with one field of {list(spec[part])}; "
                "leave the part out to hold it."
            )
        (field, values), size = *fields.items(), spec[part][next(iter(fields))]
        path = f"{path}.{field}"
        numbers = isinstance(values, list) and all(
            isinstance(value, (int, float)) and not isinstance(value, bool) for value in values
        )
        if not numbers or len(values) != size:
            raise BadArguments(f"{path} must be a list of {size} numbers.")
        try:
            target = np.asarray(values, dtype=float)
        except OverflowError:  # an integer with hundreds of digits
            target = np.array([np.inf])
        if not np.isfinite(target).all():
            raise BadArguments(f"{path} must hold finite numbers.")
        if field == "ee_pose":
            # Rounding leaves quaternions off unit length.
            norm = np.linalg.norm(target[3:])
            if not 1e-6 <= norm < np.inf:
                raise BadArguments(f"{path} has no usable rotation: {values[3:]}.")
            target[3:] /= norm
        elif self.env.is_gripper(part) and not 0 <= target[0] <= 1:
            # RoboDojo would clip it, and the result would show a target that was never set.
            raise BadArguments(f"{path} must lie between 0 and 1, got {values}.")
        return {field: target}

    def _run(self, waypoints: list[tuple[str, dict[str, Any], int]], held: State) -> dict[str, Any]:
        """Run the waypoints in order until the episode ends. ``held`` completes the first one.

        RoboDojo moves to a target at full speed within a step or a few. So each step gets a target
        of its own, evenly spaced on the way to the waypoint.

        Returns the error entry of a waypoint that was cut short, or ``{}``.
        """
        for index, (where, given, steps) in enumerate(waypoints, 1):
            before, held = held, self._complete(where, given, held)
            action = held
            # An arm starts from its reading, because it may not have reached its last target. A
            # gripper starts from its last target, because its reading may be the object it holds.
            start = {part: self.env.state[part] if is_arm(part) else before[part] for part in given}
            ran = 0
            while ran < steps and not self.env.done:
                ran += 1
                moving = {part: _on_the_way(start[part], action[part], ran / steps) for part in given}
                self.env.step({**action, **moving})
            for part, target in action.items():
                if not is_arm(part):
                    self._ee_targets[part] = target
                elif part in given:  # what the harness filled in is no request
                    self._arm_targets[part] = target
            unsent = len(waypoints) - index
            if self.env.done and (ran < steps or unsent):
                return _error(
                    "WAYPOINT_CUT_SHORT",
                    f"{where} ran {ran} of its {steps} steps: the episode ended. "
                    f"Later waypoints not sent: {unsent}.",
                )
        return {}

    def _arrival(self) -> dict[str, Any]:
        """How the reading of each part compares with its target."""
        arrival: dict[str, Any] = {}
        for part, targets in {**self._arm_targets, **self._ee_targets}.items():
            for field, target in targets.items():
                reading = self.env.state[part][field]
                if not is_arm(part):
                    entry: dict[str, Any] = {"target": target, "reading": reading}
                elif field == "ee_pose":
                    position, rotation = _pose_error(reading, target)
                    entry = {"position_error_mm": position, "rotation_error_deg": rotation}
                else:
                    entry = {"largest_error": np.max(np.abs(reading - target)), "unit": "rad"}
                arrival[part] = {field: entry}
        return arrival

    # ---- results -----------------------------------------------------------------------------

    def steps(self) -> dict[str, int]:
        """Steps used, the step budget and the steps remaining."""
        used, limit = self.env.used, self.env.limit
        return {"used": used, "limit": limit, "remaining": limit - used}

    def _status(self) -> dict[str, Any]:
        """The steps, the time and the state, with the instruction once it is no longer the first one."""
        status = {
            "steps": self.steps(),
            "agent_time_s": self.settings.agent_time(self._used_s),
            "done": self.env.done,
            "state": self._plain(self.env.state),
        }
        if self.env.instruction != self._instruction:
            status["instruction"] = self.env.instruction
        return status

    def _cameras(self, arguments: Mapping[str, Any]) -> list[str]:
        """The cameras that get_obs arguments name, every camera by default."""
        _only(arguments, ("cameras",), "get_obs")
        cameras = arguments.get("cameras")
        if cameras is None:
            cameras = []
        if not isinstance(cameras, list) or any(camera not in self.env.cameras for camera in cameras):
            raise BadArguments(f"cameras must be a list drawn from {self.env.cameras}.")
        return cameras or self.env.cameras

    def _keep(self, data: dict[str, Any], images: dict[str, bytes]) -> tuple[dict[str, Any], dict[str, bytes]]:
        """What this call returns. With the shell it also goes into the model's folder."""
        if self.scratch is not None:
            step, rate = self.env.used, self.env.rate
            self._image_steps.update(dict.fromkeys(images, step))
            seen = {"step": step, "time_s": round(step / rate, 3) if rate else None,
                    "image_steps": self._image_steps, "state": data["state"]}
            keep_observation(self.scratch, images, seen, self.settings.shell_image_history)
        return data, images

    def _images(self, cameras: list[str]) -> dict[str, bytes]:
        quality = self.settings.jpeg_quality
        return {camera: encode_image_bit(self.env.image(camera), quality) for camera in cameras}

    def _plain(self, value: Any) -> Any:
        return _plain(value, self.settings.decimals)


# ---- helpers ---------------------------------------------------------------------------------


def _plain(value: Any, digits: int) -> Any:
    """JSON values with floats rounded to ``digits`` decimal places."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item, digits) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), digits)
    if isinstance(value, (list, tuple)):
        return [_plain(item, digits) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) + 0.0  # + 0.0 turns -0.0 into 0.0
    return value


def _picture_size(content: bytes) -> tuple[int, int]:
    """Width and height as the header of a PNG or JPEG file gives them, ``(0, 0)`` for anything else."""
    if content.startswith(b"\x89PNG\r\n\x1a\n") and len(content) >= 24:
        return struct.unpack(">II", content[16:24])
    at = 2 if content.startswith(b"\xff\xd8") else len(content)
    while at + 9 <= len(content) and content[at] == 0xFF:
        marker = content[at + 1]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # a frame header
            height, width = struct.unpack(">HH", content[at + 5 : at + 9])
            return width, height
        # Any number of 0xFF bytes can stand before a marker. After it comes the length of its segment.
        at += 1 if marker == 0xFF else 2 + int.from_bytes(content[at + 2 : at + 4], "big")
    return 0, 0


def _pose_error(reading: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """The distance in mm and the angle in degrees between two ``[x, y, z, qw, qx, qy, qz]`` poses."""
    first, second = (pose[3:] / np.linalg.norm(pose[3:]) for pose in (reading, target))
    # q and -q are the same rotation. This form stays exact for small angles.
    chord = min(np.linalg.norm(first - second), np.linalg.norm(first + second))
    distance = float(np.linalg.norm(reading[:3] - target[:3]))
    return distance * 1000, float(np.degrees(4 * np.arcsin(min(chord / 2, 1.0))))


def _on_the_way(
    start: Mapping[str, np.ndarray], target: Mapping[str, np.ndarray], share: float
) -> dict[str, np.ndarray]:
    """The target of one part after ``share`` of the way. A rotation takes the shortest arc."""
    if share == 1:
        return dict(target)
    way = {}
    for field, end in target.items():
        way[field] = start[field] + share * (end - start[field])
        if field == "ee_pose":
            first, last = start[field][3:] / np.linalg.norm(start[field][3:]), end[3:]
            if first @ last < 0:  # the same rotation with the other sign
                last = -last
            angle = np.arccos(min(first @ last, 1.0))
            if angle > 1e-6:
                last = (np.sin((1 - share) * angle) * first + np.sin(share * angle) * last) / np.sin(angle)
            way[field][3:] = last
    return way


def _only(arguments: Mapping[str, Any], allowed: tuple[str, ...], name: str) -> None:
    unknown = sorted(set(arguments) - set(allowed))
    if unknown:
        raise BadArguments(f"{name} does not take {unknown}; it takes {list(allowed)}.")


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}
