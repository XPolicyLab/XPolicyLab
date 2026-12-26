"""The five tools Claude Code uses on one episode.

``take_action`` runs a list of waypoints, each reached in a number of control steps. All of them
are completed and checked before the first one runs. A mistake in the arguments goes back to the
model and nothing moves. An error of the simulator is raised.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from XPolicyLab.utils.process_data import encode_image_bit

from .environment import Environment, State, is_arm
from .settings import Settings

INSTRUCTIONS = (
    "You control a robot in a simulator through your tools. Call get_doc first. "
    "Plan safe trajectories yourself: split "
    "long or delicate moves into intermediate take_action waypoints that keep clear of objects, "
    "and check `arrival` in each result before you assume that a motion landed. Give take_action "
    "only what changes: it holds every part you leave out, and a gripper keeps the last target you "
    "gave it, also in later calls. Note that your total thinking time for each episode is limited "
    "to 1800 seconds. Call finish when the task is done or cannot be done."
)

NARRATE = (
    " Before every tool call, write one or two short sentences: what you see in the latest images "
    "and state, and what you will do next and why."
)
"""Added to ``INSTRUCTIONS`` with the setting ``narrate``."""

SHELL = (
    " For calculations, such as rotations and frame transforms, you also have a `run_shell` tool with python3 and "
    "NumPy. Give the code in the command, with -c or as a here-document. The shell writes no files, keeps "
    "nothing between commands and has no connection to the robot."
)
"""Added to ``INSTRUCTIONS`` with the setting ``shell``."""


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
                "the robot state at the latest control step, with the steps used and remaining "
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
                "steps used and remaining, whether the episode is done and the robot state after "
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

    @property
    def ended(self) -> bool:
        return self.finish is not None or self.env.done

    def call(self, name: str, arguments: Any) -> tuple[dict[str, Any] | str, dict[str, bytes]]:
        handlers = {
            "get_doc": self.get_doc,
            "get_robot_description": self.get_robot_description,
            "get_obs": self.get_obs,
            "take_action": self.take_action,
            "finish": self.finish_turn,
        }
        if name not in handlers:
            return _error("UNKNOWN_TOOL", f"No tool {name!r}; the tools are {list(handlers)}."), {}
        arguments = {} if arguments is None else arguments
        if not isinstance(arguments, dict):
            return _error("BAD_ARGUMENTS", "Arguments must be a JSON object."), {}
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
        return self._status(), self._images(self._cameras(arguments))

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
        return data, self._images(cameras)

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
        """The step count and the state, with the instruction once it is no longer the first one."""
        status = {"steps": self.steps(), "done": self.env.done, "state": self._plain(self.env.state)}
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
