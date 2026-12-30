"""RoboDojo robot API for code policies.

Motion and grasping primitives are implemented in ``hosts/robodojo_tools.py`` using the
ARX-X5 URDF kinematics (``hosts/robodojo_kinematics.py``) and RoboDojo's joint-action
interface. Perception primitives use calibrated camera projections and SAM 3 segmentation.
No task-success flag is exposed during an episode: ``State`` has no ``terminated`` field
and no result carries a task-success flag.

The docstrings in this module are the model-facing documentation: the prompt
is generated from them (see :mod:`galbot_rua.runtime.prompt`), so keep them accurate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from ._robot import RobotBase
from .robots import RobotAdapter

#: ``move_to`` has arrived when the grasp point is this close (metres) ...
MOVE_TOL_M = 0.01
#: ... and the gripper is turned less than this from the asked orientation (degrees).
MOVE_TOL_DEG = 5.0
#: The grasp point, between the finger pads, on the pointing axis: metres from the
#: end-effector link (RoboDojo's ``gripper_bias``).
TCP_OFFSET = 0.145
#: Native actions one ``home`` can execute before it returns.
HOME_MAX_ACTIONS = 25
#: ``home`` stops once every joint is this close to its starting angle (radians).
HOME_TOL_RAD = 0.01


# ---------------------------------------------------------------------------
# Result types (returned to the policy; all fields are plain Python values)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmState:
    """One arm at a recorded step.

    tcp_pos: the grasp point [x, y, z] in the world frame, metres: the middle of
        the finger pads, 0.145 m out along the pointing direction from the
        end-effector link.  ``move_to`` drives this point.
    pitch / yaw / roll: the gripper's orientation, degrees (see the class
        docstring): ``pitch`` 0 points level and 90 straight down, ``yaw`` is
        the heading of the pointing direction on the table (0 away from the
        robot, +90 towards the robot's left), ``roll`` the turn of the fingers
        about the pointing direction (0 as at the start).  Pointing straight
        down, ``yaw`` alone says how the fingers lie and ``roll`` reads 0.
    eef_pos: position of the end-effector link (the wrist flange), metres.
    eef_quat: end-effector orientation as a unit quaternion [w, x, y, z].
    gripper: measured gripper opening, normalised: 1.0 = open, 0.0 = closed;
        from the public ARX-X5 URDF prismatic stroke (2 x 0.044 m), the
        nominal jaw span is approximately 0.088 x this reading in metres.
        (Gripper COMMANDS use the opposite sign convention: see ``set_gripper``.)
    joints: the six arm joint angles, radians (the last turns the fingers about
        the pointing direction).
    """

    tcp_pos: tuple[float, float, float]
    pitch: float
    yaw: float
    roll: float
    eef_pos: tuple[float, float, float]
    eef_quat: tuple[float, float, float, float]
    gripper: float
    joints: tuple[float, ...]


@dataclass(frozen=True)
class State:
    """Snapshot of both arms at one recorded step.

    step: index of the recorded step (0 = initial scene).  A new step is
        recorded after every motion call.
    task: the task instruction given by the benchmark (authoritative).
    left / right: the two arms (``state.arm("left")`` picks one by name).
    truncated: the episode has ended; no
        further motion is possible.
    """

    step: int
    task: str
    left: ArmState
    right: ArmState
    truncated: bool

    def arm(self, name: str) -> ArmState:
        if name == "left":
            return self.left
        if name == "right":
            return self.right
        raise ValueError("arm must be 'left' or 'right'")


@dataclass(frozen=True)
class Move:
    """Outcome of ``move_to``.

    target_xyz: the requested grasp-point position.
    start_xyz / final_xyz: where the grasp point was before and after.
    dist_to_target_m: distance from ``final_xyz`` to ``target_xyz``.
    orientation_error_deg: how far the final orientation is from the one asked
        (the angles passed, the others as they were).
    pitch / yaw / roll: the orientation the gripper ended with, degrees.
    reached: within 0.01 m and 5 degrees of the target.
    path: ``"line"`` (the grasp point moved along a straight line),
        ``"joint"`` (the joints swung straight to the solution) or None
        (nothing moved).
    ik_error: why nothing moved (the pose is out of reach, or every way there
        goes through the table), or None.  An out-of-reach target names the
        nearby poses that ARE reachable (a less steep pitch here, or this
        orientation higher or lower).
    note: set when the exact pose was out of reach but one within 2 cm and
        8 degrees was not: the arm went there instead (``dist_to_target_m``
        and ``orientation_error_deg`` say how far off it is).
    blocked: the arm stopped short of a planned pose it could reach: something
        is in the way, or a held object is pushing against something.
    steps_used: native actions consumed.
    truncated: the episode has ended.
    """

    arm: str
    target_xyz: tuple[float, float, float]
    start_xyz: tuple[float, float, float]
    final_xyz: tuple[float, float, float]
    dist_to_target_m: float
    orientation_error_deg: float
    pitch: float
    yaw: float
    roll: float
    reached: bool
    path: str | None
    ik_error: str | None
    note: str | None
    blocked: bool
    steps_used: int
    truncated: bool
    peak_speed_mps: float = 0.0
    stopped_early: bool = False
    dropped: bool = False
    dropped_at_xyz: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Home:
    """Outcome of ``home``.

    arm: ``"left"``, ``"right"`` or ``"both"``, as requested.
    reached: every joint of the returned arm(s) ended within 0.01 rad of the
        angle it had when the episode started.
    max_joint_error_rad: the largest difference that remains.
    steps_used: native actions consumed.
    truncated: the episode has ended.
    """

    arm: str
    reached: bool
    max_joint_error_rad: float
    steps_used: int
    truncated: bool


@dataclass(frozen=True)
class Gripper:
    """Outcome of ``set_gripper``.

    commanded: ``"closed"`` or ``"open"``.
    opening: the opening once the fingers stopped (1.0 = open, 0.0 = closed on
        nothing).
    holding: after a close, the fingers stopped apart (an opening above 0.01,
        about 3 mm): something is between them.  It does not say what: check
        that the intended object moves with the arm.
    width_m: after a close, the width of what is held, across the fingers
        (0.0 when nothing is), else None.
    steps_used: native actions consumed.
    step: native actions executed so far (None if unavailable).
    truncated: the episode has ended.
    """

    arm: str
    commanded: str
    opening: float
    holding: bool
    width_m: float | None
    steps_used: int
    step: int | None
    truncated: bool
    note: str | None = None


@dataclass(frozen=True)
class Pick:
    """Outcome of a closed-loop pick primitive.

    success: the grasp HEURISTIC fired for some arm: it descended at least
        0.06 m, then rose at least 0.04 m with its gripper below 0.55.  It is
        provisional and errs both ways: it says nothing about which object is
        held, and it stays False for an arm that grasped without first going
        down 0.06 m.  Read ``left`` / ``right`` and confirm from the wrist camera.
    instruction: the text the policy received.
    chunks_used: policy chunks executed (each up to 50 native actions; a chunk
        is cut short the moment the heuristic fires).
    left / right: what each arm did, as a dict of end-effector heights (metres)
        and measured gripper openings (1.0 = open, 0.0 = closed):
        ``start_eef_z``, ``min_eef_z`` (the lowest point reached),
        ``peak_eef_z`` (the highest point after that), ``peak_lift_m`` (peak -
        min), ``start_gripper``, ``final_gripper``.  The policy drives BOTH
        arms and picks the arm itself; inspect both.
    monitored_arm: the ``arm`` argument, echoed.
    budget_exhausted: the native-action budget ran out during the pick.
    truncated: same condition, as recorded in the state after the call.
    """

    success: bool
    instruction: str
    chunks_used: int
    left: dict[str, float]
    right: dict[str, float]
    monitored_arm: str
    budget_exhausted: bool
    truncated: bool


@dataclass(frozen=True)
class Segment:
    """Outcome of ``segment``.

    found: SAM3 produced a mask scoring at least ``min_score``.
    centroid: (row, col) of the mask centroid (mean of the mask pixels, floored),
        or None.  Pass exactly this pixel, with the same camera, to
        ``back_project``.
    area_px: number of mask pixels (0 when not found).
    score: SAM3 confidence in [0, 1], None when not found.
    box: mask bounding box as reported by SAM3, or None.
    """

    found: bool
    centroid: tuple[int, int] | None
    area_px: int
    score: float | None
    box: Any
    camera: str


@dataclass(frozen=True)
class WorldPoint:
    """Outcome of ``back_project``: the surface point seen at one pixel.

    xyz: world [x, y, z], metres.  It is a visible SURFACE point (the top of
        an object as the camera sees it), not the object's centre.
    depth_m: distance of that point along the camera's optical axis.
    """

    pixel: tuple[int, int]
    xyz: tuple[float, float, float]
    depth_m: float
    camera: str


@dataclass(frozen=True)
class ObjectPose:
    """Outcome of ``locate``: an object measured from its mask and the depth image.

    found: SAM3 produced a mask scoring at least ``min_score``.
    center_xyz: [x, y, z] of the middle of the smallest rectangle around the
        object's footprint, at half its height above the table, metres.  A
        handle, a spout or a tail is part of the footprint and moves the
        middle away from the body's.  None when no 3D measurement was
        possible (see ``note``).
    top_z: height of the object's top surface (the highest points seen).
    height_m: ``top_z`` above the arm-base mounting plane (z = 0.765 m).
    length_m / width_m: the long and the short side of the smallest rectangle
        around the footprint.
    long_axis_deg: direction of the long side on the table, degrees from +x
        (-90 .. 90); of a square, one of its sides.
    grasp_yaw: the ``yaw`` for ``move_to(..., pitch=90, yaw=grasp_yaw)``:
        pointing straight down, the fingers then close across the short side
        (a cube's: across two faces).
    score: SAM3 confidence.
    centroid: (row, col) of the mask in the image, as ``Segment.centroid``.
    area_px: mask pixels.
    camera: the camera measured from.
    note: why there is no 3D measurement (a flat object, no depth), else None.

    Only visible surface points are measured; occluded back faces or regions
    hidden by other objects or the robot's own gripper are not extrapolated,
    so a partial view can yield a smaller footprint than the full object.  A
    held object is usually not found from the head camera.
    """

    found: bool
    center_xyz: tuple[float, float, float] | None
    top_z: float | None
    height_m: float | None
    length_m: float | None
    width_m: float | None
    long_axis_deg: float | None
    grasp_yaw: float | None
    score: float | None
    centroid: tuple[int, int] | None
    area_px: int
    camera: str
    note: str | None


STATEFUL_TOOLS = frozenset({"move_pose", "move_both_pose", "grip", "home"})


def _floats(value: Any, n: int, name: str) -> tuple[float, ...]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be {n} numbers, got {value!r}") from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be {n} finite numbers, got {value!r}")
    return vals


def _tuple3(value: Any) -> tuple[float, float, float]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        vals = ()
    if len(vals) != 3:
        return (math.nan, math.nan, math.nan)
    return vals  # type: ignore[return-value]


def _unit_direction(value: Sequence[float], name: str) -> tuple[float, float, float]:
    """Normalize a world-space direction, defaulting to vertical for a zero vector."""
    x, y, z = _floats(value, 3, name)
    length = math.hypot(x, y, z)
    if length <= 1e-6:
        return (0.0, 0.0, 1.0)
    return x / length, y / length, z / length


def _arm(name: Any) -> str:
    if name not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {name!r}")
    return str(name)


def _camera(name: Any, cameras: tuple[str, ...]) -> str:
    if name not in cameras:
        raise ValueError(f"camera must be one of {cameras}, got {name!r}")
    return str(name)


def _command(value: Any, *, allow_keep: bool) -> int:
    """A gripper command: 1 closes, -1 opens, 0 keeps (``move_to`` only)."""
    allowed = (-1, 0, 1) if allow_keep else (-1, 1)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if number not in allowed:
        words = "1 (close), -1 (open) or 0 (keep)" if allow_keep else "1 (close) or -1 (open)"
        raise ValueError(f"gripper must be {words}, got {value!r}")
    return int(number)


def _scalar(value: Any, default: float = 0.0) -> float:
    """First element of a possibly nested one-value sequence (``[0.97]``, a numpy array)."""
    for _ in range(4):
        if value is None or isinstance(value, (int, float)):
            break
        try:
            value = next(iter(value))
        except (TypeError, StopIteration):
            break
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sequence(value: Any) -> tuple[float, ...]:
    """A list or numpy array as a tuple of floats; ``()`` when it is neither."""
    if value is None:
        return ()
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return ()


def _rotation(quat: Sequence[float]) -> list[list[float]]:
    """[w, x, y, z] to a 3x3 rotation (rows)."""
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def gripper_angles(quat: Sequence[float]) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees of an end-effector quaternion [w, x, y, z].

    The end-effector link's x axis is the pointing direction and its y axis the
    line the fingers close along; the orientation is ``Rz(90 + yaw) Ry(pitch)
    Rx(roll)`` (the starting pose is 0, 0, 0: pointing away from the robot,
    level, fingers side by side).  Within a degree of straight down, yaw and
    roll turn about the same axis: yaw carries their difference, roll reads 0.
    """
    r = _rotation(quat)
    point = (r[0][0], r[1][0], r[2][0])
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -point[2]))))
    if math.hypot(point[0], point[1]) < math.sin(math.radians(1.0)):  # within 1 degree
        jaw = (r[0][1], r[1][1])
        return pitch, _wrap(math.degrees(math.atan2(-jaw[1], -jaw[0]))), 0.0
    yaw = math.degrees(math.atan2(point[1], point[0])) - 90.0
    a, p = math.radians(90.0 + yaw), math.radians(pitch)
    ca, sa, cp, sp = math.cos(a), math.sin(a), math.cos(p), math.sin(p)
    base = [[ca * cp, -sa, ca * sp], [sa * cp, ca, sa * sp], [-sp, 0.0, cp]]  # Rz(a) Ry(p)
    # rest = base^T r is a rotation about x by roll: read it off its (2,1) and (1,1) entries
    r21 = sum(base[k][2] * r[k][1] for k in range(3))
    r11 = sum(base[k][1] * r[k][1] for k in range(3))
    return pitch, _wrap(yaw), _wrap(math.degrees(math.atan2(r21, r11)))


def _arm_state(raw: dict[str, Any], name: str) -> ArmState:
    pose = _sequence(raw.get(f"{name}_ee_pose"))
    if len(pose) != 7:
        pose = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    r = _rotation(pose[3:])
    tcp = tuple(pose[i] + r[i][0] * TCP_OFFSET for i in range(3))
    pitch, yaw, roll = gripper_angles(pose[3:])
    return ArmState(
        tcp_pos=tcp,  # type: ignore[arg-type]
        pitch=round(pitch, 2),
        yaw=round(yaw, 2),
        roll=round(roll, 2),
        eef_pos=pose[:3],  # type: ignore[arg-type]
        eef_quat=pose[3:],  # type: ignore[arg-type]
        gripper=_scalar(raw.get(f"{name}_ee_joint_state")),
        joints=_sequence(raw.get(f"{name}_arm_joint_state")),
    )


def _angle(value: Any, name: str) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number of degrees or None, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


_PICK_ARM_KEYS = (
    "start_eef_z",
    "min_eef_z",
    "peak_eef_z",
    "peak_lift_m",
    "start_gripper",
    "final_gripper",
)


def _pick_arm(raw: Any) -> dict[str, float]:
    raw = raw if isinstance(raw, dict) else {}
    return {key: float(raw.get(key, math.nan)) for key in _PICK_ARM_KEYS}


# ---------------------------------------------------------------------------
# The robot
# ---------------------------------------------------------------------------


class RobodojoRobot(RobotBase):
    """The RoboDojo dual-arm station: two 6-DoF ARX-X5 arms with parallel grippers at a table.

    World frame: x runs across the table (the LEFT arm is at negative x and
    appears on the LEFT of the head image), y points away from the robot
    towards the far edge of the table, z is up; metres.  Orientations are unit
    quaternions ordered [w, x, y, z].  The arms are ``"left"`` and ``"right"``
    (``robo.LEFT`` / ``robo.RIGHT``); a motion call names one arm and holds
    the other where it is.

    ``move_to`` drives an arm's GRASP POINT, the middle of the finger pads
    (``state().left.tcp_pos``), to a world position, with an orientation given
    in degrees: ``pitch`` is how far the gripper points below the horizontal
    (0 level, 90 straight down), ``yaw`` the heading of the pointing direction
    on the table (0 away from the robot, +90 towards the robot's left, -90
    towards its right) and ``roll`` the turn of the fingers about the pointing
    direction (0: side by side, as at the start).  Pointing straight down, the
    fingers close along the line at ``yaw`` degrees from +x (counter-clockwise
    seen from above): ``locate``'s ``grasp_yaw`` is that line across an
    object's narrow side.  The arm bases are mounted at x = -0.30 and +0.30,
    y = -0.45, z = 0.765 (defining the workspace base plane z = 0.765).

    Two gripper conventions, do not mix them up.  COMMANDS are signed:
    ``robo.CLOSE`` (1) closes, ``robo.OPEN`` (-1) opens, ``robo.KEEP`` (0)
    leaves the gripper as it is.  MEASUREMENTS (``state().left.gripper``,
    ``Gripper.opening``) are openings: 1.0 = open, 0.0 = closed on nothing.

    Motion calls block until the primitive finishes and return a typed result.
    After the environment ends the episode, further motion is unavailable.

    Perception is camera based: a fixed head camera (``cam_head``, the whole
    table) and one wrist camera per arm (``cam_left_wrist``,
    ``cam_right_wrist``), 640x480 each.  ``locate`` finds an object by a text
    prompt and measures it in 3D (centre, top, footprint, heading);
    ``segment`` / ``back_project`` give a mask centroid and the world point at
    one pixel.  Object poses are never given.
    """

    ARMS: tuple[str, str] = ("left", "right")
    LEFT: str = "left"
    RIGHT: str = "right"
    CLOSE: int = 1
    OPEN: int = -1
    KEEP: int = 0

    #: Rendered as the result-type section of the API reference (not a constant).
    RESULT_TYPES: ClassVar[tuple[type, ...]] = (
        State,
        ArmState,
        Move,
        Gripper,
        Home,
        ObjectPose,
        Segment,
        WorldPoint,
    )
    NAME: ClassVar[str] = "robodojo"
    #: No success flag while the episode runs and no recorded world maps.
    ABSENT_MEMBERS: ClassVar[frozenset[str]] = frozenset({"done", "world_map"})
    CAMERAS: ClassVar[tuple[str, ...]] = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        ("cam_head", "high"): "cam_head.png",
        ("cam_left_wrist", "high"): "cam_left_wrist.png",
        ("cam_right_wrist", "high"): "cam_right_wrist.png",
    }
    WORLD_MAP_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {}
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = (
        "cam_head.png",
        "cam_left_wrist.png",
        "cam_right_wrist.png",
    )
    STATEFUL_TOOLS: ClassVar[frozenset[str]] = STATEFUL_TOOLS
    VLA_PRIMITIVES: ClassVar[tuple[str, ...]] = ()
    VLA_REFERENCE_EDITS: ClassVar[tuple[tuple[str, str], ...]] = ()
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (
        "success",
        "reached",
        "dist_to_target_m",
        "orientation_error_deg",
        "final_xyz",
        "path",
        "blocked",
        "steps_used",
        "max_joint_error_rad",
        "holding",
        "opening",
        "width_m",
        "chunks_used",
        "ik_error",
        "found",
        "score",
        "centroid_rc",
        "center_xyz",
        "top_z",
        "grasp_yaw",
        "world_xyz",
        "truncated",
        "step",
    )

    # -- observation --------------------------------------------------------

    @property
    def task(self) -> str:
        """The task instruction the benchmark generated for this layout (authoritative).

        Read it before planning.
        """
        return super().task

    @property
    def done(self) -> bool:
        """Absent (not in the API reference): there is no success flag to read.

        It raises instead of returning False, which a ``while not robo.done``
        loop carried over from another robot would spin on until the budget
        is gone.  ``AttributeError`` also makes ``hasattr(robo, "done")`` false.
        """
        raise AttributeError(
            "RoboDojo reports no task success while the episode runs: there is no robo.done; "
            "judge progress from the images and the robot state"
        )

    def _reported_success(self) -> bool:
        return False

    def state(self, step: int = -1) -> State:
        """Read the recorded state of both arms.

        Args:
            step: recorded step to read; ``-1`` is the latest, ``0`` the
                initial scene.  A new step is recorded after every motion call.
        Returns:
            State with ``left`` / ``right`` end-effector poses, measured
            gripper openings and joint angles, and the ``truncated`` flag.
        """
        return super().state(step)

    def image(self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1) -> Any:
        """Load a recorded camera image as a ``numpy`` uint8 array (480, 640, 3), RGB.

        Args:
            camera: ``"cam_head"`` (fixed view of the whole table: identify
                objects, destinations and the global layout),
                ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (on the gripper:
                what that arm is about to grasp or is holding).
            resolution: there is one resolution per camera, ``"high"``.  Pixel
                coordinates are (row, col) with row 0 at the top and col 0 at
                the left.
            step: recorded step, ``-1`` = latest.  ``segment`` and
                ``back_project`` always read the CURRENT observation, which is
                the latest recorded step.
        """
        try:
            return super().image(camera, resolution=resolution, step=step)
        except RuntimeError as exc:
            if "robot gateway refused or failed" in str(exc):
                raise ValueError(
                    f"recorded snapshot step={step!r} out of range for {camera!r}; "
                    "note step is a recorded snapshot index (e.g. 0, -2, -1), not native_step"
                ) from None
            raise

    def world_map(
        self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1
    ) -> Any:
        """Absent (not in the API reference): no per-pixel world maps are recorded."""
        raise ValueError(
            "RoboDojo records no world maps; use back_project(row, col, camera) per pixel"
        )

    def camera_meta(self, camera: str = "cam_head", *, step: int = -1) -> dict[str, Any]:
        """Return the calibration of one camera at a recorded step as a dict.

        Keys: ``shape`` (image shape), ``intrinsic_matrix`` (3x3),
        ``extrinsic_matrix`` (4x4 camera-to-world; the camera looks down its
        own -z axis with +y up) and ``has_depth``.  The wrist cameras move
        with their arm.
        """
        camera = _camera(camera, self.CAMERAS)
        payload = self._readonly(self.STATE_TOOL, {"step": int(step)})
        cameras = (payload.get("state") or {}).get("cameras") or {}
        return dict(cameras.get(camera) or {})

    def show(self, camera: str = "cam_head") -> None:
        """Attach the current image of ``camera`` to the feedback of this turn.

        Images are not returned automatically; call ``show("cam_head")``,
        ``show("cam_left_wrist")`` or ``show("cam_right_wrist")`` when *you*
        (the author) need to look at the scene before writing the next turn.
        Costs tokens: look only when a decision depends on it.
        """
        super().show(camera)

    def artifact(self, name: str, *, step: int = -1) -> bytes:
        """Return the raw bytes of a recorded artifact (advanced).

        Names are ``cam_head.png``, ``cam_left_wrist.png`` and
        ``cam_right_wrist.png``.
        """
        return super().artifact(name, step=step)

    # -- perception ---------------------------------------------------------

    def segment(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> Segment:
        """Segment an object in the current image of ``camera`` by a text prompt (SAM3).

        Args:
            text_prompt: what to find, e.g. ``"the green bottle"``.  Name one
                object by its visible properties.
            camera: ``"cam_head"`` (default), ``"cam_left_wrist"`` or
                ``"cam_right_wrist"``.
            min_score: masks scoring below this are reported as not found.
        Returns:
            Segment; when ``found``, pass ``centroid`` (row, col) to
            ``back_project`` with the same camera to get a world point.  The
            mask is the best match for the text, not a guarantee of identity:
            check where it is against the image.
        Raises:
            ToolError: the camera image or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("segment", kwargs)
        if not p.get("found"):
            return Segment(False, None, 0, None, None, str(p.get("camera", camera)))
        centroid = p.get("centroid_rc") or ()
        moments = p.get("mask_moments") or ()
        return Segment(
            found=True,
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(moments[0]) if moments else 0,
            score=float(p["score"]) if p.get("score") is not None else None,
            box=p.get("box_px"),
            camera=str(p.get("camera", camera)),
        )

    def back_project(self, row: int, col: int, camera: str = "cam_head") -> WorldPoint:
        """Return the world point seen at one pixel of the current image of ``camera``.

        Args:
            row / col: pixel, row 0 at the top, col 0 at the left (images are
                480 rows x 640 cols).
            camera: the camera the pixel was read from (default ``"cam_head"``).
        Returns:
            WorldPoint; ``xyz`` is where the camera ray meets the first
            surface.  A pixel on an object's edge or a thin part can land on
            the table or the background behind it: prefer ``Segment.centroid``.
        Raises:
            ToolError: pixel out of range, no valid depth there, or the
            camera calibration is missing.
        """
        camera = _camera(camera, self.CAMERAS)
        kwargs: dict[str, Any] = {"row": int(row), "col": int(col), "camera": camera}
        p = self._readonly("back_project", kwargs)
        pixel = p.get("pixel") or (int(row), int(col))
        return WorldPoint(
            pixel=(int(pixel[0]), int(pixel[1])),
            xyz=_tuple3(p.get("world_xyz")),
            depth_m=float(p.get("depth_m", math.nan)),
            camera=str(p.get("camera", camera)),
        )

    def locate(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> ObjectPose:
        """Find an object by a text prompt and measure it in 3D.

        SAM3 segments the current image of ``camera`` (as ``segment``); every
        pixel of the mask is then projected into the world through the depth
        image, and the points above the table give the object's centre, top,
        footprint and heading.  Nothing moves.

        Args:
            text_prompt: one object by its visible properties, e.g. ``"the
                small red cube on the left"``.
            camera: ``"cam_head"`` (default; the whole table),
                ``"cam_left_wrist"`` or ``"cam_right_wrist"`` (close up, from
                the gripper: re-measure before a precise grasp).
            min_score: masks scoring below this are reported as not found.
        Returns:
            ObjectPose.  For a top grasp: ``move_to([x, y, top_z + 0.08],
            pitch=90, yaw=grasp_yaw)`` above it, then down to the height to
            hold it at.  The mask is the best match for the text, not proof of
            identity: check it against the image.
        Raises:
            ToolError: the camera image or the SAM3 service is unavailable.
        """
        camera = _camera(camera, self.CAMERAS)
        prompt = str(text_prompt)
        if not prompt.strip():
            raise ValueError("text_prompt must not be empty")
        kwargs: dict[str, Any] = {
            "text_prompt": prompt,
            "camera": camera,
            "min_score": float(min_score),
        }
        p = self._readonly("locate", kwargs)
        centroid = p.get("centroid_rc") or ()

        def num(key: str) -> float | None:
            return float(p[key]) if p.get(key) is not None else None

        center = p.get("center_xyz")
        return ObjectPose(
            found=bool(p.get("found")),
            center_xyz=_tuple3(center) if center is not None else None,
            top_z=num("top_z"),
            height_m=num("height_m"),
            length_m=num("length_m"),
            width_m=num("width_m"),
            long_axis_deg=num("long_axis_deg"),
            grasp_yaw=num("grasp_yaw"),
            score=num("score"),
            centroid=(int(centroid[0]), int(centroid[1])) if len(centroid) == 2 else None,
            area_px=int(p.get("area_px") or 0),
            camera=str(p.get("camera", camera)),
            note=str(p["geometry_error"]) if p.get("geometry_error") else None,
        )

    # -- motion -------------------------------------------------------------

    def move_to(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        gripper: int = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
        speed: float = 1.0,
        stop_on_contact: bool = True,
    ) -> Move:
        """Move one arm's grasp point to a world position, with an orientation.

        The grasp point is the middle of the finger pads (``tcp_pos``).  The
        library solves the arm's inverse kinematics for the full pose and,
        with ``path="auto"``, moves the grasp point along a straight line to
        it, about 2.5 cm or 8 degrees per native action; when the line leaves
        the arm's reach it swings the joints straight to the solution instead.
        Nothing moves when the pose is out of reach or every way there takes
        the arm into the table: ``ik_error`` says why.

        Args:
            xyz: target grasp-point position [x, y, z], metres.
            arm: ``"left"`` or ``"right"``.  The other arm holds its joints.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1) to command the
                moving arm's gripper on every action of the motion,
                ``robo.KEEP`` (0) to keep commanding what it was last told (a
                held object stays squeezed).  Keep it closed (1) while
                carrying an object.
            pitch / yaw / roll: the orientation to arrive with, degrees (the
                class docstring defines them).  An angle left None keeps its
                current value, so a plain position move does not turn the
                gripper.  The requested orientation is solved directly via
                minimum-travel IK without implicit wrist flips.
            path: ``"auto"`` (default), ``"line"`` (straight line or nothing)
                or ``"joint"`` (swing the joints: fewer actions, but the grasp
                point does not follow a line: not near objects).
            speed: motion speed multiplier in [0.5, 2.5] (default 1.0).
                Use ``settle_contact`` for fine seating against a support.
                Higher speeds increase tip velocity (check ``Move.peak_speed_mps``).
            stop_on_contact: True (default) stops early when motion stalls
                against an obstacle. You can pass False for intentional sustained
                contact, presses, insertions, or closing mechanisms.
        Returns:
            Check ``Move.reached`` (within 0.01 m and 5 degrees). If ``blocked``,
            verify where the arm met resistance before assuming contact.
        Raises:
            ValueError: a malformed argument (nothing is sent).
        """
        arm = _arm(arm)
        target = _floats(xyz, 3, "xyz")
        command = _command(gripper, allow_keep=True)
        if path not in ("auto", "line", "joint"):
            raise ValueError(f"path must be 'auto', 'line' or 'joint', got {path!r}")
        spd = float(speed)
        if not math.isfinite(spd) or spd <= 0.0 or spd > 2.5:
            raise ValueError(f"speed must be between 0.0 and 2.5 (0 excluded), got {speed!r}")
        if spd < 1.0:
            spd = 1.0
        kwargs: dict[str, Any] = {
            "xyz": list(target),
            "arm": arm,
            "gripper": command,
            "path": path,
        }
        if spd != 1.0:
            kwargs["speed"] = spd
        if not stop_on_contact:
            kwargs["stop_on_contact"] = False
        for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        return self._stateful("move_pose", kwargs, lambda p: self._move(arm, target, p))

    def move_both(
        self,
        left_xyz: Sequence[float] | None = None,
        right_xyz: Sequence[float] | None = None,
        *,
        left_gripper: int = 0,
        right_gripper: int = 0,
        left_pitch: float | None = None,
        left_yaw: float | None = None,
        left_roll: float | None = None,
        right_pitch: float | None = None,
        right_yaw: float | None = None,
        right_roll: float | None = None,
        path: str = "auto",
    ) -> dict[str, Any]:
        """Move both arms simultaneously in one synchronized native action sequence."""
        if left_xyz is None and right_xyz is None:
            raise ValueError("at least one of left_xyz or right_xyz must be provided")
        if path not in ("auto", "line", "joint"):
            raise ValueError(f"path must be 'auto', 'line' or 'joint', got {path!r}")
        kwargs: dict[str, Any] = {
            "left_gripper": _command(left_gripper, allow_keep=True),
            "right_gripper": _command(right_gripper, allow_keep=True),
            "path": path,
        }
        if left_xyz is not None:
            kwargs["left_xyz"] = list(_floats(left_xyz, 3, "left_xyz"))
        if right_xyz is not None:
            kwargs["right_xyz"] = list(_floats(right_xyz, 3, "right_xyz"))
        for name, value in (
            ("left_pitch", left_pitch),
            ("left_yaw", left_yaw),
            ("left_roll", left_roll),
            ("right_pitch", right_pitch),
            ("right_yaw", right_yaw),
            ("right_roll", right_roll),
        ):
            angle = _angle(value, name)
            if angle is not None:
                kwargs[name] = angle
        return self._stateful("move_both_pose", kwargs, lambda p: dict(p))

    def set_gripper(self, arm: str, gripper: int, opening: float | None = None) -> Gripper:
        """Close or open one gripper, without moving the arms.

        The command is repeated until the fingers stop (2 to 10 native
        actions).  After a close, ``holding`` tells whether something stopped
        the fingers apart and ``width_m`` how wide it is.  Later motions with
        ``robo.KEEP`` keep commanding what was commanded last, so a held
        object stays squeezed and a partial opening stays as it is.

        Args:
            arm: ``"left"`` or ``"right"``.
            gripper: ``robo.CLOSE`` (1) or ``robo.OPEN`` (-1).
            opening: with ``robo.OPEN`` only: open to this reading
                (0 < opening <= 1) instead of all the way, useful BEFORE
                grasping to reach between close neighbours.  From the public
                ARX-X5 URDF jaw stroke (2 x 0.044 m), the nominal jaw span is
                approximately 0.088 x opening metres.
        Returns:
            Gripper.  ``holding`` is not proof that the INTENDED object is
            held: confirm it moves with the arm (wrist camera, or ``locate``
            it again after a lift).
        """
        arm = _arm(arm)
        command = _command(gripper, allow_keep=False)
        kwargs: dict[str, Any] = {"arm": arm, "gripper": command}
        if opening is not None:
            try:
                fraction = float(opening)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"opening must be a number in (0, 1], got {opening!r}") from exc
            if command != -1 or not 0.0 < fraction <= 1.0:
                raise ValueError("opening goes with robo.OPEN and must be in (0, 1]")
            kwargs["opening"] = fraction

        def build(p: dict[str, Any]) -> Gripper:
            status = p.get("status") or {}
            state = self._latest_state()
            width = p.get("width_m")
            return Gripper(
                arm=arm,
                commanded=str(p.get("gripper") or ("closed" if command > 0 else "open")),
                opening=float(p.get("opening", state.arm(arm).gripper)),
                holding=bool(p.get("holding")),
                width_m=float(width) if width is not None else None,
                steps_used=int(p.get("steps_used", 0)),
                step=int(status["step"]) if status.get("step") is not None else None,
                truncated=state.truncated,
                note=str(p["note"]) if p.get("note") else None,
            )

        return self._stateful("grip", kwargs, build)

    def settle_contact(
        self,
        arm: str = "right",
        direction: Sequence[float] = (0.0, 0.0, -1.0),
        max_dist: float = 0.05,
        step_m: float = 0.006,
        backoff_m: float = 0.002,
        gripper: int = 0,
    ) -> dict[str, Any]:
        """Guarded linear contact move along a 3D unit direction until physical resistance or max_dist.

        Advances in small increments (``step_m``) using straight-line IK moves and
        detects contact purely from public proprioception (blocked status or
        progress along ``direction`` falling below 35% of the commanded step).
        On contact, optionally backs off by ``backoff_m`` to relieve residual load.
        """
        arm = _arm(arm)
        d_raw = _floats(direction, 3, "direction")
        d_norm = math.sqrt(sum(v * v for v in d_raw))
        if d_norm < 1e-6:
            raise ValueError("direction must be non-zero")
        u = tuple(v / d_norm for v in d_raw)
        max_d = max(0.002, min(float(max_dist), 0.25))
        inc = max(0.002, min(float(step_m), 0.03))
        back = max(0.0, min(float(backoff_m), 0.02))

        st0 = self.state().arm(arm)
        start_xyz = tuple(float(v) for v in st0.tcp_pos)
        cur_xyz = start_xyz
        traveled = 0.0
        steps_used = 0
        contacted = False
        reason = "max_dist"
        last_mv: Move | None = None

        n_steps = max(1, int(math.ceil(max_d / inc)))
        for i in range(n_steps):
            rem = max_d - i * inc
            delta = min(inc, rem)
            if delta <= 1e-4:
                break
            nxt = (
                cur_xyz[0] + u[0] * delta,
                cur_xyz[1] + u[1] * delta,
                cur_xyz[2] + u[2] * delta,
            )
            mv = self.move_to(nxt, arm=arm, gripper=gripper, path="line")
            last_mv = mv
            steps_used += mv.steps_used
            if mv.truncated:
                reason = "truncated"
                cur_xyz = mv.final_xyz
                break
            if mv.ik_error:
                reason = f"ik_error:{mv.ik_error}"
                break
            disp = (
                mv.final_xyz[0] - cur_xyz[0],
                mv.final_xyz[1] - cur_xyz[1],
                mv.final_xyz[2] - cur_xyz[2],
            )
            prog = disp[0] * u[0] + disp[1] * u[1] + disp[2] * u[2]
            cur_xyz = mv.final_xyz
            traveled = (
                (cur_xyz[0] - start_xyz[0]) * u[0]
                + (cur_xyz[1] - start_xyz[1]) * u[1]
                + (cur_xyz[2] - start_xyz[2]) * u[2]
            )
            if mv.blocked or prog < 0.35 * delta:
                contacted = True
                reason = "contact"
                if back > 1e-4:
                    ret = (
                        cur_xyz[0] - u[0] * back,
                        cur_xyz[1] - u[1] * back,
                        cur_xyz[2] - u[2] * back,
                    )
                    bmv = self.move_to(ret, arm=arm, gripper=gripper, path="line")
                    steps_used += bmv.steps_used
                    cur_xyz = bmv.final_xyz
                break

        return {
            "arm": arm,
            "contacted": contacted,
            "reason": reason,
            "traveled_m": round(float(traveled), 4),
            "start_xyz": [round(float(v), 4) for v in start_xyz],
            "final_xyz": [round(float(v), 4) for v in cur_xyz],
            "steps_used": int(steps_used),
            "truncated": bool(last_mv.truncated) if last_mv is not None else False,
        }

    def home(self, arm: str = "both") -> Home:
        """Return an arm smoothly to the joint angles it had when the episode started.

        Interpolates directly in joint space back to ``start_joints`` (no IK,
        no implicit lift or tuck — clear obstacles explicitly with ``move_to``
        before calling ``home`` if needed).  The call returns when every joint
        is within 0.01 rad or after ``HOME_MAX_ACTIONS`` actions.  The gripper
        keeps its current opening; an unnamed arm holds its joints.

        Args:
            arm: ``"left"``, ``"right"`` or ``"both"`` (default).
        Returns:
            Home; test ``reached`` and call again when it is False.
        """
        if arm not in (*self.ARMS, "both"):
            raise ValueError(f"arm must be 'left', 'right' or 'both', got {arm!r}")
        which = str(arm)

        def build(p: dict[str, Any]) -> Home:
            return Home(
                arm=str(p.get("arm", which)),
                reached=bool(p.get("reached")),
                max_joint_error_rad=float(p.get("max_joint_error_rad", math.inf)),
                steps_used=int(p.get("steps_used", 0)),
                truncated=self._latest_state().truncated,
            )

        return self._stateful("home", {"arm": which}, build)

    def preview_move(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
    ) -> dict[str, Any]:
        """0-step IK & table-clearance pre-check for ``move_to`` (advances zero native steps).

        Returns a dict with ``reachable`` (bool), ``path`` (``"line"``/``"joint"``/None),
        ``estimated_steps`` (int), ``ik_error`` (str|None), ``note`` (str|None), and
        ``alternatives`` (list of nearby reachable pitch/z hints when unreachable).
        """
        arm = _arm(arm)
        target = _tuple3(xyz)
        if path not in ("auto", "line", "joint"):
            raise ValueError("path must be 'auto', 'line' or 'joint'")
        kwargs: dict[str, Any] = {"arm": arm, "xyz": list(target), "path": path}
        if pitch is not None:
            kwargs["pitch"] = float(pitch)
        if yaw is not None:
            kwargs["yaw"] = float(yaw)
        if roll is not None:
            kwargs["roll"] = float(roll)
        return self._readonly("preview_pose", kwargs)

    def crop_view(
        self,
        r0: int,
        c0: int,
        r1: int,
        c1: int,
        camera: str = "cam_head",
        scale: float = 2.0,
    ) -> Any:
        """Crop and enlarge a pixel ROI ``[r0:r1, c0:c1]`` from the current camera image (0 steps).

        Returns a PIL RGB Image (pass to ``display(img)`` to inspect it in this turn's output).
        """
        from PIL import Image
        import numpy as _np

        camera = _camera(camera, self.CAMERAS)
        arr = _np.asarray(self.image(camera))
        rgb = Image.fromarray(arr.astype(_np.uint8)).convert("RGB")
        w, h = rgb.size
        rr0, rr1 = max(0, min(int(r0), int(r1))), min(h, max(int(r0), int(r1)))
        cc0, cc1 = max(0, min(int(c0), int(c1))), min(w, max(int(c0), int(c1)))
        if rr1 <= rr0 or cc1 <= cc0:
            raise ValueError(f"empty crop box [{r0}:{r1}, {c0}:{c1}] for {w}x{h}")
        crop = rgb.crop((cc0, rr0, cc1, rr1))
        sc = max(1.0, min(4.0, float(scale)))
        if sc > 1.0:
            crop = crop.resize((int(round(crop.width * sc)), int(round(crop.height * sc))), Image.LANCZOS)
        return crop

    def fit_box_pca(self, points_xyz: Sequence[Sequence[float]]) -> dict[str, Any]:
        """Pure-geometry 2D/3D PCA bounding-box fit on a list of ``(x, y, z)`` world points (0 steps).

        Returns ``center_xyz``, ``min_xyz``, ``max_xyz``, ``length_m``, ``width_m``, ``height_m``,
        ``long_axis_deg`` (-90..90 deg from +x), and ``grasp_yaw`` (across the short axis).
        """
        import numpy as _np

        pts = _np.asarray(points_xyz, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
            raise ValueError("points_xyz must be an (N>=2, 3) sequence of world points")
        xy = pts[:, :2]
        mean_xy = xy.mean(axis=0)
        centered = xy - mean_xy
        cov = (centered.T @ centered) / max(1, len(pts) - 1)
        evals, evecs = _np.linalg.eigh(cov)
        order = _np.argsort(evals)[::-1]
        v_long = evecs[:, order[0]]
        v_short = evecs[:, order[1]]
        proj_l = centered @ v_long
        proj_s = centered @ v_short
        length_m = float(proj_l.max() - proj_l.min())
        width_m = float(proj_s.max() - proj_s.min())
        center_xy = mean_xy + 0.5 * (proj_l.min() + proj_l.max()) * v_long + 0.5 * (proj_s.min() + proj_s.max()) * v_short
        z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
        ang = math.degrees(math.atan2(float(v_long[1]), float(v_long[0])))
        while ang > 90.0:
            ang -= 180.0
        while ang <= -90.0:
            ang += 180.0
        grasp_yaw = ang + 90.0 if ang <= 0.0 else ang - 90.0
        return {
            "center_xyz": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4), round(0.5 * (z_min + z_max), 4)],
            "min_xyz": [round(float(v), 4) for v in pts.min(axis=0)],
            "max_xyz": [round(float(v), 4) for v in pts.max(axis=0)],
            "length_m": round(length_m, 4),
            "width_m": round(width_m, 4),
            "height_m": round(z_max - z_min, 4),
            "long_axis_deg": round(ang, 1),
            "grasp_yaw": round(grasp_yaw, 1),
        }

    def pick_and_lift(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        *,
        pitch: float = 85.0,
        yaw: float | None = None,
        roll: float = 0.0,
        approach_dz: float = 0.08,
        lift_dz: float = 0.10,
        pre_opening: float = 1.0,
        approach_dir: Sequence[float] = (0.0, 0.0, 1.0),
        lift_dir: Sequence[float] = (0.0, 0.0, 1.0),
    ) -> dict[str, Any]:
        """Open, approach, descend along a line, close, then lift along a line.

        ``approach_dir`` points from the target to the approach pose. ``lift_dir`` points
        from the target to the lift pose. Both are normalized world vectors and default
        to vertical. ``approach_dz`` and ``lift_dz`` give the distances in metres.
        Returns raw ``opening``, ``holding``, ``width_m``, ``steps_used``, ``reached``,
        ``blocked``, ``final_xyz`` and any ``error``. Verify grasp retention visually.
        """
        arm = _arm(arm)
        tx, ty, tz = _floats(xyz, 3, "xyz")
        ax, ay, az = _unit_direction(approach_dir, "approach_dir")
        lx, ly, lz = _unit_direction(lift_dir, "lift_dir")
        ad, ld = _floats((approach_dz, lift_dz), 2, "approach_dz and lift_dz")
        steps = 0
        g_open = self.set_gripper(arm, self.OPEN, opening=float(pre_opening))
        steps += g_open.steps_used
        m_app = self.move_to(
            (tx + ax * ad, ty + ay * ad, tz + az * ad), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="auto",
        )
        steps += m_app.steps_used
        if not m_app.reached:
            return {"holding": False, "width_m": 0.0, "opening": g_open.opening, "steps_used": steps,
                    "stage": "approach", "reached": False, "error": m_app.ik_error or ("blocked" if m_app.blocked else "approach_missed")}
        m_des = self.move_to(
            (tx, ty, tz), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="line",
        )
        steps += m_des.steps_used
        g_cl = self.set_gripper(arm, self.CLOSE)
        steps += g_cl.steps_used
        m_lift = self.move_to(
            (tx + lx * ld, ty + ly * ld, tz + lz * ld), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="line",
        )
        steps += m_lift.steps_used
        st_arm = self.state().arm(arm)
        return {
            "holding": bool(g_cl.holding and st_arm.gripper > 0.0),
            "width_m": g_cl.width_m,
            "opening": round(float(st_arm.gripper), 4),
            "opening_after_close": round(float(g_cl.opening), 4),
            "steps_used": steps,
            "reached": bool(m_des.reached and m_lift.reached),
            "blocked": bool(m_des.blocked or m_lift.blocked),
            "final_xyz": list(m_lift.final_xyz),
            "error": m_des.ik_error or m_lift.ik_error,
        }

    def place_and_retract(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        *,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        approach_dz: float = 0.09,
        retract_dz: float = 0.10,
        release_opening: float = 1.0,
        approach_dir: Sequence[float] = (0.0, 0.0, 1.0),
        retract_dir: Sequence[float] = (0.0, 0.0, 1.0),
    ) -> dict[str, Any]:
        """Approach, lower along a line, release, then retract along a line.

        ``approach_dir`` points from the target to the approach pose. ``retract_dir``
        points from the actual release position to the retreat pose. Both are
        normalized world vectors and default to vertical. ``approach_dz`` and
        ``retract_dz`` give the distances in metres.
        Opening >= 0.96 aborts before motion. Reports raw ``opening_before_place``
        so the caller can verify placement visually.
        """
        arm = _arm(arm)
        tx, ty, tz = _floats(xyz, 3, "xyz")
        ax, ay, az = _unit_direction(approach_dir, "approach_dir")
        rx, ry, rz = _unit_direction(retract_dir, "retract_dir")
        ad, rd = _floats((approach_dz, retract_dz), 2, "approach_dz and retract_dz")
        st_now = self.state().arm(arm)
        if st_now.gripper >= 0.96:
            return {
                "placed": False,
                "steps_used": 0,
                "stage": "precheck",
                "opening": round(float(st_now.gripper), 4),
                "error": "not_holding",
            }
        steps = 0
        m_app = self.move_to(
            (tx + ax * ad, ty + ay * ad, tz + az * ad), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="auto",
        )
        steps += m_app.steps_used
        if not m_app.reached:
            return {"placed": False, "steps_used": steps, "stage": "above",
                    "error": m_app.ik_error or ("blocked" if m_app.blocked else "above_missed")}
        m_low = self.move_to(
            (tx, ty, tz), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="line",
            stop_on_contact=False,
        )
        steps += m_low.steps_used
        g_rel = self.set_gripper(arm, self.OPEN, opening=float(release_opening))
        steps += g_rel.steps_used
        # A blocked descent may have released short of the requested target.
        cur_x, cur_y, cur_z = m_low.final_xyz
        m_ret = self.move_to(
            (cur_x + rx * rd, cur_y + ry * rd, cur_z + rz * rd), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="line",
        )
        steps += m_ret.steps_used
        out_place: dict[str, Any] = {
            "placed": bool(m_low.reached or not m_low.ik_error),
            "opening_before_place": round(float(st_now.gripper), 4),
            "lower_reached": bool(m_low.reached),
            "lower_blocked": bool(m_low.blocked),
            "lower_final_xyz": list(m_low.final_xyz),
            "retract_reached": bool(m_ret.reached),
            "steps_used": steps,
            "final_xyz": list(m_ret.final_xyz),
            "error": m_low.ik_error or m_ret.ik_error,
        }
        if m_low.stopped_early:
            out_place["lower_stopped_early"] = True
        if m_low.dropped:
            out_place["lower_dropped"] = True
            if m_low.dropped_at_xyz is not None:
                out_place["lower_dropped_at_xyz"] = list(m_low.dropped_at_xyz)
        return out_place

    def guarded_push(
        self,
        start_xyz: Sequence[float],
        end_xyz: Sequence[float],
        arm: str = "right",
        *,
        pitch: float = 65.0,
        yaw: float | None = None,
        roll: float = 0.0,
        gripper: int = 1,
        clearance_dz: float = 0.08,
    ) -> dict[str, Any]:
        """Atomic generic push/close/sweep primitive: above start -> line down -> line sweep to end -> vertical retract."""
        arm = _arm(arm)
        sx, sy, sz = _tuple3(start_xyz)
        ex, ey, ez = _tuple3(end_xyz)
        steps = 0
        if gripper in (self.CLOSE, self.OPEN):
            g_res = self.set_gripper(arm, gripper)
            steps += g_res.steps_used
        m_app = self.move_to(
            (sx, sy, sz + float(clearance_dz)), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="auto",
        )
        steps += m_app.steps_used
        if not m_app.reached:
            return {"reached": False, "steps_used": steps, "stage": "above_start",
                    "error": m_app.ik_error or ("blocked" if m_app.blocked else "above_start_missed")}
        m_dn = self.move_to(
            (sx, sy, sz), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="line",
        )
        steps += m_dn.steps_used
        m_sw = self.move_to(
            (ex, ey, ez), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="line",
        )
        steps += m_sw.steps_used
        fx, fy, fz = m_sw.final_xyz
        m_ret = self.move_to(
            (fx, fy, fz + float(clearance_dz)), arm=arm, gripper=self.KEEP,
            pitch=pitch, yaw=yaw, roll=roll, path="line",
        )
        steps += m_ret.steps_used
        return {
            "reached": bool(m_sw.reached),
            "blocked": bool(m_sw.blocked),
            "dist_to_end_m": m_sw.dist_to_target_m,
            "steps_used": steps,
            "final_xyz": list(m_ret.final_xyz),
            "error": m_dn.ik_error or m_sw.ik_error or m_ret.ik_error,
        }

    # -- internals ----------------------------------------------------------

    def _latest_state(self) -> State:
        if self._last_state is None:
            return self.state()
        return self._last_state

    def _move(self, arm: str, target: tuple[float, ...], p: dict[str, Any]) -> Move:
        commanded = p.get("target_xyz")
        angles = p.get("final_angles") or {}
        note_val = str(p["note"]) if p.get("note") else None
        blocked_raw = p.get("blocked")
        if isinstance(blocked_raw, str) and blocked_raw:
            note_val = f"{note_val}; {blocked_raw}" if note_val else blocked_raw
        dropped_at_raw = p.get("dropped_at_xyz")
        return Move(
            arm=str(p.get("arm", arm)),
            target_xyz=_tuple3(commanded if commanded is not None else target),
            start_xyz=_tuple3(p.get("start_xyz")),
            final_xyz=_tuple3(p.get("final_xyz")),
            dist_to_target_m=float(p.get("dist_to_target_m", math.inf)),
            orientation_error_deg=float(p.get("orientation_error_deg", math.nan)),
            pitch=float(angles.get("pitch", math.nan)),
            yaw=float(angles.get("yaw", math.nan)),
            roll=float(angles.get("roll", math.nan)),
            reached=bool(p.get("reached")),
            path=str(p["path"]) if p.get("path") else None,
            ik_error=str(p["ik_error"]) if p.get("ik_error") else None,
            note=note_val,
            blocked=bool(blocked_raw),
            steps_used=int(p.get("steps_used", 0)),
            truncated=self._latest_state().truncated,
            peak_speed_mps=float(p.get("peak_speed_mps") or 0.0),
            stopped_early=bool(p.get("stopped_early")),
            dropped=bool(p.get("dropped")),
            dropped_at_xyz=_tuple3(dropped_at_raw) if dropped_at_raw is not None else None,
        )

    def _state_from_envelope(self, envelope: dict[str, Any]) -> State:
        summary = envelope.get("state") or {}
        raw = summary.get("state") or {}
        return State(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or summary.get("instruction") or ""),
            left=_arm_state(raw, "left"),
            right=_arm_state(raw, "right"),
            truncated=bool(envelope.get("truncated")),
        )

    def _absorb(self, envelope: dict[str, Any] | None) -> None:
        """Latch ``truncated`` only.

        The host records ``terminated=False`` on purpose (official success is
        judged only after the episode ends); nothing an envelope says may end
        this episode as a success either.
        """
        if envelope is None:
            return
        state = self._state_from_envelope(envelope)
        self._last_state = state
        if state.truncated:
            self._truncated = True

    def _summary_dict(self) -> dict[str, Any]:
        """Compact state for the per-turn tool feedback (host-facing)."""
        state = self.state()
        out: dict[str, Any] = {"step": state.step}
        for name in self.ARMS:
            arm = state.arm(name)
            out[f"{name}_tcp"] = [round(v, 4) for v in arm.tcp_pos]
            out[f"{name}_pitch_yaw_roll"] = [
                round(arm.pitch, 1),
                round(arm.yaw, 1),
                round(arm.roll, 1),
            ]
            out[f"{name}_gripper"] = round(arm.gripper, 3)
        out["truncated"] = state.truncated
        return out


ADAPTER = RobotAdapter(
    name="robodojo",
    robot_cls=RobodojoRobot,
    host="galbot_rua.runtime.hosts.robodojo_native",
    knowledge="robodojo",
    blurb="a dual-arm ARX-X5 robot in the RoboDojo benchmark",
    guides_subdir="",
    guide_names=(),
    show_examples=(
        "`robo.show('cam_head')`, `robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')`"
    ),
    services="a SAM 3 segmentation service",
    services_novla="a SAM 3 segmentation service",
)


__all__ = [
    "ADAPTER",
    "ArmState",
    "Gripper",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "Home",
    "MOVE_TOL_DEG",
    "MOVE_TOL_M",
    "Move",
    "ObjectPose",
    "Pick",
    "RobodojoRobot",
    "STATEFUL_TOOLS",
    "Segment",
    "State",
    "TCP_OFFSET",
    "WorldPoint",
    "gripper_angles",
]
