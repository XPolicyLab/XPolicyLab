"""The robot body a policy server drives: the platform's constants, taken from a robot description.

The same ARX X5 arm runs on two platforms (RoboDojo, RoboTwin 2.0): its kinematics (``controller/calibration/X5A.urdf``),
collision spheres, gripper and fingers are the same robot. A third platform (RoboVoLo on RoboLab) carries another
robot: one Franka arm with a Robotiq 2F-85 gripper. What differs is the platform's, and a body names it:

* the arm model (:class:`ArmModel`): the robot description the controller computes with (kinematics, collision
  spheres, the motion planner's configuration, the joint names, the link whose pose the observation reports, the
  finger links, where the grasp point and the fingertips are); RoboDojo's ARX X5 by default;
* the arms present: both (``left``, ``right``) on the two-arm platforms; one on a one-arm platform, whose other arm
  is declared absent (its targets and gripper commands are refused);
* the table: the height of its top plane (the controller's table guard and the motion planner's table);
* the cameras: their names, image size, pinhole matrices and poses (fixed cameras) or mounts (wrist cameras), used
  when an observation lacks a matrix and to check the matrices it carries;
* the gripper command scale: the finger joint position at command 0 and 1, the finger joint's upper limit, and
  whether the platform's gripper only opens and closes (a binary gripper refuses a commanded width);
* how far the arm's joint position control trails a commanded motion (the contact reflex and the tracking check
  allow for it), and how far from its target an arm may end before its group counts as not arrived;
* where the finger gap and possession are measured: from the wrist images (RoboDojo's silhouette table), from the
  gripper's own measured finger reading in the observation (:class:`GripperReading`), or not at all;
* the finger-gap table: where the fingers appear in a wrist image, per gap; it holds only for the wrist camera it
  was rendered for, so a body without one reports the gap as not measured;
* the platform block of the observation: the constants the planner should use where its instructions name
  RoboDojo's (none for RoboDojo itself).

The arm bases are not body constants: the controller infers each base from the observed joints and the reported
link's pose.

One policy server serves one platform, so a body is chosen once per process (:func:`use`) before the first
observation. RoboDojo's ARX X5 is the default: a RoboDojo policy server runs exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import calibration
from .controller import robot_geometry

ASSETS = Path(__file__).with_name("assets")
CALIBRATION = Path(__file__).with_name("controller") / "calibration"
ARMS = ("left", "right")


@dataclass(frozen=True, eq=False)
class ArmModel:
    """One arm with its gripper as the controller computes with it.

    The reported link (``flange_link``) is the link whose world pose the observation's ``<arm>_ee_pose`` is; its x
    axis is the tool axis (from the hand toward the fingertips) and its y axis the jaw axis (from the ``p0`` finger
    toward the ``p1`` finger). The grasp point lies ``grasp_offset_m`` along the tool axis from the link's origin.
    """

    name: str
    #: Kinematic description (URDF) of one arm and its gripper, with prismatic stand-ins for the finger slides.
    urdf: Path
    #: Collision spheres per link (JSON), and the motion planner's configuration (cuRobo YAML).
    collision_spheres: Path
    curobo_yml: Path
    #: The arm's actuated joints, in the order of the observation's ``<arm>_arm_joint_state``.
    joint_names: tuple
    flange_link: str
    #: The links of the two finger sides, (p0 side, p1 side): the -y and +y side of the reported link.
    finger_links: tuple
    #: The URDF's finger slides (prismatic joints) that the finger opening sets.
    finger_joints: tuple
    grasp_offset_m: float
    #: How far the fingertips reach past the grasp point along the tool axis (the table guard's lower point).
    fingertip_reach_m: float
    #: The finger slide's value at the open command (the geometry used when the opening is not asked for).
    finger_open_m: float
    #: Points shown in the robot state, in (tool, jaw, tool x jaw) axes from the grasp point (metres).
    fingertip_center_local: tuple = (0.01257, -0.000002, -0.00014012)
    distal_pad_center_local: tuple = (0.00507, -0.000002, -0.00144044)


X5_ARM = ArmModel(name="arx_x5", urdf=CALIBRATION / "X5A.urdf", collision_spheres=CALIBRATION / "collision_spheres.json",
                  curobo_yml=CALIBRATION / "curobo.yml", joint_names=tuple(f"joint{i}" for i in range(1, 7)),
                  flange_link="link6", finger_links=robot_geometry.POSE_FINGER_LINKS, finger_joints=("joint7", "joint8"),
                  grasp_offset_m=robot_geometry.GRASP_POINT_OFFSET_M, fingertip_reach_m=robot_geometry.FINGERTIP_REACH_M,
                  finger_open_m=0.044)


@dataclass(frozen=True, eq=False)
class GripperReading:
    """A platform whose observation carries the gripper's own measured finger reading (``<arm>_gripper_reading``):
    how a reading becomes the gap between the pads, and how the gap is read for possession.

    The gap is the median over the last ``window`` readings (the reading may be noisy). With the hand commanded
    closed, a gap of at least ``holding_mm`` is holding (the fingers stopped on something), at most ``empty_mm`` is
    empty (closed on nothing, or on a thing too thin to tell), unknown between; a held thing whose gap has narrowed by
    ``slip_mm`` since the grasp is reported as slipping."""

    to_gap_mm: Callable[[float], float]
    empty_mm: float
    holding_mm: float
    slip_mm: float
    window: int = 5
    source: str = "the gripper's measured finger reading"


@dataclass(frozen=True, eq=False)
class Body:
    name: str
    #: Height of the table's top plane in the world frame (m).
    table_surface_z: float
    cameras: calibration.CameraModel
    #: Finger joint position (m) at gripper command 0 and 1, and the finger joint's own upper limit.
    finger_joint_range: tuple = robot_geometry.FINGER_JOINT_RANGE
    finger_joint_max: float = robot_geometry.FINGER_JOINT_RANGE[1]
    #: Finger silhouettes per gap for this platform's wrist cameras (innerloop.base.gripper_gap), or None.
    gap_table: Path | None = None
    #: Shown to the planner in every observation as ``platform`` (None: nothing is added).
    platform: dict | None = field(default=None)
    #: The arm model and the arms present (a subset of ``left``, ``right``).
    arm: ArmModel = X5_ARM
    arms: tuple = ARMS
    #: True when the platform's gripper only opens or closes: a commanded width is refused.
    gripper_binary: bool = False
    #: How far the arm's joint position control trails a commanded motion (s): a joint moving at v rad/s lags about
    #: v times this. Next to nothing on the ARX X5 (0); the platform's joint error checks allow for it.
    tracking_lag_s: float = 0.0
    #: How far from its target (m) an arm may end its move before the group counts as not arrived (its after-motion
    #: gripper commands are then cancelled): 5 mm on the ARX X5.
    arrival_tolerance_m: float = 0.005
    #: The gap and possession from the gripper's own finger reading (None: from the wrist images, or not measured).
    gripper_reading: GripperReading | None = None

    @property
    def measures_gap(self) -> bool:
        return self.gap_table is not None

    @property
    def absent_arms(self) -> tuple:
        return tuple(a for a in ARMS if a not in self.arms)


ROBODOJO_X5 = Body(name="robodojo-arx_x5", table_surface_z=robot_geometry.TABLE_SURFACE_Z,
                   cameras=calibration.ROBODOJO_CAMERAS, gap_table=ASSETS / "wrist_finger_silhouettes.npz")

_ACTIVE = [ROBODOJO_X5]


def active() -> Body:
    """The body this process drives (RoboDojo's ARX X5 unless :func:`use` chose another)."""
    return _ACTIVE[0]


def use(body: Body) -> Body:
    """Drive ``body`` from now on in this process; returns the previous body."""
    if not isinstance(body, Body):
        raise TypeError("use() takes a Body")
    if not body.arms or any(a not in ARMS for a in body.arms) or len(set(body.arms)) != len(body.arms):
        raise ValueError(f"a body's arms are one or both of {ARMS}")
    previous = _ACTIVE[0]
    robot_geometry.configure_gripper(body.finger_joint_range, body.finger_joint_max)
    robot_geometry.configure_arm(body.arm.grasp_offset_m, body.arm.fingertip_reach_m, body.arm.finger_links)
    _ACTIVE[0] = body
    return previous
