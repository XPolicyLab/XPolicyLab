"""What the reading calls return: arms, steps used, cameras, the job, and a held wait."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .motion_reports import deg_text, xyz_text
from ..core import spec
from ..core.faults import BadRequest
from ..core.frames import angles_text


def _angles_text(angles) -> str:
    pitch, yaw, roll = map(deg_text, angles)
    return f"with {angles_text(pitch, yaw, roll)}"


@dataclass
class ArmReport:
    arm: str
    at: tuple[float, float, float]
    angles: tuple[float, float, float]
    gripper: float
    goal: float
    holding: bool | None
    joints: tuple[float, ...]
    home_off_mm: float  #: how far the grasp point is from where it started (mm)
    home_off_deg: float  #: how far the hand has turned from how it started (degrees)
    point: str = "grasp point"  #: what ``at`` is
    width_m: float | None = None  #: the gap between the finger pads (m), from the gripper reading (rig.gripper.gap)
    #: the hand's rotation matrix, columns: pointing direction (wrist -> fingertips), closing direction, third axis (as
    #: hand_pose().R); None when not known
    R: np.ndarray | None = field(default=None, repr=False)
    _home_off_m: float | None = field(default=None, repr=False)  #: home_off_mm as measured, in metres (the arrival test uses it)

    @property
    def xyz(self):
        return self.at

    def _home(self) -> bool:
        """Back at the start pose, within ARRIVED_M and ARRIVED_DEG."""
        return self._home_gap() is None

    def _home_gap(self) -> float | None:
        """None when back at the start pose; else how far the grasp point is from it (m)."""
        off = self._home_off_m
        if off is None:
            off = self.home_off_mm / 1000.0
        if off <= spec.ARRIVED_M and self.home_off_deg <= spec.ARRIVED_DEG:
            return None
        return off

    def _grip(self) -> str:
        if self.goal > spec.CLOSED:
            return f"open {self.gripper:.2f}"
        if self.holding is None:
            return "set to close, though its fingers are still almost fully apart (blocked?)"
        return "closed, holding" if self.holding else "closed fully"

    def _home_text(self) -> str:
        gap = self._home_gap()
        return "home" if gap is None else f"off home by {100 * gap:.0f} cm / {self.home_off_deg:.1f}°"

    def __repr__(self) -> str:
        home = self._home_text()
        return f"{self.arm} arm - gripper {self._grip()}, {self.point} {xyz_text(self.at)} {_angles_text(self.angles)} ({home})"

    __str__ = __repr__


def _arm_of(side: str) -> property:
    """A read-only attribute for one arm's report."""
    def arm(report) -> ArmReport:
        return report.arms[side]
    return property(arm)


_STEPS_USED = "{} steps used so far"


def _robot_text(report: "RobotReport") -> str:
    head = _STEPS_USED.format(report.step) if report.step is not None else ""
    return "\n".join([head, *map(repr, report.arms.values())])


@dataclass
class RobotReport:
    step: int | None
    arms: dict[str, ArmReport]

    def __getitem__(self, arm: str) -> ArmReport:
        return self.arms[arm]

    left, right = _arm_of("left"), _arm_of("right")
    __repr__ = __str__ = _robot_text  # set in the class body, so the dataclass keeps it


def _camera_text(report: "CameraReport") -> str:
    return (f"Camera {report.cam} at {xyz_text(report.position)}, looking along {xyz_text(report.forward)}: {report.width}x{report.height} pixels, "
            f"focal length {report.K[0][0]:.1f} px")


def _hold_text(report: "HoldReport") -> str:
    return f"Held still for {report.steps} steps ({report.step_s * report.steps:.2f} s of simulated time)"


@dataclass
class CameraReport:
    cam: str
    width: int
    height: int
    K: list[list[float]]  #: 3x3 intrinsics [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    #: columns: the camera's own axes in the world - x to the right in the picture, y up in it, z out of the back of the lens
    #: (it looks along -z)
    R: list[list[float]]
    position: tuple[float, float, float]

    __repr__ = __str__ = _camera_text  # set in the class body, so the dataclass keeps it

    @property
    def forward(self) -> tuple[float, float, float]:
        """The direction the camera looks along, in the world: -R[:, 2]."""
        back = [row[2] for row in self.R]
        return tuple([-v for v in back])

    def _in_camera(self, xyz) -> np.ndarray:
        points = np.asarray(xyz, float).reshape(-1, 3)
        origin, axes = np.asarray(self.position, float), np.asarray(self.R, float)
        return np.matmul(points - origin, axes)

    def project(self, xyz):
        """Pixel (x, y) of a world point here, or None if behind the lens or past the border; a list of them for a list.

        Takes what point_to_pixel takes: (x, y, z), a Located, a PointFix, an ArmReport, a list of them or an (N, 3) array.
        The arms are not drawn, so nothing says whether one of them hides the point."""
        from .arguments import one_point, world_point
        if isinstance(xyz, (list, tuple, np.ndarray)) and len(xyz) == 0:
            raise ValueError("project: the list of points is empty")
        many = not one_point(xyz)
        with _as_value_error():
            local = self._in_camera([world_point(p) for p in xyz] if many else world_point(xyz))
        (fx, _, cx), (_, fy, cy) = self.K[0], self.K[1]
        out = []
        for x, y, z in local:
            depth = -z
            safe = 1e-9 if abs(depth) < 1e-9 else depth
            u, v = float(fx * x / safe + cx), float(-fy * y / safe + cy)
            inside = -0.5 <= u <= self.width - 0.5 and -0.5 <= v <= self.height - 0.5
            out.append((u, v) if depth > 1e-6 and inside else None)
        return out if many else out[0]

    def ray(self, pixel):
        """(start, unit direction) in the world of the line of sight through pixel (x, y); a list of them for a list of pixels."""
        with _as_value_error():
            pixels, many = _pixels_given(pixel, self.cam)
        (fx, _, cx), (_, fy, cy) = self.K[0], self.K[1]
        u, v = pixels.T
        local = np.empty((len(u), 3))
        local[:, 0], local[:, 1], local[:, 2] = (u - cx) / fx, -(v - cy) / fy, -1.0
        world = local @ np.asarray(self.R, float).T
        rays = [(np.asarray(self.position, float).copy(), way) for way in world / np.linalg.norm(world, axis=1)[:, None]]
        return rays if many else rays[0]


@contextmanager
def _as_value_error():
    # these methods run in the cell, which knows a refused argument as a ValueError
    try:
        yield
    except BadRequest as refused:
        raise ValueError(str(refused)) from None


_PIXELS = "ray takes a pixel (x, y), a Projection, or a list of them or an (N, 2) array"


def _pixels_given(value, cam: str) -> tuple[np.ndarray, bool]:
    """The pixels a ray() call names, as an (N, 2) array, and whether they came as a list."""
    from .sight_reports import Projection, projected_pixel
    if isinstance(value, Projection):
        value = projected_pixel(value, cam)
    elif isinstance(value, (list, tuple)):
        value = [projected_pixel(item, cam) for item in value]
    try:
        pixels = np.asarray(value, float)
    except (TypeError, ValueError):
        raise BadRequest(_PIXELS) from None
    if pixels.size == 0:
        raise BadRequest("ray: the list of pixels is empty")
    many = pixels.ndim == 2
    if pixels.shape != (2,) and not (many and pixels.shape[1] == 2):
        raise BadRequest(_PIXELS)
    if not np.isfinite(pixels).all():
        raise BadRequest(_PIXELS)
    return pixels.reshape(-1, 2), many


@dataclass
class HoldReport:
    steps: int
    step_s: float = spec.ACTION_SECONDS  #: simulated seconds of one step
    status: RobotReport | None = field(default=None, repr=False)  #: robot.status() as the wait ended

    __repr__ = __str__ = _hold_text  # set in the class body, so the dataclass keeps it


@dataclass
class Pose:
    """Where a hand is and how it is turned: the grasp point (m) and pitch, yaw, roll (degrees)."""

    at: tuple[float, float, float]
    angles: tuple[float, float, float]


_START = "{} arm at the start: {} {} {}"


def _job_text(job: "JobInfo") -> str:
    starts = (_START.format(arm, job.point, xyz_text(pose.at), _angles_text(pose.angles)) for arm, pose in job.start.items())
    return "\n".join([f"Task: {job.instruction}", *starts])


@dataclass
class JobInfo:
    instruction: str
    start: dict[str, Pose]  #: arm -> its pose as the episode began
    point: str = "grasp point"  #: what the start poses place

    __repr__ = __str__ = _job_text  # set in the class body, so the dataclass keeps it
