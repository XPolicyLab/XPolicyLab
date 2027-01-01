"""Pinhole models of the head camera and the two wrist cameras, posed in world coordinates.

A pixel is addressed as (column, row), and (0, 0) is the middle of the top-left pixel.  A camera looks along its own -z with +y up.
The head camera never moves.  Each wrist camera is carried by its arm, so it is rebuilt from the arm reading of the picture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..calls.state_reports import CameraReport
from ..core import spec
from ..core.faults import BadRequest
from ..core.frames import axis_rotation, fixed_axis_rotation, make_pose
from ..core.observation import CAMERA_NAMES, Frame
from ..core.scene_facts import SIDES

# the camera facts and their RoboDojo sources are in core/spec.py (camera_config.yml, camera_manager.py)
PICTURE_W, PICTURE_H = spec.PICTURE_W, spec.PICTURE_H
HEAD_PIXELS, WRIST_PIXELS = spec.HEAD_FOCAL_PX, spec.WRIST_FOCAL_PX  #: focal lengths

# the wrist camera's mount, from RoboDojo:
#: URDF:210-213 joint hand_to_camera_mount: link6 -> camera_base, xyz (0.057, 0, 0), rpy (0, 0, -3.1416)
CAMERA_MOUNT_XYZ, CAMERA_MOUNT_RPY = (0.057, 0.0, 0.0), (0.0, 0.0, -3.1416)
#: URDF:224-227 joint camera_joint: camera_base -> camera, xyz (-0.0275, 0, 0.05), rpy (0, 0.3491, pi)
CAMERA_JOINT_XYZ, CAMERA_JOINT_RPY = (-0.0275, 0.0, 0.05), (0.0, 0.3491, math.pi)
#: Assets/Robots/x5/robot_config.yml:20-27: the camera prim on link "camera", pos [0, 0, 0.001], ori [0, -80, -90] (degrees).
#: robot_manager.py:438-449 hands them on; camera_manager.py:415-431 sets the prim's local pose to that position and
#: euler_angles_to_quat(ori, degrees=True) (utils/rotations.py:6-38: extrinsic=False -> scipy "XYZ", intrinsic x then y then
#: z, i.e. R = Rx Ry Rz); the Camera inside it sits at the identity in USD camera axes (env_cfg/camera/template.py:29 PINHOLE,
#: camera_manager.py:322-326 set_local_pose(..., "usd")): it looks along its -z with +y up, as PinholeCamera does.
CAMERA_PRIM_POS, CAMERA_PRIM_EULER_DEG = (0.0, 0.0, 0.001), (0.0, -80.0, -90.0)


def _intrinsic_xyz(degrees) -> np.ndarray:
    """rotation of intrinsic x-y-z Euler angles (degrees): Rx Ry Rz."""
    rx, ry, rz = (axis_rotation(axis, math.radians(float(angle))) for axis, angle in enumerate(degrees))
    out = rx
    for turn in (ry, rz):
        out = out @ turn
    return out


#: wrist camera -> wrist frame (link6): the chain above; looks 30 deg below the pointing axis, at (0.0848, 0, 0.0509)
WRIST_OFFSET = (make_pose(fixed_axis_rotation(*CAMERA_MOUNT_RPY), CAMERA_MOUNT_XYZ)
                @ make_pose(fixed_axis_rotation(*CAMERA_JOINT_RPY), CAMERA_JOINT_XYZ)
                @ make_pose(_intrinsic_xyz(CAMERA_PRIM_EULER_DEG), CAMERA_PRIM_POS))


#: head camera-to-world pose: at HEAD_POSITION, HEAD_TILT_DEG below level (core/spec.py, from RoboDojo camera_config.yml)
HEAD_AT = spec.look_down_pose(spec.HEAD_POSITION, spec.HEAD_TILT_DEG)
Ray = tuple[np.ndarray, np.ndarray]  #: a start and a unit direction, in the world


@dataclass
class PinholeCamera:
    name: str
    focal: float
    pose: np.ndarray  #: camera-to-world
    width: int = PICTURE_W
    height: int = PICTURE_H
    #: intrinsic matrix, where reported; else fx = fy = focal and the axis goes through the middle of the picture
    k: np.ndarray | None = field(default=None, kw_only=True)

    def __post_init__(self):
        self.k = None if self.k is None else np.asarray(self.k, float)

    def _intrinsic(self, row: int, column: int, otherwise: float) -> float:
        return otherwise if self.k is None else float(self.k[row, column])

    @property
    def fx(self) -> float:
        return self._intrinsic(0, 0, self.focal)

    @property
    def fy(self) -> float:
        return self._intrinsic(1, 1, self.focal)

    @property
    def cx(self) -> float:
        return self._intrinsic(0, 2, (self.width - 1) / 2.0)

    @property
    def cy(self) -> float:
        return self._intrinsic(1, 2, (self.height - 1) / 2.0)

    @property
    def position(self) -> np.ndarray:
        return self._pose_column(3)

    @property
    def axis(self) -> np.ndarray:
        """Where it looks (unit vector)."""
        return -self._pose_column(2)

    def in_camera(self, points) -> np.ndarray:
        rotation, origin = self.pose[:3, :3], self.position
        return (np.asarray(points, float).reshape(-1, 3) - origin) @ rotation

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Map world points to (N, 2) pixel coordinates plus an (N,) depth along the view; zero or negative depth means the
        point is behind the lens."""
        x, y, z = self.in_camera(points).T
        lens = np.where(np.abs(z) < 1e-9, 1e-9, -z)  # the depth, kept finite for points on the lens plane
        return np.column_stack([self.fx * x / lens + self.cx, -self.fy * y / lens + self.cy]), -z

    def holds(self, x: float, y: float) -> bool:
        across = -0.5 <= x <= self.width - 0.5
        return across and _on_axis(y, self.height)

    def _pose_column(self, k):
        return self.pose[:3, k]

    def pixel(self, point) -> tuple[float, float] | None:
        """Locate one world point in the image as (x, y); None if this camera cannot show it (behind the lens or beyond
        the borders)."""
        pixels, depth = self.project(point)
        x, y = float(pixels[0, 0]), float(pixels[0, 1])
        return (x, y) if depth[0] > 1e-6 and self.holds(x, y) else None

    def rays(self, pixels) -> np.ndarray:
        """For (N, 2) pixels, the unit-length world vectors pointing from the camera through each of them."""
        u, v = np.asarray(pixels, float).reshape(-1, 2).T
        world = self.local_rays(u, v) @ self.pose[:3, :3].T
        return world / np.linalg.norm(world, axis=1)[:, None]

    def local_rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Camera-frame directions (N, 3) through the pixels at columns ``u`` and rows ``v``, scaled to z = -1."""
        out = np.empty((len(u), 3))
        out[:, 0] = (u - self.cx) / self.fx
        out[:, 1] = -(v - self.cy) / self.fy
        out[:, 2] = -1.0
        return out

    def ray(self, pixel) -> Ray:
        way = self.rays([pixel])[0]
        return self.position.copy(), way

    def on_plane(self, pixels, z: float) -> np.ndarray:
        """Intersect each pixel's ray with the horizontal plane at height z; rows stay NaN when the ray points away from it or
        runs parallel to it."""
        directions = self.rays(pixels)
        start = self.position
        return start + directions * _plane_reach(z - start[2], directions[:, 2])[:, None]

    def report(self) -> CameraReport:
        intrinsics = [[float(self.fx), 0.0, float(self.cx)], [0.0, float(self.fy), float(self.cy)], [0.0, 0.0, 1.0]]
        return CameraReport(self.name, self.width, self.height, intrinsics, [list(map(float, row)) for row in self.pose[:3, :3]],
                            tuple(map(float, self.position)))


def wrist_camera_pose(flange: np.ndarray) -> np.ndarray:
    pose = np.asarray(flange, float)
    return np.matmul(pose, WRIST_OFFSET)


def cameras_of(frame: Frame) -> dict[str, PinholeCamera]:
    """Build all three camera models for the moment a frame's pictures were captured."""
    arms = frame.arms_in_pictures
    wrists = {f"{side}_wrist": wrist_camera_pose(arms[side].flange) for side in SIDES}
    return {"head": PinholeCamera("head", HEAD_PIXELS, HEAD_AT.copy()),
            **{name: PinholeCamera(name, WRIST_PIXELS, pose) for name, pose in wrists.items()}}


_SHORT = {"left": "left_wrist", "right": "right_wrist"}


def known_camera(cam) -> str:
    if isinstance(cam, str):
        name = _SHORT.get(cam, cam)
        if name in CAMERA_NAMES:
            return name
    raise BadRequest(_no_camera(cam))


def _no_camera(cam) -> str:
    return f"camera {cam!r} does not exist; the names are {', '.join(CAMERA_NAMES)}"


def meet_rays(start1, way1, start2, way2) -> tuple[np.ndarray, float, float]:
    """Where two rays come closest: the point midway, how far apart they pass (m), and the angle between them (degrees)."""
    arrays = [np.asarray(v, float) for v in (start1, way1, start2, way2)]
    starts, ways = arrays[0::2], arrays[1::2]
    gram, toward = _gram(ways, starts[0] - starts[1])
    near = [start + along * way for start, along, way in zip(starts, _closest(gram, toward), ways)]
    aa, ab, bb = gram
    return (near[0] + near[1]) / 2.0, float(np.linalg.norm(near[0] - near[1])), _acos_degrees(float(ab / math.sqrt(aa * bb)))


def _gram(ways, between):
    # each direction with itself and with the other, then each with the gap between the starts
    first, second = ways
    return (first @ first, first @ second, second @ second), tuple(way @ between for way in ways)


def _closest(gram, toward):
    # how far along each line its point nearest the other line lies; for parallel lines, the first start's foot
    aa, ab, bb = gram
    ac, bc = toward
    spread = aa * bb - ab * ab
    if abs(spread) < 1e-12:
        return 0.0, bc / bb
    return (ab * bc - bb * ac) / spread, (aa * bc - ab * ac) / spread


def _acos_degrees(cosine: float) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _on_axis(at, count) -> bool:
    # from pixel 0's outer edge to the last pixel's outer edge
    return -0.5 <= at <= count - 0.5


def _plane_reach(rise, climb: np.ndarray) -> np.ndarray:
    # how far along each ray the plane lies, rise / climb, kept only where it is ahead
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = rise / climb
    return _keep_ahead(reach)


def _keep_ahead(reach: np.ndarray) -> np.ndarray:
    # distances along rays: NaN, in place, where the ray never gets there (behind, parallel, or not finite)
    reach[~(np.isfinite(reach) & (reach > 0))] = np.nan
    return reach
