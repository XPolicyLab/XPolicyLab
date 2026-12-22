"""X5 static pinholes and USD-to-optical camera mounts."""
import numpy as np
from scipy.spatial.transform import Rotation

from twin_rua.services.environment.snapshots import CameraFrame
from .kinematics import transform

CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
_OPTICAL_FROM_USD = np.diag([1., -1., -1., 1.])


def _mount(position, degrees):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("XYZ", degrees, degrees=True).as_matrix()
    matrix[:3, 3] = position
    return matrix @ _OPTICAL_FROM_USD


_HEAD = _mount([0., -.41, 1.308], [30., 0., 0.])


def wrist_mount(joints, camera):
    base = np.asarray(joints["hand_to_camera_mount"]["T_parent_from_joint"])
    lens = np.asarray(joints["camera_joint"]["T_parent_from_joint"])
    return base @ lens @ _mount(camera["pos"], camera["ori"])


def camera_frame(obs, name, link6_from_optical):
    rgb = obs["vision"]["cam_" + name]["color"]
    height, width = rgb.shape[:2]
    if name == "head":
        focal = width * (10. / 22.212)
        extrinsic = _HEAD
    else:
        pose = obs["state"][name.removesuffix("_wrist") + "_ee_pose"]
        extrinsic = transform(pose[:3], pose[3:]) @ link6_from_optical
        focal = width * (13. / 20.955)
    intrinsic = np.array([[focal, 0., width / 2 - .5], [0., focal, height / 2 - .5], [0., 0., 1.]])
    return CameraFrame(rgb, intrinsic_K=intrinsic, T_world_from_optical=extrinsic, calibration={
        "status": "valid", "source": "static_pinhole_calibration", "pixel_coordinates": "integer_pixel_centers",
        "render_resolution": [width, height], "tiled": False,
    })
