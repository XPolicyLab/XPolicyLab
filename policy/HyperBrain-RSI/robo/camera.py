from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    name: str
    K: np.ndarray
    T_world_cam: np.ndarray
    width: int = 640
    height: int = 480

    @property
    def center(self):
        return self.T_world_cam[:3, 3]

    def project(self, points):
        p = np.atleast_2d(np.asarray(points, float))
        T_cam_world = np.linalg.inv(self.T_world_cam)
        pc = p @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
        uv = pc @ self.K.T
        return uv[:, :2] / uv[:, 2:3], pc[:, 2]

    def rays(self, pixels):
        uv = np.atleast_2d(np.asarray(pixels, float))
        d = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(self.K).T
        d = d @ self.T_world_cam[:3, :3].T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.repeat(self.center[None], len(uv), axis=0), d
