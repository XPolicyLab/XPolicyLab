from pathlib import Path

import cv2
import numpy as np

from robo import kinematics
from robo.calib import pose_matrix

ARMS = ("left", "right")
LINKS = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "camera_base", "camera", "link7", "link8")
WRIST = ("link6", "camera_base", "camera", "link7", "link8")
OWN = ("link7", "link8")
FINGER_SIGN = {"link7": 1.0, "link8": -1.0}
NEAR = 0.005

_data = np.load(Path(__file__).with_name("arx_x5") / "pieces.npz")
PIECES = {link: (_data[f"{link}_verts"].astype(float), _data[f"{link}_splits"]) for link in LINKS}


def finger_travel(command):
    return float(np.clip(command * 0.054 - 0.01, 0.0, kinematics.FINGER_MAX))


def link_poses(state, arm, sweep=True):
    q = np.asarray(state[f"{arm}_arm_joint_state"], float).reshape(-1)[:6]
    finger = finger_travel(float(np.asarray(state[f"{arm}_ee_joint_state"], float).reshape(-1)[0]))
    frames = kinematics.fk(arm, q, finger)
    if state.get(f"{arm}_ee_pose") is not None:
        fix = pose_matrix(state[f"{arm}_ee_pose"]) @ np.linalg.inv(frames["link6"])
        for link in WRIST:
            frames[link] = fix @ frames[link]
    poses = {link: frames[link] for link in LINKS}
    if sweep:
        y = frames["link6"][:3, 1]
        for link, sign in FINGER_SIGN.items():
            T = poses[link].copy()
            T[:3, 3] += sign * (kinematics.FINGER_MAX - finger) * y
            poses[link + "_open"] = T
    return poses


def _clip_near(pc, near=NEAR):
    front, back = pc[pc[:, 2] >= near], pc[pc[:, 2] < near]
    t = (near - back[:, None, 2]) / (front[None, :, 2] - back[:, None, 2])
    cross = back[:, None] + t[..., None] * (front[None] - back[:, None])
    return np.r_[front, cross.reshape(-1, 3)]


def draw(mask, cam, T, link, T_open=None):
    verts, splits = PIECES[link]
    Tcw = np.linalg.inv(cam.T_world_cam)
    M = Tcw @ T
    pc = verts @ M[:3, :3].T + M[:3, 3]
    if T_open is not None:
        M2 = Tcw @ T_open
        pc2 = verts @ M2[:3, :3].T + M2[:3, 3]
    h, w = mask.shape
    for i, piece in enumerate(np.split(pc, splits)):
        if T_open is not None:
            piece = np.r_[piece, np.split(pc2, splits)[i]]
        z = piece[:, 2]
        if (z < NEAR).all():
            continue
        if (z < NEAR).any():
            piece = _clip_near(piece)
        uv = piece @ cam.K.T
        uv = uv[:, :2] / uv[:, 2:3]
        if (uv[:, 0].max() < 0 or uv[:, 1].max() < 0 or uv[:, 0].min() > w - 1 or uv[:, 1].min() > h - 1):
            continue
        hull = cv2.convexHull(np.clip(uv, -1e4, 1e4).astype(np.float32))[:, 0]
        cv2.fillConvexPoly(mask, np.round(hull * 16).astype(np.int32), 1, cv2.LINE_8, shift=4)


def robot_masks(state, cameras, sweep=True, margin_px=0):
    poses = {arm: link_poses(state, arm, sweep) for arm in ARMS}
    out = {}
    for name, cam in cameras.items():
        mask = np.zeros((cam.height, cam.width), np.uint8)
        for arm in ARMS:
            links = OWN if name == arm else LINKS
            for link in links:
                draw(mask, cam, poses[arm][link], link, poses[arm].get(link + "_open"))
        if margin_px:
            k = 2 * int(margin_px) + 1
            mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
        out[name] = mask.astype(bool)
    return out
