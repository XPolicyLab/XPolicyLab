"""Offline tests for USD square-pixel head optics, exact Euclidean inward polygon hull,
batch-0-safe epipolar stereo matching, multi-camera scene cache invalidation, and clean cavity analysis."""

from __future__ import annotations

import math
import numpy as np

from knowin_agent.backends.base import ArmState, CameraFrame, Observation
from knowin_agent.backends.robodojo.optics import rig_calibration
from knowin_agent.core.se3 import Pose, rot_x, rot_y, rot_z
from knowin_agent.perception.geometry import convex_hull_2d, fit_plane, points_in_convex_hull, triangulate_rays
from knowin_agent.perception.perceiver import Perceiver
from knowin_agent.perception.recess import inspect_cavity
from knowin_agent.perception.stereo import stereo_tie_points
from knowin_agent.perception.types import Mask


def _pose(xyz, yaw=0.0, pitch=90.0, roll=0.0) -> Pose:
    return Pose.from_rot_pos(rot_z(yaw) @ rot_y(pitch) @ rot_x(roll), xyz)


def test_usd_square_pixel_head_intrinsics():
    p0 = _pose([-0.25, -0.1, 0.95], yaw=0.0, pitch=90.0, roll=0.0)
    p1 = _pose([0.25, -0.1, 0.95], yaw=0.0, pitch=90.0, roll=0.0)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    cals = rig_calibration(
        {"left": p0, "right": p1},
        {"cam_head": rgb, "cam_left_wrist": rgb, "cam_right_wrist": rgb},
    )
    k_head = cals["cam_head"].intrinsics
    expected_f = 640.0 * 10.0 / 22.212
    assert abs(k_head[0, 0] - expected_f) < 1e-6
    assert abs(k_head[1, 1] - expected_f) < 1e-6
    assert abs(k_head[0, 0] - k_head[1, 1]) < 1e-9

    # Table back edge (0, 0.50, 0.765) must project near v ~= 79 px.
    ext = cals["cam_head"].extrinsics
    t_cam_world = np.linalg.inv(ext)
    pt_cam = t_cam_world[:3, :3] @ np.array([0.0, 0.50, 0.765]) + t_cam_world[:3, 3]
    uv = k_head @ (pt_cam / pt_cam[2])
    assert 75.0 <= uv[1] <= 83.0, f"projected v={uv[1]}"


def test_points_in_convex_hull_exact_euclidean_inward_margin():
    # Wide 100x100 square: old cross-product formula scaled by edge length 100x!
    square = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]], dtype=np.float64)
    hull = convex_hull_2d(square)
    pts = np.array(
        [
            [50.0, 50.0],  # deep interior -> True
            [50.0, 0.1],   # 0.1 px from edge -> MUST be False for margin=-1.5
            [50.0, 1.4],   # 1.4 px from edge -> False for margin=-1.5
            [50.0, 1.6],   # 1.6 px from edge -> True for margin=-1.5
            [-0.5, 50.0],  # outside -> False
        ],
        dtype=np.float64,
    )
    inside = points_in_convex_hull(hull, pts, margin=-1.5)
    assert inside.tolist() == [True, False, False, True, False]

    # Margin = +1.0 expands outward by 1.0 px.
    expanded = points_in_convex_hull(hull, np.array([[-0.5, 50.0], [-1.5, 50.0]]), margin=1.0)
    assert expanded.tolist() == [True, False]


def _render_textured_plane_frame(name: str, cam_pos: np.ndarray, look_at: np.ndarray, z_plane: float, w: int = 160, h: int = 120) -> CameraFrame:
    f = 160.0
    k = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    fwd = look_at - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    ext = np.eye(4)
    ext[:3, 0] = right
    ext[:3, 1] = down
    ext[:3, 2] = fwd
    ext[:3, 3] = cam_pos

    # Project every pixel onto z = z_plane and evaluate a multi-frequency non-periodic texture
    # only on the right half (x > 0.0), keeping the left half blank so batch 0 has 0 matches!
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dirs_cam = np.stack([(us - w / 2.0) / f, (vs - h / 2.0) / f, np.ones_like(us)], axis=-1)
    dirs_w = dirs_cam @ ext[:3, :3].T
    t = (z_plane - cam_pos[2]) / dirs_w[..., 2]
    xw = cam_pos[0] + t * dirs_w[..., 0]
    yw = cam_pos[1] + t * dirs_w[..., 1]

    # Rich non-repeating procedural texture on xw > 0.02, completely flat gray on xw <= 0.02
    tex = (
        128.0
        + 45.0 * np.sin(47.0 * xw + 31.0 * yw + 5.0 * xw * yw)
        + 40.0 * np.cos(73.0 * yw - 29.0 * xw + 80.0 * xw * xw)
        + 30.0 * np.sin(113.0 * (xw + 0.3) * (yw - 0.1))
    )
    tex = np.where(xw > 0.02, tex, 128.0)
    gray = np.clip(tex, 0, 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    return CameraFrame(name=name, rgb=rgb, intrinsics=k, extrinsics=ext)


def test_stereo_tie_points_survives_empty_first_batch_and_hits_exact_plane():
    z_true = 0.78
    f_head = _render_textured_plane_frame("head", np.array([0.0, -0.35, 1.35]), np.array([0.0, 0.0, z_true]), z_true)
    f_wrist = _render_textured_plane_frame("right", np.array([0.22, -0.22, 1.18]), np.array([0.06, 0.0, z_true]), z_true)
    rows, cols, depths, pts = stereo_tie_points(f_head, [f_wrist], target_count=12, max_candidates=64, batch_size=8)
    assert len(pts) >= 4, f"expected stereo matches from textured half even if early batch empty, got {len(pts)}"
    assert np.median(np.abs(pts[:, 2] - z_true)) < 0.008
    assert np.all(depths > 0.2)


def test_perceiver_scene_cache_invalidates_when_companion_wrist_moves():
    class CountingDepth:
        def __init__(self) -> None:
            self.calls = 0

        def depth(self, frame: CameraFrame) -> np.ndarray:
            self.calls += 1
            return np.full(frame.shape, 0.65, dtype=np.float64)

    class DummySeg:
        def segment(self, frame: CameraFrame, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Mask]:
            h, w = frame.shape
            m = np.zeros((h, w), dtype=bool)
            m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
            return [Mask(binary=m, score=0.95, box_xyxy=(w / 4, h / 4, 3 * w / 4, 3 * h / 4), label=text)]

    z_true = 0.78
    head = _render_textured_plane_frame("head", np.array([0.0, -0.35, 1.35]), np.array([0.0, 0.0, z_true]), z_true)
    wrist1 = _render_textured_plane_frame("right", np.array([0.22, -0.22, 1.18]), np.array([0.06, 0.0, z_true]), z_true)
    wrist2 = _render_textured_plane_frame("right", np.array([0.14, -0.18, 1.12]), np.array([0.04, 0.0, z_true]), z_true)

    arm = ArmState(ee_pose=_pose([0, 0, 1]), joints=np.zeros(6), gripper_command=1.0, gripper_opening=1.0)
    obs1 = Observation(tick=0, arms={"left": arm, "right": arm}, cameras={"head": head, "right": wrist1})
    obs2 = Observation(tick=1, arms={"left": arm, "right": arm}, cameras={"head": head, "right": wrist2})

    dep = CountingDepth()
    perc = Perceiver(DummySeg(), dep, table_z=z_true)
    _, meta1 = perc.calibrated_scene_depth(obs1, head)
    _, meta1_cached = perc.calibrated_scene_depth(obs1, head)
    assert dep.calls == 1 and meta1 == meta1_cached

    # Companion wrist moved even though head image is identical -> cache MUST recompute!
    _, _ = perc.calibrated_scene_depth(obs2, head)
    assert dep.calls == 2


def test_clean_inspect_cavity_reports_interior_and_floor_observable():
    class HollowBinSeg:
        def segment(self, frame: CameraFrame, text: str, *, min_score: float = 0.45, max_masks: int = 16) -> list[Mask]:
            h, w = frame.shape
            m = np.zeros((h, w), dtype=bool)
            m[20:100, 30:130] = True
            return [Mask(binary=m, score=0.92, box_xyxy=(30, 20, 130, 100), label=text)]

    class HollowBinDepth:
        def depth(self, frame: CameraFrame) -> np.ndarray:
            h, w = frame.shape
            z = np.full((h, w), 0.70, dtype=np.float64)
            # Rim closer to camera (z=0.58), recessed interior deeper (z=0.68)
            z[20:100, 30:130] = 0.58
            z[32:88, 45:115] = 0.68
            return z

    head = _render_textured_plane_frame("head", np.array([0.0, 0.0, 1.45]), np.array([0.0, 0.0, 0.75]), 0.75)
    arm = ArmState(ee_pose=_pose([0, 0, 1]), joints=np.zeros(6), gripper_command=1.0, gripper_opening=1.0)
    obs = Observation(tick=0, arms={"left": arm, "right": arm}, cameras={"head": head})

    perc = Perceiver(HollowBinSeg(), HollowBinDepth(), table_z=0.75)
    res = inspect_cavity(perc, obs, "open box", camera="head")
    assert res["status"] == "measured"
    assert res["floor_observable"] is True
    assert res["depth_m"] > 0.03
    assert "center_xyz" in res and len(res["center_xyz"]) == 3
