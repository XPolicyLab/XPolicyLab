"""release_supported jaw-spread seating; planar outline landmarks from a mask."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from knowin_agent.backends.base import ArmCommand, CameraFrame, StepOutcome
from knowin_agent.backends.mock import MockBackend
from knowin_agent.perception import geometry as geo
from knowin_agent.perception.outline import outline_on_plane
from knowin_agent.perception.types import Mask
from knowin_agent.program.api import ProgramAPI
from knowin_agent.runtime.engine import RobotRuntime


class _Seg:
    def __init__(self, masks: list[Mask] | None = None) -> None:
        self.masks = masks or []

    def segment(self, frame, query, *, min_score=0.4) -> list[Mask]:
        return [m for m in self.masks if m.score >= min_score and m.binary.shape == frame.shape]


class _PressedJawMock(MockBackend):
    """Clamped object whose jaws are pushed open once the flange descends below ``press_z``."""

    def __init__(self) -> None:
        super().__init__(step_limit=300)
        self.press_z: float | None = None
        self.object_width = 0.30
        self.spread = 0.03

    def _render_rgb(self, cam_name: str) -> np.ndarray:
        return np.full((480, 640, 3), 128, dtype=np.uint8)

    def step(self, commands: dict[str, ArmCommand]) -> StepOutcome:
        out = super().step(commands)
        st = self._last.arms["right"]
        eff = max(float(commands["right"].gripper), self.object_width)
        if self.press_z is not None and float(st.ee_pose.position[2]) < self.press_z and float(commands["right"].gripper) < 0.5:
            eff += self.spread
        self._last.arms["right"] = replace(st, gripper_opening=eff)
        return replace(out, observation=self._last)


def _api(backend, tmp_path: Path, seg: _Seg | None = None):
    rt = RobotRuntime(backend, segmenter=seg or _Seg(), depth_source=None, run_dir=tmp_path)
    return rt, ProgramAPI(rt, lambda _: None).namespace()


def test_probe_with_spread_jaws_stays_seated_while_clamped(tmp_path: Path) -> None:
    be = _PressedJawMock()
    rt, ns = _api(be, tmp_path)
    ns["move_to"]("right", [0.18, -0.18, 0.90], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns["set_gripper"]("right", 0.0, settle_steps=2)
    z0 = float(rt.obs.arms["right"].ee_pose.position[2])
    be.press_z = z0 - 0.008
    res = ns["release_supported"]("right", probe_support=True, probe_dz_m=0.026)
    assert res["status"] == "not_supported"
    assert res["lifted_back"] is False
    assert res["jaw_spread"] >= 0.012
    assert float(rt.obs.arms["right"].gripper_command) < 0.05
    assert float(rt.obs.arms["right"].ee_pose.position[2]) < z0 - 0.015


def test_probe_in_free_air_still_lifts_back(tmp_path: Path) -> None:
    be = _PressedJawMock()
    rt, ns = _api(be, tmp_path)
    ns["move_to"]("right", [0.18, -0.18, 0.90], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns["set_gripper"]("right", 0.0, settle_steps=2)
    z0 = float(rt.obs.arms["right"].ee_pose.position[2])
    res = ns["release_supported"]("right", probe_support=True, probe_dz_m=0.026)
    assert res["status"] == "not_supported"
    assert res["lifted_back"] is True
    assert abs(res["jaw_spread"]) < 0.012
    assert abs(float(rt.obs.arms["right"].ee_pose.position[2]) - z0) < 0.008


def _down_camera(w: int = 320, h: int = 240, f: float = 260.0) -> CameraFrame:
    cam = np.array([0.02, -0.05, 1.45])
    target = np.array([0.0, -0.10, 0.76])
    z_ax = (target - cam) / np.linalg.norm(target - cam)
    x_ax = np.cross(z_ax, np.array([0.0, 0.0, 1.0]))
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    t_cw = np.eye(4)
    t_cw[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
    t_cw[:3, 3] = cam
    k = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    return CameraFrame(name="head", rgb=np.full((h, w, 3), 90, dtype=np.uint8), intrinsics=k, extrinsics=t_cw)


def _plane_mask(frame: CameraFrame, plane_z: float, inside) -> np.ndarray:
    h, w = frame.shape
    vv, uu = np.mgrid[0:h, 0:w]
    o, d = geo.world_rays(frame.intrinsics, frame.extrinsics, uu.ravel().astype(float), vv.ravel().astype(float))
    pts, ok = geo.ray_plane_intersect(o, d, [0.0, 0.0, plane_z])
    return (ok & inside(pts[:, 0], pts[:, 1])).reshape(h, w)


def test_outline_recovers_rotated_rectangle_corners_and_inset_points() -> None:
    frame = _down_camera()
    z = 0.76
    c, ang = np.array([0.0, -0.10]), np.radians(20.0)
    ax, ay = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])

    def inside(x, y):
        rel = np.column_stack([x, y]) - c
        return (np.abs(rel @ ax) <= 0.15) & (np.abs(rel @ ay) <= 0.09)

    out = outline_on_plane(_plane_mask(frame, z, inside), frame.intrinsics, frame.extrinsics, z, max_corners=4, inset_m=0.02)
    assert len(out["corners"]) == 4
    truth = [c + sx * 0.15 * ax + sy * 0.09 * ay for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    for t in truth:
        assert min(np.linalg.norm(np.array(k["xyz"][:2]) - t) for k in out["corners"]) < 0.01
    for k in out["corners"]:
        assert abs(k["interior_angle_deg"] - 90.0) < 8.0
        assert k["inset_in_mask"] is True
        assert np.linalg.norm(np.array(k["inset_xyz"][:2]) - c) < np.linalg.norm(np.array(k["xyz"][:2]) - c)
    box = out["oriented_box"]
    assert abs(box["length_m"] - 0.30) < 0.012 and abs(box["width_m"] - 0.18) < 0.012
    assert abs(((box["long_axis_deg"] - 20.0 + 90.0) % 180.0) - 90.0) < 3.0
    assert out["solidity"] > 0.9
    assert abs(out["extremes"]["0"]["xyz"][0] - max(t[0] for t in truth)) < 0.01


def test_outline_of_concave_shape_reports_low_solidity_and_convex_corners() -> None:
    frame = _down_camera()
    z = 0.76

    def inside(x, y):
        body = (np.abs(x) <= 0.06) & (y >= -0.20) & (y <= -0.02)
        arms = (np.abs(x) <= 0.18) & (y >= -0.06) & (y <= -0.02)
        return body | arms

    out = outline_on_plane(_plane_mask(frame, z, inside), frame.intrinsics, frame.extrinsics, z, max_corners=6)
    assert out["solidity"] < 0.8
    xs = sorted(k["xyz"][0] for k in out["corners"])
    assert xs[0] < -0.16 and xs[-1] > 0.16


def test_outline_landmarks_tool_annotates_and_remembers(tmp_path: Path) -> None:
    be = MockBackend()
    frame = be.observe().cameras["head"]
    z = 0.765
    mask = _plane_mask(frame, z, lambda x, y: (np.abs(x - 0.0) <= 0.10) & (np.abs(y + 0.12) <= 0.07))
    assert mask.sum() > 200
    vv, uu = np.nonzero(mask)
    seg = _Seg([Mask(binary=mask, score=0.9, box_xyxy=(uu.min(), vv.min(), uu.max(), vv.max()), label="sheet")])
    rt, ns = _api(be, tmp_path, seg)
    res = ns["outline_landmarks"]("sheet", plane_z=z, max_corners=4, remember_prefix="sheet")
    assert res["status"] == "outlined" and len(res["corners"]) == 4
    assert len(rt.pop_pending_images()) == 1
    ref = rt.memory.resolve_xyz("sheet_i0")
    assert np.allclose(ref, res["corners"][0]["inset_xyz"], atol=1e-4)
    assert rt.tick == 0
