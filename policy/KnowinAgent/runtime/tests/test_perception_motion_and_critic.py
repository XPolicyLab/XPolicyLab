"""Unit tests for perception, self-occlusion, swept clearance, motion, and visual tools."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from knowin_agent.agents.context import live_camera_images_b64
from knowin_agent.backends.base import ArmCommand, CameraFrame, Observation
from knowin_agent.backends.mock import MockBackend
from knowin_agent.core.se3 import Pose
from knowin_agent.perception import geometry as geo
from knowin_agent.perception.demo_video import _changed_roi_crop, _changed_roi_crops, _compose_roi_panel
from knowin_agent.perception.perceiver import Perceiver
from knowin_agent.perception.self_occlusion import pixel_on_robot, project_self_occlusion_mask
from knowin_agent.perception.types import Mask
from knowin_agent.program.api import ProgramAPI
from knowin_agent.robot_model.arx_x5 import ArxModel, gripper_orientation
from knowin_agent.runtime.engine import RobotRuntime


class _FakeSegmenter:
    def __init__(self, masks_by_cam: dict[str, list[Mask]]) -> None:
        self._masks = masks_by_cam

    def segment(self, frame: CameraFrame, query: str, *, min_score: float = 0.4) -> list[Mask]:
        return [m for m in self._masks.get(frame.name, []) if m.score >= min_score]


class _FakeDepth:
    def __init__(self, depth_by_cam: dict[str, np.ndarray]) -> None:
        self._depths = depth_by_cam

    def depth(self, frame: CameraFrame) -> np.ndarray:
        return self._depths[frame.name].copy()


def _make_cam_frame(
    name: str,
    cam_pos: np.ndarray,
    target: np.ndarray,
    *,
    w: int = 160,
    h: int = 120,
    f: float = 120.0,
    rgb: np.ndarray | None = None,
) -> CameraFrame:
    z_ax = target - cam_pos
    z_ax /= np.linalg.norm(z_ax)
    up = np.array([0.0, 0.0, 1.0])
    x_ax = np.cross(z_ax, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    t_cw = np.eye(4, dtype=np.float64)
    t_cw[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
    t_cw[:3, 3] = cam_pos
    intr = np.array(
        [[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    img = np.full((h, w, 3), 120, dtype=np.uint8) if rgb is None else rgb
    return CameraFrame(name=name, rgb=img, intrinsics=intr, extrinsics=t_cw)


def test_analytical_self_occlusion_mask_covers_projected_links_and_detects_robot_pixels() -> None:
    backend = MockBackend()
    obs = backend.observe()
    model = ArxModel()
    head = obs.cameras["head"]
    mask = project_self_occlusion_mask(model, obs, head)
    assert mask.shape == head.shape
    assert int(mask.sum()) > 100

    # Projected grasp point of left arm must lie inside the analytical self-occlusion mask.
    gp_left = model.grasp_pose_from_flange(obs.arms["left"].ee_pose).position
    uv, z = geo.project_world_points(head.intrinsics, head.extrinsics, gp_left.reshape(1, 3))
    assert float(z[0]) > 0.05
    u, v = float(uv[0, 0]), float(uv[0, 1])
    if 0 <= u < head.shape[1] and 0 <= v < head.shape[0]:
        assert pixel_on_robot(model, obs, head, u, v)


def test_multiview_reprojection_depth_shift_and_tail_carving_on_smooth_object() -> None:
    # Smooth 3D cube centered at (0.0, 0.0, 0.80) with top at z=0.84, table_z=0.765.
    table_z = 0.765
    f_head = _make_cam_frame("head", np.array([0.0, -0.45, 1.30]), np.array([0.0, 0.0, 0.80]))
    f_wrist = _make_cam_frame("right_wrist", np.array([0.28, -0.10, 1.02]), np.array([0.0, 0.0, 0.80]))

    # Sample true 3D points on top of a 6x6 cm block at z=0.84.
    gx, gy = np.meshgrid(np.linspace(-0.03, 0.03, 15), np.linspace(-0.03, 0.03, 15))
    pts_true = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.84)])

    # Project true object into both views to form exact SAM3 silhouettes.
    uv_h, z_h = geo.project_world_points(f_head.intrinsics, f_head.extrinsics, pts_true)
    uv_w, _ = geo.project_world_points(f_wrist.intrinsics, f_wrist.extrinsics, pts_true)

    h, w = f_head.shape
    mask_h = np.zeros((h, w), dtype=bool)
    depth_h = np.full((h, w), 0.70, dtype=np.float64)
    # Inject a deliberate +0.025 m monocular depth bias on the smooth object!
    for (u, v), zi in zip(uv_h, z_h):
        ci, ri = int(round(u)), int(round(v))
        if 1 <= ri < h - 1 and 1 <= ci < w - 1:
            mask_h[ri - 1 : ri + 2, ci - 1 : ci + 2] = True
            depth_h[ri - 1 : ri + 2, ci - 1 : ci + 2] = float(zi) + 0.025

    mask_w = np.zeros((h, w), dtype=bool)
    for u, v in uv_w:
        ci, ri = int(round(u)), int(round(v))
        if 1 <= ri < h - 1 and 1 <= ci < w - 1:
            mask_w[ri - 1 : ri + 2, ci - 1 : ci + 2] = True

    def _box(m: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.nonzero(m)
        return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    seg = _FakeSegmenter(
        {
            "head": [Mask(label="block", score=0.95, binary=mask_h, box_xyxy=_box(mask_h))],
            "right_wrist": [Mask(label="block", score=0.92, binary=mask_w, box_xyxy=_box(mask_w))],
        }
    )
    # Make table pixels match exact planar depth so _table_scale gives scale=1.0 cleanly.
    cols_g, rows_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays_w = geo.camera_rays(f_head.intrinsics, cols_g.ravel(), rows_g.ravel()) @ f_head.extrinsics[:3, :3].T
    z_table = ((table_z - f_head.extrinsics[2, 3]) / rays_w[:, 2]).reshape(h, w)
    depth_full = np.where(mask_h, depth_h, z_table)
    depth_src = _FakeDepth({"head": depth_full, "right_wrist": np.full((h, w), 0.35)})

    obs = Observation(tick=0, obs_id="mv0", arms={}, cameras={"head": f_head, "right_wrist": f_wrist})
    perceiver = Perceiver(segmenter=seg, depth_source=depth_src, table_z=table_z)

    pose_1v = perceiver.locate(obs, "block", camera="head", stereo_refine=False, multiview_carve=False)
    pose_2v = perceiver.locate(obs, "block", camera="head", stereo_refine=False, multiview_carve=True)

    # Single view has ~18 mm bias from +0.025 m optical depth offset; 2-view carving recovers within 5 mm!
    assert abs(pose_1v.top_z - 0.84) > 0.010
    assert pose_2v.meta["views_confirmed"] == 2
    assert abs(pose_2v.top_z - 0.84) < 0.006


def test_locate_all_measures_multiple_instances_left_to_right_with_overlay(tmp_path: Path) -> None:
    backend = MockBackend()
    obs = backend.observe()
    h, w = obs.cameras["head"].shape
    m_left = np.zeros((h, w), dtype=bool)
    m_right = np.zeros((h, w), dtype=bool)
    m_left[200:240, 140:180] = True
    m_right[200:240, 420:460] = True
    seg = _FakeSegmenter(
        {
            "head": [
                Mask(label="cup", score=0.91, binary=m_right, box_xyxy=(420, 200, 460, 240)),
                Mask(label="cup", score=0.88, binary=m_left, box_xyxy=(140, 200, 180, 240)),
            ]
        }
    )
    rt = RobotRuntime(backend, segmenter=seg, depth_source=None, run_dir=tmp_path)
    res = rt.locate_all("cup", camera="head", annotate=True, remember_prefix="cup")
    assert res["status"] == "located"
    assert res["count"] == 2
    # Sorted left-to-right despite reverse segmenter order.
    assert res["instances"][0]["pixel"][0] < res["instances"][1]["pixel"][0]
    assert len(rt.pop_pending_images()) == 1


def test_scene_ledger_swept_held_envelope_and_motion_contact_telemetry() -> None:
    from knowin_agent.backends.base import StepOutcome

    class _ZBlockedBackend(MockBackend):
        """Simulates a physical surface stop at flange z >= 1.02 during downward motion."""

        def step(self, commands: dict[str, ArmCommand]) -> StepOutcome:
            out = super().step(commands)
            st = out.observation.arms["right"]
            if st.ee_pose.position[2] < 1.02:
                # Hold z fixed at 1.02 to simulate physical support stop from below.
                q_prev = self._joints["right"].copy()
                clamped_p = st.ee_pose.position.copy()
                clamped_p[2] = 1.02
                sol, _, _ = self.model.ik("right", Pose(clamped_p, st.ee_pose.quaternion), seed=q_prev, check_surface=False)
                if sol is not None:
                    self._joints["right"] = sol
                    self._last = self._render_obs()
                    return StepOutcome(observation=self._last, episode_over=out.episode_over, reason=out.reason)
            return out

    backend = _ZBlockedBackend()
    rt = RobotRuntime(backend, segmenter=_FakeSegmenter({}), depth_source=None)
    # Record a tall neighbor obstacle in SceneLedger and verify swept clearance accounts for held hang!
    rt.ledger.record("neighbor", np.array([0.05, -0.10, 0.82]), length_m=0.06, width_m=0.06, top_z=0.88, min_z=0.765)
    chk_empty = rt.ledger.check_swept_path(
        [np.array([-0.15, -0.10, 0.91]), np.array([0.05, -0.10, 0.91]), np.array([0.25, -0.10, 0.91])],
        held_hang_m=0.0,
    )
    chk_held = rt.ledger.check_swept_path(
        [np.array([-0.15, -0.10, 0.91]), np.array([0.05, -0.10, 0.91]), np.array([0.25, -0.10, 0.91])],
        held_hang_m=0.05,
    )
    assert chk_empty["clear"] is True
    assert chk_held["clear"] is False
    assert chk_held["recommended_transit_z"] is not None and chk_held["recommended_transit_z"] >= 0.95

    # Drive downward into the simulated surface with allow_contact=True -> contact_stopped + z_from_below!
    flange_low = rt.target_flange_pose([0.22, -0.15, 0.80], yaw=0.0, pitch=90.0, frame="grasp", arm="right")
    res = rt.motion.move_to("right", flange_low, path="line", avoid_obstacles=False, allow_contact=True, slow_mode=True)
    assert res["status"] == "contact_stopped"
    assert res["resistance_axis"] == "z_from_below"
    assert res["lag_mm"] > 10.0


def test_measure_point_3d_all_modes_annotate_views_and_stitched_plate(tmp_path: Path) -> None:
    backend = MockBackend()
    rt = RobotRuntime(backend, segmenter=_FakeSegmenter({}), depth_source=None, run_dir=tmp_path)
    api = ProgramAPI(rt, lambda _: None)
    ns = api.namespace()

    # Mode 2: explicit z plane intersection.
    p_plane = ns["measure_point_3d"]("head", [320, 240], z=rt.support_z)
    assert p_plane["status"] == "measured"
    assert p_plane["source"] == "ray_plane"
    assert abs(p_plane["xyz"][2] - rt.support_z) < 1e-3

    # Mode 1: two-camera triangulation of a known 3D world point.
    target = np.array([0.0, -0.12, 0.82], dtype=np.float64)
    p_h = ns["project_world_point"]("head", target)
    p_w = ns["project_world_point"]("right_wrist", target)
    if p_h["in_view"] and p_w["in_view"]:
        p_tri = ns["measure_point_3d"]("head", p_h["pixel"], pair=("right_wrist", p_w["pixel"]))
        assert p_tri["status"] == "measured"
        assert float(np.linalg.norm(np.array(p_tri["xyz"]) - target)) < 0.002

    # 0-tick multi-camera annotate_views (list & dict forms), preview_plan(camera='all'), zoom_view(world_points=...).
    ann = ns["annotate_views"]([{"xyz": [0.0, -0.10, 0.80], "label": "tgt"}], arm="right", gripper_xyz=[0.0, -0.10, 0.85], yaw=0.0)
    assert ann["status"] == "ok"
    ann_dict = ns["annotate_views"]({"near_end": [0.0, -0.10, 0.80], "far_end": [0.05, -0.10, 0.80]})
    assert ann_dict["status"] == "ok"
    prev = ns["preview_plan"]("right", [0.15, -0.12, 0.86], yaw=0.0, camera="all")
    assert prev["status"] == "ok" and "head" in prev["views"]
    zm = ns["zoom_view"]("head", [240, 160, 400, 320], world_points=[{"xyz": [0.0, -0.10, 0.80], "label": "pt"}])
    assert zm["status"] == "ok" and len(zm["projected_points"]) == 1

    # locate_all() with missing query returns structured hint instead of TypeError.
    hint = ns["locate_all"]()
    assert hint["status"] == "query_required"

    # Obstacle-aware return_home works cleanly with a tall obstacle in SceneLedger.
    rt.ledger.record("tall_box", np.array([0.22, -0.25, 0.86]), length_m=0.08, width_m=0.08, top_z=0.95, min_z=0.765)
    mv_out = ns["move_to"]("right", [0.18, -0.15, 0.86], yaw=0.0, pitch=45.0, avoid_obstacles=False)
    assert mv_out["status"] == "tracking_reached"
    rh = ns["return_home"](arms=("right",), open_grippers=True)
    assert rh["at_origin"] is True

    # Default live camera encoding emits 3 separate native-coordinate images; stitched=True emits 1 plate.
    sep_imgs = live_camera_images_b64(rt)
    assert len(sep_imgs) == 3
    stitched_imgs = live_camera_images_b64(rt, stitched=True)
    assert len(stitched_imgs) == 1


def test_changed_roi_crop_prefers_finished_target_assembly_over_vacated_origin() -> None:
    h, w = 480, 640
    ref = np.full((h, w, 3), 180, dtype=np.uint8)
    cur = np.full((h, w, 3), 180, dtype=np.uint8)
    # Vacated origin on far left (textured in ref, blank table in cur).
    rng = np.random.default_rng(7)
    ref[240:290, 50:110] = rng.integers(20, 240, size=(50, 60, 3), dtype=np.uint8)
    # Finished assembly on upper right (blank in ref, rich edges in cur).
    cur[100:180, 400:490] = rng.integers(10, 250, size=(80, 90, 3), dtype=np.uint8)

    _, box = _changed_roi_crop(cur, ref)
    x0, y0, x1, y1 = box
    # Crop should tightly cover the finished assembly on the right, NOT span the whole 640px frame!
    assert (x1 - x0) <= int(w * 0.62)
    assert x0 >= 220 and x1 >= 470


def test_dual_assembly_roi_decel_slow_mode_proprio_and_dither_insert(tmp_path: Path) -> None:
    # Dual-assembly changed-ROI splits two separated newly-placed stations side by side.
    h, w = 480, 640
    ref = np.full((h, w, 3), 180, dtype=np.uint8)
    cur = np.full((h, w, 3), 180, dtype=np.uint8)
    rng = np.random.default_rng(11)
    cur[90:170, 80:160] = rng.integers(15, 245, size=(80, 80, 3), dtype=np.uint8)
    cur[95:175, 440:520] = rng.integers(15, 245, size=(80, 80, 3), dtype=np.uint8)
    crops = _changed_roi_crops(cur, ref, max_clusters=2)
    assert len(crops) == 2
    assert crops[0][1][0] < crops[1][1][0]
    panel = _compose_roi_panel(crops, (400, 300))
    assert panel.shape == (300, 400, 3)

    # proprio(), smart slow_mode deceleration on >8.5cm move, and dither_insert.
    backend = MockBackend()
    rt = RobotRuntime(backend, segmenter=_FakeSegmenter({}), depth_source=None, run_dir=tmp_path)
    api = ProgramAPI(rt, lambda _: None)
    ns = api.namespace()

    pr = ns["proprio"]()
    assert "left" in pr["arms"] and "right" in pr["arms"] and pr["tick"] == 0

    mv_long = ns["move_to"]("right", [0.16, -0.05, 0.88], yaw=0.0, pitch=90.0, path="line", slow_mode=True, avoid_obstacles=False)
    assert mv_long["status"] == "tracking_reached"
    assert mv_long["path"] == "line_decel"

    ins = ns["dither_insert"]("right", [0.0, 0.0, -1.0], 0.025)
    assert ins["status"] == "inserted"
    assert ins["advance_m"] >= 0.021


def test_upright_first_pivot_pour_push_planar_and_handover_finger_clearance(tmp_path: Path) -> None:
    backend = MockBackend()
    rt = RobotRuntime(backend, segmenter=_FakeSegmenter({}), depth_source=None, run_dir=tmp_path)
    api = ProgramAPI(rt, lambda _: None)
    ns = api.namespace()

    # 1. Slender finger capsule allows compact tip-to-tip bimanual handover (6.0 cm grasp centers) while palms stay clear.
    pl = rt.target_flange_pose([-0.032, -0.15, 0.92], yaw=-55.0, pitch=25.0, frame="grasp", arm="left")
    pr = rt.target_flange_pose([0.032, -0.15, 0.92], yaw=55.0, pitch=25.0, frame="grasp", arm="right")
    ql, _, _ = rt.planner.solve_ik("left", pl)
    qr, _, _ = rt.planner.solve_ik("right", pr)
    assert ql is not None and qr is not None
    clr = rt.planner.inter_arm_clearance(ql, qr)
    assert clr["clearance_m"] > 0.002

    # 2. push_planar closes jaws, sweeps horizontally, and lifts cleanly.
    res_push = ns["push_planar"]("right", [0.16, -0.14, 0.84], [0.22, -0.14, 0.84])
    assert res_push["status"] == "pushed"
    assert abs(res_push["push_distance_m"] - 0.06) < 1e-3

    # 3. pivot_pour centers upright FIRST over receiver before subdividing angular tilt.
    cur_gp = np.array(ns["arm_status"]("right")["grasp_xyz"], dtype=np.float64)
    mouth0 = cur_gp + np.array([0.0, 0.0, 0.06])
    rec = cur_gp + np.array([-0.06, 0.0, -0.02])
    res_pour = ns["pivot_pour"]("right", mouth0, rec, tilt_angles_deg=[36.0], dwell_ticks=0, clearance_z_m=0.05)
    assert res_pour["status"] == "completed"
    assert res_pour["center_upright"]["status"] == "tracking_reached"
    assert len(res_pour["stages"]) == 1 and res_pour["stages"][0]["ticks"] >= 3

    # 4. wait() reports pure-RGB scene_motion_mad & scene_settled telemetry.
    w = ns["wait"](ticks=3)
    assert "scene_motion_mad" in w and "scene_settled" in w

    # 5. Jaw grasp/release contact events are detected on synthetic demo frames.
    from knowin_agent.perception.demo_video import _analyze_episode

    syn_head = [np.full((64, 64, 3), 120, dtype=np.uint8) for _ in range(20)]
    syn_lw = []
    for t in range(20):
        img = np.full((64, 64, 3), 180, dtype=np.uint8)
        if 6 <= t <= 14:
            # Dark inner third simulates closed fingers grasping an object.
            img[42:62, 24:40] = 20
        syn_lw.append(img)
    dec = _analyze_episode(0, {"head": syn_head, "left_wrist": syn_lw, "right_wrist": syn_head}, 20)
    ev_kinds = [e["kind"] for e in dec.blueprint["contact_events"]]
    assert "grasp" in ev_kinds and "release" in ev_kinds

    # 6. 0-tick visual servoing pixel_shift_to_world_delta, scene_change_report, and find_clear_surface.
    obs0 = ns["get_observation"]()
    delta = ns["pixel_shift_to_world_delta"]("head", [300, 240], [320, 240], plane_z=rt.support_z)
    assert delta["status"] == "ok" and delta["shift_mm"] > 5.0
    chg = ns["scene_change_report"](obs0, camera="head")
    assert chg["status"] == "ok" and chg["changed_pixels"] == 0
    clr_surf = ns["find_clear_surface"](near_xyz=[0.0, -0.10, rt.support_z], radius_m=0.04)
    assert clr_surf["status"] == "found" and abs(clr_surf["xyz"][2] - rt.support_z) < 1e-3


def test_elevated_roi_socket_reconnect_retract_and_critic(tmp_path: Path) -> None:
    import json
    import socket
    import threading
    from knowin_agent.agents.finish_audit import pre_finish_audit
    from knowin_agent.agents.visual_critic import parse_critic_codex_jsonl
    from knowin_agent.bridge.mcp import SocketClient

    # 1. Elevated-object mask in _changed_roi_crops MUST prioritize physically elevated destination
    #    over a higher-contrast flat vacated tabletop origin spot!
    h, w = 240, 320
    ref = np.full((h, w, 3), 110, dtype=np.uint8)
    # Bright vacated object on the left (x=30..80) that disappears in cur.
    ref[80:130, 30:80] = (245, 245, 245)
    cur = np.full((h, w, 3), 110, dtype=np.uint8)
    # Modest-contrast placed object on the right (x=220..270) that is physically elevated in 3D!
    cur[80:130, 220:270] = (175, 165, 155)
    elev_mask = np.zeros((h, w), dtype=bool)
    elev_mask[80:130, 220:270] = True
    crops = _changed_roi_crops(cur, ref, max_clusters=1, elevated_mask=elev_mask)
    x0, _, x1, _ = crops[0][1]
    cx = 0.5 * (x0 + x1)
    assert cx > 180.0, f"expected ROI on elevated right destination, got center x={cx}"

    # 2. SocketClient transparent auto-reconnect after host closes idle connection!
    import os
    import tempfile
    short_dir = tempfile.mkdtemp(prefix="ka_", dir="/tmp")
    sock_path = os.path.join(short_dir, "m.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    seen_conns = {"n": 0}
    closed1 = threading.Event()

    def _serve() -> None:
        # Connection 1: serve one request then immediately close (simulates dropped idle socket).
        c1, _ = srv.accept()
        seen_conns["n"] += 1
        _ = c1.recv(4096)
        c1.sendall(b'{"ok": true, "seq": 1}\n')
        c1.close()
        closed1.set()
        # Connection 2: accept transparent reconnect and serve request #2!
        c2, _ = srv.accept()
        seen_conns["n"] += 1
        _ = c2.recv(4096)
        c2.sendall(b'{"ok": true, "seq": 2}\n')
        c2.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    cli = SocketClient(sock_path, timeout=5.0)
    try:
        r1 = cli.request({"op": "ping", "i": 1})
        assert r1["seq"] == 1
        assert closed1.wait(5.0)
        r2 = cli.request({"op": "ping", "i": 2})
        assert r2["seq"] == 2
        assert seen_conns["n"] == 2
    finally:
        cli.close()
        srv.close()
        try:
            os.unlink(sock_path)
            os.rmdir(short_dir)
        except OSError:
            pass

    # 3. Independent Zero-History Visual Critic state machine & JSONL parser!
    raw_jsonl = json.dumps(
        {
            "type": "item.completed",
            "item": {
                "type": "agent_message",
                "text": json.dumps(
                    {
                        "passed": False,
                        "confidence": 0.94,
                        "failed_clauses": ["object resting off target"],
                        "visual_evidence": "Live zoom shows gap.",
                        "fix_plan": "Re-seat object.",
                    }
                ),
            },
        }
    )
    parsed = parse_critic_codex_jsonl(raw_jsonl)
    assert parsed is not None and parsed["passed"] is False and parsed["confidence"] == 0.94

    class _StaticMock(MockBackend):
        def _render_rgb(self, cam_name: str) -> np.ndarray:
            return np.full((480, 640, 3), 120, dtype=np.uint8)

    be = _StaticMock()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "critic")
    rt.motion.set_gripper("left", 1.0, settle_steps=2)
    verdicts = [
        {"passed": False, "confidence": 0.9, "failed_clauses": ["misaligned"], "visual_evidence": "offset", "fix_plan": "align"},
        {"passed": True, "confidence": 0.97, "failed_clauses": [], "visual_evidence": "aligned", "fix_plan": ""},
    ]
    calls_made = []
    rt.visual_critic = lambda ev: (calls_made.append(ev) or verdicts.pop(0))

    m1, _ = pre_finish_audit(rt, "completed")
    assert m1 is not None and m1["reason"] == "scene_not_settled" and len(calls_made) == 0
    rt.wait(ticks=5)
    m2, imgs2 = pre_finish_audit(rt, "completed")
    assert m2 is not None and m2["status"] == "critic_rejected" and len(calls_made) == 1 and len(imgs2) >= 1
    rt.motion.set_gripper("left", 1.0, settle_steps=2)
    rt.wait(ticks=5)
    m3, imgs3 = pre_finish_audit(rt, "completed")
    assert m3 is None and imgs3 == [] and len(calls_made) == 2


def test_demo_wrist_goal_comparison_and_vacated_origin_suppression(tmp_path: Path) -> None:
    from knowin_agent.agents.finish_audit import pre_finish_audit
    from knowin_agent.perception.demo_video import DecodedEpisode, DemoVideoAnalyzer

    # 1. Pure-RGB vacated origin (big high-contrast block disappears from center) loses to occupied arrival clusters.
    h, w = 480, 640
    ref = np.full((h, w, 3), 25, dtype=np.uint8)
    cur = np.full((h, w, 3), 25, dtype=np.uint8)
    rng = np.random.default_rng(19)
    # Huge vacated high-contrast textured block in center (present in ref, gone in cur).
    ref[120:260, 220:420] = rng.integers(140, 255, size=(140, 200, 3), dtype=np.uint8)
    # Two smaller occupied arrival objects on far left and far right (present in cur, absent in ref).
    cur[80:165, 45:130] = rng.integers(100, 250, size=(85, 85, 3), dtype=np.uint8)
    cur[140:230, 490:580] = rng.integers(100, 250, size=(90, 90, 3), dtype=np.uint8)
    crops = _changed_roi_crops(cur, ref, max_clusters=2)
    assert len(crops) == 2
    # Neither selected cluster should be centered on the vacated middle region [220..420]!
    centers_x = [0.5 * (b[0] + b[2]) for _, b in crops]
    assert centers_x[0] < 180.0 and centers_x[1] > 450.0

    # 2. DemoVideoAnalyzer emits side-by-side Live-vs-Demo Wrist Goal Plate & Turn-1 wrist goal row.
    ana = DemoVideoAnalyzer("synthetic_demo_task", demo_root=tmp_path)
    syn_head = [ref, cur]
    syn_lw = [np.full((240, 320, 3), 70, dtype=np.uint8), np.full((240, 320, 3), 130, dtype=np.uint8)]
    syn_rw = [np.full((240, 320, 3), 90, dtype=np.uint8), np.full((240, 320, 3), 170, dtype=np.uint8)]
    ep0 = DecodedEpisode(
        ep_idx=0,
        total_frames=2,
        frames={"head": syn_head, "left_wrist": syn_lw, "right_wrist": syn_rw},
        blueprint={"episode_idx": 0, "contact_events": []},
        keyframes=[0, 1],
    )
    ana._ep_dirs = [tmp_path]
    ana._episodes[0] = ep0

    # Turn-1 inspect_task_demo includes timeline, full-span wrist contacts, and invariants cards.
    info_ins, paths_ins = ana.inspect_task_demo(tmp_path / "ins")
    assert info_ins["status"] == "ok" and len(paths_ins) == 3
    from PIL import Image
    with Image.open(paths_ins[2]) as inv_im:
        # 2 rows (head row + wrist row) -> height > 480
        assert inv_im.height >= 480

    # compare_with_demo_goal emits BOTH head plate AND side-by-side Live-vs-Demo wrist goal plate.
    class _StaticMock86(MockBackend):
        def _render_rgb(self, cam_name: str) -> np.ndarray:
            return np.full((480, 640, 3), 120, dtype=np.uint8)

    be = _StaticMock86()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "cmp")
    rt.demo_analyzer = ana
    info_cmp, paths_cmp = rt.compare_with_demo_goal()
    assert info_cmp["wrist_plate"] is not None
    assert len(paths_cmp) == 2 and any("wrists" in p.name for p in paths_cmp)
    assert all(p.is_file() for p in paths_cmp)

    # Visual Critic receives BOTH head comparison plate AND live-vs-demo wrist comparison plate.
    rt.motion.set_gripper("left", 1.0, settle_steps=2)
    rt.wait(ticks=5)
    seen_ev = []
    rt.visual_critic = lambda ev: (seen_ev.append(ev) or {"passed": True, "confidence": 0.99, "failed_clauses": [], "visual_evidence": "ok", "fix_plan": ""})
    res_audit, _ = pre_finish_audit(rt, "completed")
    assert res_audit is None and len(seen_ev) == 1
    assert len(seen_ev[0]["image_paths"]) == 2
    assert any("wrists" in p for p in seen_ev[0]["image_paths"])
    assert any("DEMO GOAL LEFT/RIGHT_WRIST" in lbl for lbl in seen_ev[0]["image_labels"])


def test_critic_calibration_and_contact_deflection_telemetry(tmp_path: Path) -> None:
    from knowin_agent.agents.visual_critic import build_critic_prompt

    prompt = build_critic_prompt({"instruction": "Test instruction.", "image_labels": ["img1", "img2"]})
    assert "Do NOT reject solely because past intermediate/sequential stages" in prompt
    assert "DEMO GOAL WRIST views" in prompt

    from knowin_agent.backends.base import StepOutcome

    class _BlockedMock(MockBackend):
        def step(self, commands):
            # Simulate a physical rim stop that holds arm joints frozen when moving down.
            self._tick += 1
            return StepOutcome(observation=self.observe(), episode_over=False)

    be = _BlockedMock()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "deflect")
    tgt = rt.target_flange_pose([0.16, -0.14, 0.85], yaw=0.0, pitch=90.0, arm="right")
    res = rt.motion.move_to("right", tgt, path="auto", allow_contact=True, avoid_obstacles=False)
    assert res["status"] == "contact_stopped"
    assert "travel_mm" in res and "commanded_distance_mm" in res and "lateral_deflection_mm" in res
    assert res["commanded_distance_mm"] >= 50.0


def test_allow_contact_ramps_full_force_and_linear_path_alias(tmp_path: Path) -> None:
    from knowin_agent.backends.base import StepOutcome

    # 1. Verify allow_contact=True ramps all the way to the final commanded waypoint against spring resistance,
    #    rather than freezing at intermediate waypoint 0 when lag > ARRIVE_WAYPOINT_RAD.
    seen_q_cmds: list[np.ndarray] = []

    class _SpringMock(MockBackend):
        def step(self, commands):
            seen_q_cmds.append(np.array(commands["right"].joints, dtype=np.float64))
            # Arm stays resisted until full target torque is commanded (freeze joints to verify ramp).
            self._tick += 1
            return StepOutcome(observation=self.observe(), episode_over=False)

    be = _SpringMock()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "spring")
    tgt = rt.target_flange_pose([0.16, -0.14, 0.85], yaw=0.0, pitch=90.0, arm="right")
    q_goal, _, _ = rt.planner.solve_ik("right", tgt, seed=rt.obs.arms["right"].joints)
    assert q_goal is not None
    res = rt.motion.move_to("right", tgt, path="auto", allow_contact=True, avoid_obstacles=False)
    assert res["status"] == "contact_stopped"
    assert len(seen_q_cmds) >= 3
    # Final commanded joint vector MUST have ramped all the way to q_goal!
    assert float(np.max(np.abs(seen_q_cmds[-1] - q_goal))) < 1e-3

    # 2. Verify path="linear" is normalized identically to path="line" (never silently falling back to "auto").
    be2 = MockBackend()
    rt2 = RobotRuntime(be2, _FakeSegmenter({}), None, run_dir=tmp_path / "linear")
    r_lin = rt2.motion.move_to("right", rt2.target_flange_pose([0.22, -0.18, 0.88], yaw=0.0, pitch=60.0, arm="right"), path="linear", avoid_obstacles=False)
    assert r_lin["path"] in ("line", "line_decel")


def test_locked_pd_hold_eliminates_idle_arm_gravity_sag(tmp_path):
    """Idle and held-arm PD setpoints stay locked across move_to, set_gripper, and wait."""
    from knowin_agent.backends.base import StepOutcome
    from knowin_agent.backends.mock import MockBackend
    from knowin_agent.runtime.engine import RobotRuntime

    right_cmds: list[np.ndarray] = []

    class _GravitySagMock(MockBackend):
        def step(self, commands):
            right_cmds.append(np.asarray(commands["right"].joints, dtype=np.float64).copy())
            out = super().step(commands)
            # Simulate non-gravity-compensated PD sag: actual joints settle 0.01 rad below commanded joints!
            for arm, cmd in commands.items():
                if cmd.joints is not None:
                    self._joints[arm] = np.asarray(cmd.joints, dtype=np.float64) - 0.01
            return StepOutcome(observation=self.observe(), episode_over=out.episode_over)

    be = _GravitySagMock()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "sag")
    # Park right arm at a specific pose first.
    park_pose = rt.target_flange_pose([0.18, -0.16, 0.86], yaw=0.0, pitch=90.0, arm="right")
    q_park, _, _ = rt.planner.solve_ik("right", park_pose, seed=rt.obs.arms["right"].joints)
    assert q_park is not None
    rt.motion.move_to("right", park_pose, path="line", avoid_obstacles=False)
    q_locked_right = rt.executor.hold_joints("right")
    right_cmds.clear()

    # Now exercise left arm move_to, set_gripper, and wait(ticks=5): right arm command MUST stay locked at q_locked_right!
    left_tgt = rt.target_flange_pose([-0.18, -0.16, 0.86], yaw=0.0, pitch=90.0, arm="left")
    rt.motion.move_to("left", left_tgt, path="line", avoid_obstacles=False)
    rt.motion.set_gripper("left", 0.0, settle_steps=3)
    rt.wait(ticks=5)

    assert len(right_cmds) >= 10
    max_drift = max(float(np.max(np.abs(q - q_locked_right))) for q in right_cmds)
    assert max_drift < 1e-9, f"idle right arm PD setpoint drifted by {max_drift:.6f} rad under gravity sag!"


def test_wrist_plate_includes_zoomed_changed_roi(tmp_path):
    """The wrist comparison plate includes full views and zoomed pure-RGB changed-ROI crops."""
    from PIL import Image
    from knowin_agent.backends.mock import MockBackend
    from knowin_agent.perception.demo_video import DecodedEpisode, DemoVideoAnalyzer
    from knowin_agent.runtime.engine import RobotRuntime

    be = MockBackend()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "wrist_roi")
    h, w = 480, 640
    bg = np.full((h, w, 3), 120, dtype=np.uint8)
    live_w = bg.copy()
    live_w[80:180, 240:380] = (230, 40, 40)
    demo_w = bg.copy()
    demo_w[80:180, 240:380] = (40, 230, 40)
    obs = rt.obs
    obs.cameras["left_wrist"].rgb[:] = live_w
    obs.cameras["right_wrist"].rgb[:] = live_w
    rt._initial_wrist_rgbs = {"left_wrist": bg.copy(), "right_wrist": bg.copy()}

    ep = DecodedEpisode(
        ep_idx=0,
        total_frames=2,
        frames={
            "head": [bg.copy(), demo_w.copy()],
            "left_wrist": [bg.copy(), demo_w.copy()],
            "right_wrist": [bg.copy(), demo_w.copy()],
        },
        blueprint={"episode_idx": 0},
        keyframes=[0, 1],
    )
    an = DemoVideoAnalyzer("synthetic_task", demo_root=None)
    an._episodes[0] = ep
    rt.demo_analyzer = an

    info, paths = rt.compare_with_demo_goal(focus_camera="head")
    assert info["wrist_plate"] is not None
    w_paths = [p for p in paths if "wrists" in p.name]
    assert len(w_paths) == 1
    with Image.open(w_paths[0]) as im:
        # 4 rows (left full, left zoom, right full, right zoom) x 300px height + padding > 1200px!
        assert im.height >= 1200 and im.width >= 800


def test_full_span_demo_contacts_and_jitter_immune_roi(tmp_path):
    """Demo inspection emits a full-span wrist contacts card, and blurred ROI suppresses static background jitter."""
    from knowin_agent.perception.demo_video import DecodedEpisode, DemoVideoAnalyzer, _changed_roi_crops

    h, w = 240, 320
    frames_h = [np.full((h, w, 3), 100, dtype=np.uint8) for _ in range(10)]
    frames_l = [np.full((h, w, 3), 90, dtype=np.uint8) for _ in range(10)]
    frames_r = [np.full((h, w, 3), 110, dtype=np.uint8) for _ in range(10)]
    ep = DecodedEpisode(
        ep_idx=0,
        total_frames=100,
        frames={"head": frames_h, "left_wrist": frames_l, "right_wrist": frames_r},
        blueprint={
            "episode_idx": 0,
            "contact_events": [
                {"frame_idx": 1, "pct": 10.0, "arm": "left", "kind": "grasp"},
                {"frame_idx": 2, "pct": 22.0, "arm": "left", "kind": "release"},
                {"frame_idx": 4, "pct": 44.0, "arm": "left", "kind": "grasp"},
                {"frame_idx": 5, "pct": 55.0, "arm": "right", "kind": "grasp"},
                {"frame_idx": 6, "pct": 66.0, "arm": "left", "kind": "release"},
                {"frame_idx": 8, "pct": 88.0, "arm": "right", "kind": "release"},
            ],
        },
        keyframes=[0, 1, 2, 4, 5, 6, 8, 9],
    )
    an = DemoVideoAnalyzer("synthetic_bimanual", demo_root=None)
    an._episodes[0] = ep
    info, paths = an.inspect_task_demo(tmp_path / "demo_out", episode_idx=0)
    names = [p.name for p in paths]
    assert "demo_ep0_timeline.jpg" in names
    assert "demo_ep0_contacts.jpg" in names
    assert "demo_ep0_invariants.jpg" in names

    # Jitter-immune blurred ROI: thin 2px shifted high-contrast background stripe on the left vs solid new foreground object on the right.
    ref = np.full((480, 640, 3), 120, dtype=np.uint8)
    for x in range(40, 140, 4):
        ref[40:140, x : x + 2] = (240, 20, 20)
    cur = np.full((480, 640, 3), 120, dtype=np.uint8)
    # Shift background stripes by 2px (simulates 0.5 deg wrist jitter).
    for x in range(40, 140, 4):
        cur[40:140, x + 2 : x + 4] = (240, 20, 20)
    # Place a real solid new object on the right (x=420..520, y=140..280).
    cur[140:280, 420:520] = (20, 210, 40)
    crops = _changed_roi_crops(cur, ref, max_clusters=1, blur_radius=6)
    _, (x0, y0, x1, y1) = crops[0]
    cx = 0.5 * (x0 + x1)
    assert cx > 320.0, f"blurred ROI should lock onto solid foreground object on right, got cx={cx}"


def test_critic_observation_before_verdict_and_dynamic_strike(tmp_path):
    """The critic records live-versus-demo differences before passing, and dynamic_strike keeps an unthrottled impact."""
    import json
    from knowin_agent.agents.visual_critic import CRITIC_OUTPUT_SCHEMA, parse_critic_codex_jsonl
    from knowin_agent.backends.mock import MockBackend
    from knowin_agent.program.api import ProgramAPI
    from knowin_agent.runtime.engine import RobotRuntime

    req = CRITIC_OUTPUT_SCHEMA["required"]
    assert req[0] == "live_vs_demo_diffs"
    assert req.index("live_vs_demo_diffs") < req.index("passed")

    sample = json.dumps({
        "type": "item.completed",
        "item": {
            "type": "agent_message",
            "text": json.dumps({
                "live_vs_demo_diffs": [
                    {"region": "right_assembly", "live_state": "smooth edge up", "demo_state": "hinged seam up", "mismatch": True}
                ],
                "passed": False,
                "confidence": 0.92,
                "failed_clauses": ["inverted top-to-bottom orientation"],
                "visual_evidence": "Top edge lacks seam visible in demo wrist view.",
                "fix_plan": "Flip 180 degrees via handover before reinserting.",
            }),
        },
    })
    parsed = parse_critic_codex_jsonl(sample)
    assert parsed is not None and parsed["passed"] is False
    assert len(parsed["live_vs_demo_diffs"]) == 1 and parsed["live_vs_demo_diffs"][0]["mismatch"] is True

    # Verify dynamic_strike & explicit move_to(..., step_m=...) achieve high peak_speed_mps even while carrying!
    be = MockBackend()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "strike")
    rt.motion._holding_intent["right"] = True
    api = ProgramAPI(rt, lambda _: None).namespace()
    assert "dynamic_strike" in api
    res = api["dynamic_strike"]("right", [0.18, -0.18, 0.80], yaw=0.0, approach_height_m=0.055, overtravel_m=0.008, retract_height_m=0.055)
    assert res["status"] == "struck"
    assert res["peak_speed_mps"] >= 0.45, f"expected crisp dynamic speed >= 0.45 m/s, got {res['peak_speed_mps']}"
    assert res["lift_m"] >= 0.040


def test_grip_margin_soft_limit_recovery_and_rotate_planar(tmp_path):
    """Grip margin catches zero-force partial closes and partial-command drops; soft-limit overshoot does not deadlock; rotate_planar executes."""
    from dataclasses import replace
    from knowin_agent.backends.mock import MockBackend
    from knowin_agent.program.api import ProgramAPI
    from knowin_agent.robot_model.arx_x5 import LOWER_LIMITS
    from knowin_agent.runtime.engine import RobotRuntime

    class _PartialGripMock(MockBackend):
        def __init__(self):
            super().__init__(step_limit=200)
            self.object_width = 0.0  # 0.0 = air; >0 = rigid object width stopping jaws
        def step(self, commands):
            out = super().step(commands)
            st = self._last.arms["right"]
            eff_open = max(float(commands["right"].gripper), self.object_width)
            self._last.arms["right"] = replace(st, gripper_opening=eff_open)
            return replace(out, observation=self._last)

    be = _PartialGripMock()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "grip")
    # 1. Partial close on empty air (cmd=0.35 -> opening=0.35, margin=0.0) MUST report holding='no'!
    r_air = rt.motion.set_gripper("right", 0.35, settle_steps=2)
    assert r_air["holding"] == "no" and r_air["grip_margin"] < 0.004

    # 2. Firm partial close on 0.45 object (cmd=0.20 -> opening=0.45, margin=0.25) reports 'yes', then drop to air triggers 'dropped'!
    be.object_width = 0.45
    r_firm = rt.motion.set_gripper("right", 0.20, settle_steps=2)
    assert r_firm["holding"] == "yes" and r_firm["grip_margin"] >= 0.20
    be.object_width = 0.0  # object slips out while cmd stays 0.20!
    dropped_any = False
    streak = 0
    for _ in range(3):
        obs = rt.executor.hold_step(ticks=1)
        d_flag, streak = rt.motion._check_drop("right", obs, streak)
        if d_flag:
            dropped_any = True
            break
    assert dropped_any, "drop detector must fire when object slips out under partial gripper command"

    # 3. Soft-limit contact overshoot (0.015 rad past LOWER_LIMITS) must NOT deadlock plan_joint!
    q_over = rt.obs.arms["right"].joints.copy()
    q_over[0] = float(LOWER_LIMITS[0]) - 0.015
    tgt = rt.target_flange_pose([0.20, -0.18, 0.88], yaw=0.0, pitch=90.0, arm="right")
    plan = rt.planner.plan_joint("right", q_over, tgt)
    assert plan.ok, f"plan_joint deadlocked on tiny soft-limit overshoot: {plan.reason}"

    # 4. General rotate_planar bimanual torque couple runs cleanly!
    be2 = MockBackend()
    rt2 = RobotRuntime(be2, _FakeSegmenter({}), None, run_dir=tmp_path / "rot")
    api2 = ProgramAPI(rt2, lambda _: None).namespace()
    rot_res = api2["rotate_planar"]([0.0, -0.18, 0.80], 30.0, radius_m=0.09, step_deg=30.0)
    assert rot_res["status"] == "rotated" and abs(rot_res["executed_deg"] - 30.0) < 1.0


def test_tactile_release_supported_carrying_rot_scaling_and_adaptive_rotate_planar(tmp_path):
    """The tactile load-transfer probe aborts an empty-air drop while still holding; slow and carrying motion scale rotational speed; rotate_planar adapts to the workspace."""
    from dataclasses import replace
    from knowin_agent.backends.base import ArmCommand, StepOutcome
    from knowin_agent.backends.mock import MockBackend
    from knowin_agent.program.api import ProgramAPI
    from knowin_agent.runtime.engine import RobotRuntime

    class _SupportStopMock(MockBackend):
        def __init__(self, stop_flange_z: float | None):
            super().__init__(step_limit=200)
            self.stop_flange_z = stop_flange_z
            self.object_width = 0.08

        def _render_rgb(self, cam_name: str) -> np.ndarray:
            return np.full((480, 640, 3), 128, dtype=np.uint8)

        def step(self, commands: dict[str, ArmCommand]) -> StepOutcome:
            out = super().step(commands)
            st = self._last.arms["right"]
            eff_open = max(float(commands["right"].gripper), self.object_width)
            if self.stop_flange_z is not None and st.ee_pose.position[2] < self.stop_flange_z:
                clamped_p = st.ee_pose.position.copy()
                clamped_p[2] = self.stop_flange_z
                sol, _, _ = self.model.ik("right", Pose(clamped_p, st.ee_pose.quaternion), seed=self._joints["right"], check_surface=False)
                if sol is not None:
                    self._joints["right"] = sol
                    self._last = self._render_obs()
                    st = self._last.arms["right"]
            self._last.arms["right"] = replace(st, gripper_opening=eff_open)
            return replace(out, observation=self._last)

    # 1. Empty air (stop_flange_z=None): release_supported MUST NOT open gripper, MUST lift back still holding!
    be_air = _SupportStopMock(stop_flange_z=None)
    rt_air = RobotRuntime(be_air, _FakeSegmenter({}), None, run_dir=tmp_path / "air")
    api_air = ProgramAPI(rt_air, lambda _: None).namespace()
    api_air["move_to"]("right", [0.18, -0.18, 0.90], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    api_air["set_gripper"]("right", 0.0, settle_steps=2)
    z_before = float(rt_air.obs.arms["right"].ee_pose.position[2])
    res_air = api_air["release_supported"]("right", probe_support=True, probe_dz_m=0.025)
    assert res_air["status"] == "not_supported"
    assert res_air["retained"] is True
    assert float(rt_air.obs.arms["right"].gripper_command) < 0.05
    assert abs(float(rt_air.obs.arms["right"].ee_pose.position[2]) - z_before) < 0.008

    # 2. Supported (physical upward stop 10 mm below current flange): release_supported confirms load and releases!
    be_sup = _SupportStopMock(stop_flange_z=None)
    rt_sup = RobotRuntime(be_sup, _FakeSegmenter({}), None, run_dir=tmp_path / "sup")
    api_sup = ProgramAPI(rt_sup, lambda _: None).namespace()
    api_sup["move_to"]("right", [0.18, -0.18, 0.90], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    api_sup["set_gripper"]("right", 0.0, settle_steps=2)
    be_sup.stop_flange_z = float(rt_sup.obs.arms["right"].ee_pose.position[2]) - 0.010
    res_sup = api_sup["release_supported"]("right", probe_support=True, probe_dz_m=0.026)
    assert res_sup["status"] == "released_supported"
    assert res_sup["tactile_support"] is True
    assert float(rt_sup.obs.arms["right"].gripper_command) > 0.9

    # 3. Pure wrist rotations in slow_mode MUST NOT over-throttle angular steps (prevents +20% tick bloat).
    be_rot = MockBackend()
    rt_rot = RobotRuntime(be_rot, _FakeSegmenter({}), None, run_dir=tmp_path / "rot_scale")
    p_a = rt_rot.target_flange_pose([0.18, -0.18, 0.90], yaw=20.0, pitch=90.0, arm="right")
    q_a, _, _ = rt_rot.planner.solve_ik("right", p_a)
    assert q_a is not None
    p_b = rt_rot.target_flange_pose([0.18, -0.18, 0.90], yaw=-90.0, pitch=90.0, arm="right")
    fast_plan = rt_rot.planner.plan_line("right", q_a, p_b, step_m=0.028)
    slow_plan = rt_rot.planner.plan_line("right", q_a, p_b, step_m=0.010)
    assert fast_plan.ok and slow_plan.ok
    assert len(slow_plan.waypoints) == len(fast_plan.waypoints)

    # 4. Workspace-adaptive rotate_planar succeeds on an off-center tabletop object.
    be_off = MockBackend()
    rt_off = RobotRuntime(be_off, _FakeSegmenter({}), None, run_dir=tmp_path / "rot_off")
    api_off = ProgramAPI(rt_off, lambda _: None).namespace()
    res_off = api_off["rotate_planar"]([0.08, -0.16, 0.82], -30.0, radius_m=0.09, step_deg=30.0)
    assert res_off["status"] == "rotated" and abs(res_off["executed_deg"] + 30.0) < 1.0


def test_critic_no_shell_dual_roi_handover_clearance_and_ik_subdivision(tmp_path: Path):
    """The critic disables shell tools, plan_line subdivides large joint jumps,
    slow contact keeps a handover clearance margin, and dual-ROI detects a second cluster."""
    import json
    from unittest.mock import patch
    from PIL import Image
    from knowin_agent.agents.visual_critic import CodexVisualCritic, build_critic_prompt
    from knowin_agent.backends.robodojo.kinematics import ArxPlanner, MAX_JOINT_STEP_RAD
    from knowin_agent.perception.demo_video import _changed_roi_crops
    from knowin_agent.program.api import ProgramAPI

    # 1. Critic prompt + CLI flags disable shell/exec/view_image tools and bump timeout to 120s.
    p_txt = build_critic_prompt({"instruction": "Place both objects cleanly.", "image_labels": ["head", "wrists"]})
    assert "do NOT invoke any shell" in p_txt
    captured_cmd: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        captured_cmd.append(list(cmd))

        class _R:
            returncode = 0
            stdout = json.dumps({
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "text": json.dumps({
                        "live_vs_demo_diffs": [],
                        "passed": True,
                        "confidence": 0.9,
                        "failed_clauses": [],
                        "visual_evidence": "All aligned.",
                        "fix_plan": "",
                    }),
                },
            }) + "\n"
            stderr = ""

        return _R()

    img_p = tmp_path / "ev.jpg"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(img_p)
    home_src = tmp_path / "home_src"
    home_src.mkdir()
    critic = CodexVisualCritic(
        run_dir=tmp_path / "run",
        home_source=home_src,
        stage_root=tmp_path,
        contained=False,
        iso={},
        proxy_url="",
        prepare_home_fn=lambda src, dst, contained=False: dst.mkdir(parents=True, exist_ok=True) or dst,
    )
    assert critic.timeout_sec == 300.0
    with patch("subprocess.run", side_effect=_fake_run):
        verdict = critic({"instruction": "demo", "image_paths": [str(img_p)], "image_labels": ["plate"]})
    assert verdict is not None and verdict["passed"] is True
    assert captured_cmd
    cmd_str = " ".join(captured_cmd[0])
    assert "features.shell_tool=false" in cmd_str
    assert "features.unified_exec=false" in cmd_str
    assert "features.view_image=false" in cmd_str

    # 2. plan_line subdivides any single-step joint jump in (0.24, 0.85] so no consecutive step whips > MAX_JOINT_STEP_RAD.
    planner = ArxPlanner()
    q_start = np.array([0.0, 0.4, 0.4, 0.0, 0.0, 0.0], dtype=np.float64)
    p_end = planner.fk("right", np.array([0.0, 0.4, 0.4, 0.0, 0.0, 0.65], dtype=np.float64))
    plan = planner.plan_line("right", q_start, p_end, step_m=0.028, step_rad=0.50)
    assert plan.ok and len(plan.waypoints) >= 3
    prev = q_start
    for wp in plan.waypoints:
        assert float(np.max(np.abs(wp - prev))) <= MAX_JOINT_STEP_RAD + 1e-6
        prev = wp

    # 3. allow_contact + slow_mode automatically passes 2mm capsule clearance instead of 8mm.
    be = MockBackend()
    rt = RobotRuntime(be, _FakeSegmenter({}), None, run_dir=tmp_path / "handover_clr")
    seen_clr: list[float] = []
    orig_plan = rt.planner.plan

    def _spy_plan(*args, **kwargs):
        seen_clr.append(float(kwargs.get("min_clearance_m", 0.008)))
        return orig_plan(*args, **kwargs)

    rt.planner.plan = _spy_plan  # type: ignore[method-assign]
    api = ProgramAPI(rt, lambda _: None).namespace()
    api["move_to"]("right", [0.18, -0.18, 0.92], yaw=0.0, pitch=90.0, avoid_obstacles=False, allow_contact=True, slow_mode=True)
    assert seen_clr and abs(min(seen_clr) - 0.002) < 1e-6
    seen_clr.clear()
    api["move_to"]("right", [0.18, -0.16, 0.92], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    assert seen_clr and abs(min(seen_clr) - 0.008) < 1e-6

    # 4. Lowered dual-ROI secondary threshold (0.06) captures an asymmetric smaller secondary assembly.
    ref = np.full((480, 640, 3), 120, dtype=np.uint8)
    cur = ref.copy()
    cur[80:220, 60:220] = (230, 60, 60)      # Large left assembly
    cur[140:210, 480:525] = (240, 240, 240)  # Thinner right vertical assembly
    crops = _changed_roi_crops(cur, ref, max_clusters=2, min_secondary_ratio=0.06)
    assert len(crops) == 2
