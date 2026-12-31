"""End-to-end tests for KnowinAgent-Uni harness upgrades:
1. Tabletop release_supported never yanks seated objects upward while preserving mid-air drop protection.
2. Finite-velocity PD inertial arm test proving dynamic_strike drives held tool tips all the way
   to the target plane instead of aborting after 1 terminal tick in free air, and detects short_stroke.
3. Rigid held-tool working point (bind_tool_point, frame='tool', move_feature, push_planar with tool)
   maintains sub-millimeter tool-tip accuracy across wrist rotations and clears automatically on release.
4. Zero-API subpixel measure_region + 2-view stacked-Jacobian visual_servo_shift recover exact 3D delta.
5. Unreachable orientation automatically returns reachable_alternatives keeping working point fixed.
6. Zero-tick RPC wait protocol between deploy.py and model.py wastes 0 simulator steps while thinking.
7. Safe pure builtins (chr, ord, hex, oct, bin, callable) work inside Sandbox.
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
import threading
import time
import types

import numpy as np

from knowin_agent.backends.base import ArmCommand, StepOutcome
from knowin_agent.backends.mock import MockBackend
from knowin_agent.core.se3 import Pose
from knowin_agent.perception import geometry as geo
from knowin_agent.program.api import ProgramAPI
from knowin_agent.program.session import ProgramSession
from knowin_agent.runtime.engine import RobotRuntime


class _EmptySeg:
    def segment(self, frame, query, *, min_score=0.4):
        del frame, query, min_score
        return []


class _InertialPdMock(MockBackend):
    """Simulates realistic finite-velocity PhysX PD joint tracking + optional rigid contact plane."""

    def __init__(self, *, max_rad_per_tick: float = 0.085, contact_plane_z: float | None = None) -> None:
        super().__init__(step_limit=400)
        self.max_rad_per_tick = float(max_rad_per_tick)
        self.contact_plane_z = contact_plane_z
        self.tool_offset_flange: np.ndarray | None = None
        self.min_tool_z_seen: float = float("inf")

    def _render_rgb(self, cam_name: str) -> np.ndarray:
        return np.full((480, 640, 3), 126, dtype=np.uint8)

    def step(self, commands: dict[str, ArmCommand]) -> StepOutcome:
        if self._episode_over:
            raise RuntimeError("episode is over")
        for arm in ("left", "right"):
            cmd = commands[arm]
            g = float(np.clip(cmd.gripper, 0.0, 1.0))
            self._grip[arm] = g
            self._grip_actual[arm] = max(g, 0.06 if g < 0.5 else g)
            if cmd.joints is not None:
                q_cur = self._joints[arm]
                dq = np.asarray(cmd.joints, dtype=np.float64) - q_cur
                max_d = float(np.max(np.abs(dq)))
                if max_d > self.max_rad_per_tick:
                    dq = dq * (self.max_rad_per_tick / max_d)
                q_next = q_cur + dq
                if arm == "right" and self.tool_offset_flange is not None:
                    ee_next = self.model.fk("right", q_next)
                    tp_next = ee_next.position + ee_next.rotation() @ self.tool_offset_flange
                    if self.contact_plane_z is not None and float(tp_next[2]) < self.contact_plane_z:
                        # Clamp descent at physical bar/obstacle plane.
                        clamped_flange = Pose(
                            ee_next.position + np.array([0.0, 0.0, self.contact_plane_z - float(tp_next[2])]),
                            ee_next.quaternion,
                        )
                        sol, _, _ = self.model.ik("right", clamped_flange, seed=q_cur, check_surface=False)
                        if sol is not None:
                            q_next = sol
                            ee_next = self.model.fk("right", q_next)
                            tp_next = ee_next.position + ee_next.rotation() @ self.tool_offset_flange
                    self.min_tool_z_seen = min(self.min_tool_z_seen, float(tp_next[2]))
                self._joints[arm] = q_next
        self._tick += 1
        self._last = self._render_obs()
        return StepOutcome(self._last, episode_over=False)


def _build_api(backend: MockBackend, tmp_path: Path):
    rt = RobotRuntime(backend, segmenter=_EmptySeg(), depth_source=None, run_dir=tmp_path)
    ns = ProgramAPI(rt, lambda _: None).namespace()
    return rt, ns


def test_tabletop_release_supported_never_yanks_seated_cup_upward(tmp_path: Path) -> None:
    class _TableCupMock(MockBackend):
        def __init__(self) -> None:
            super().__init__(step_limit=300)
            self.max_upward_move_during_release_m = 0.0
            self.monitoring = False
            self._lowest_z: float | None = None

        def _render_rgb(self, cam_name: str) -> np.ndarray:
            return np.full((480, 640, 3), 140, dtype=np.uint8)

        def step(self, commands: dict[str, ArmCommand]) -> StepOutcome:
            out = super().step(commands)
            st = self._last.arms["right"]
            g_cmd = float(commands["right"].gripper)
            eff = max(g_cmd, 0.18) if g_cmd < 0.8 else g_cmd
            self._last.arms["right"] = replace(st, gripper_opening=eff)
            z_now = float(st.ee_pose.position[2])
            if self.monitoring and g_cmd < 0.15:
                if self._lowest_z is None or z_now < self._lowest_z:
                    self._lowest_z = z_now
                elif z_now - self._lowest_z > self.max_upward_move_during_release_m:
                    self.max_upward_move_during_release_m = z_now - self._lowest_z
            return replace(out, observation=self._last)

    be = _TableCupMock()
    rt, ns = _build_api(be, tmp_path)
    sup_z = float(rt.support_z)
    # Seat object right above calibrated table surface (grasp at sup_z + 0.042 -> tip ~ sup_z + 0.022).
    mv = ns["move_to"]("right", [0.18, -0.18, sup_z + 0.042], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    assert mv["status"] == "tracking_reached"
    ns["set_gripper"]("right", 0.0, settle_steps=2)
    assert rt.motion.holding_state("right")["holding"] == "yes"

    be.monitoring = True
    res = ns["release_supported"]("right", probe_support=True, probe_dz_m=0.018)
    be.monitoring = False

    # Must fall through to Stage 1 micro-open visual stability check and release cleanly WITHOUT probe_abort_up!
    assert res["status"] == "released_supported", f"unexpected status: {res}"
    assert be.max_upward_move_during_release_m < 0.003, "seated tabletop object was yanked upward while clamped!"
    assert float(rt.obs.arms["right"].gripper_command) > 0.95


def test_dynamic_strike_with_held_tool_reaches_bar_on_inertial_arm_and_flags_short_stroke(tmp_path: Path) -> None:
    bar_z = 0.795
    be = _InertialPdMock(max_rad_per_tick=0.085, contact_plane_z=bar_z)
    rt, ns = _build_api(be, tmp_path / "strike_ok")
    ns["move_to"]("right", [0.16, -0.16, 0.88], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns["set_gripper"]("right", 0.0, settle_steps=2)

    # Bind a 12 cm lateral + 3 cm downward tool-head offset relative to current grasp point.
    grasp_now = rt.grasp_point("right")
    tool_tip_now = grasp_now + np.array([0.04, 0.11, -0.025], dtype=np.float64)
    bind_res = ns["bind_tool_point"]("right", tool_tip_now, name="tool_head")
    assert bind_res["status"] == "bound" and bind_res["lever_arm_mm"] > 100.0
    be.tool_offset_flange = rt._tool_offsets_flange["right"].copy()

    target_bar = [0.20, -0.06, bar_z]
    strike_res = ns["dynamic_strike"]("right", target_bar, frame="tool", yaw=25.0)
    assert strike_res["status"] == "struck", f"inertial tool strike failed to reach target plane: {strike_res}"
    assert strike_res["reached_target_plane"] is True
    assert abs(be.min_tool_z_seen - bar_z) <= 0.004
    # Horizontal strike accuracy of the offset tool head even under yaw=25 deg wrist rotation!
    hit_xy_err_mm = float(np.linalg.norm(np.asarray(strike_res["contact_xyz"][:2]) - np.asarray(target_bar[:2]))) * 1000.0
    assert hit_xy_err_mm < 4.0, f"lever-arm XY drift {hit_xy_err_mm:.2f} mm"

    # Now test obstruction 25 mm above bar -> must honestly report 'short_stroke' instead of false 'struck'!
    be_blocked = _InertialPdMock(max_rad_per_tick=0.085, contact_plane_z=bar_z + 0.025)
    rt2, ns2 = _build_api(be_blocked, tmp_path / "strike_short")
    ns2["move_to"]("right", [0.16, -0.16, 0.88], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns2["set_gripper"]("right", 0.0, settle_steps=2)
    tip2 = rt2.grasp_point("right") + np.array([0.03, 0.10, -0.02], dtype=np.float64)
    ns2["bind_tool_point"]("right", tip2)
    be_blocked.tool_offset_flange = rt2._tool_offsets_flange["right"].copy()
    short_res = ns2["dynamic_strike"]("right", target_bar, frame="tool")
    assert short_res["status"] == "short_stroke", f"expected short_stroke when blocked 25mm high: {short_res}"
    assert short_res["reached_target_plane"] is False

    # Opening gripper automatically clears bound tool point.
    ns2["set_gripper"]("right", 1.0, settle_steps=2)
    assert rt2.tool_point("right") is None


def test_move_feature_and_push_planar_with_held_tool_zero_drift(tmp_path: Path) -> None:
    be = MockBackend()
    rt, ns = _build_api(be, tmp_path)
    ns["move_to"]("left", [-0.18, -0.18, 0.88], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns["set_gripper"]("left", 0.25, settle_steps=2)
    rt.motion._holding_intent["left"] = True

    tip0 = rt.grasp_point("left") + np.array([0.05, 0.08, -0.03], dtype=np.float64)
    ns["bind_tool_point"]("left", tip0, name="offset_tip")

    # 1. move_feature with 30-deg tilt about Z keeps target feature pinned within < 1 mm!
    goal_pt = np.array([-0.14, -0.10, 0.82], dtype=np.float64)
    mf = ns["move_feature"]("left", "tool", goal_pt, tilt_axis=[0, 0, 1], tilt_deg=30.0, execute=True)
    assert mf["status"] == "tracking_reached"
    assert mf["feature_error_mm"] < 1.5
    tp_after = rt.tool_point("left")
    assert tp_after is not None and float(np.linalg.norm(tp_after - goal_pt)) < 0.0015

    # 2. preview_plan projects tool_pixel onto live cameras.
    prev = ns["preview_plan"]("left", [-0.12, -0.08, 0.80], frame="tool", camera="all")
    assert prev["status"] == "ok" and "tool_pixel" in prev

    # 3. push_planar with frame='tool' preserves gripper command 0.25 (does NOT crush/re-close to 0.0!)
    push_res = ns["push_planar"](
        "left",
        [-0.16, -0.12, 0.79],
        [-0.10, -0.12, 0.79],
        waypoints=[[-0.13, -0.10, 0.79]],
        frame="tool",
    )
    assert push_res["status"] == "pushed"
    assert abs(float(rt.obs.arms["left"].gripper_command) - 0.25) < 1e-6


def test_measure_region_and_multiview_visual_servo_shift_3d(tmp_path: Path) -> None:
    be = MockBackend()
    rt, ns = _build_api(be, tmp_path)

    # Aim right wrist camera toward p_true so both head and right_wrist view p_true and p_goal cleanly!
    p_true = np.array([0.14, -0.14, 0.86], dtype=np.float64)
    p_goal = np.array([0.165, -0.115, 0.835], dtype=np.float64)
    obs_mv = ns["look_down"]("right", [0.15, -0.13, 0.85], height_above_m=0.22)
    assert obs_mv["status"] == "tracking_reached"
    obs = rt.obs
    uv_measured: dict[str, list[float]] = {}
    uv_goals: dict[str, list[float]] = {}

    for cam in ("head", "right_wrist"):
        frame = obs.cameras[cam]
        uv_t, z_t = geo.project_world_points(frame.intrinsics, frame.extrinsics, p_true.reshape(1, 3))
        uv_g, z_g = geo.project_world_points(frame.intrinsics, frame.extrinsics, p_goal.reshape(1, 3))
        assert float(z_t[0]) > 0.05 and float(z_g[0]) > 0.05
        ut, vt = float(uv_t[0, 0]), float(uv_t[0, 1])
        ug, vg = float(uv_g[0, 0]), float(uv_g[0, 1])
        uv_goals[cam] = [ug, vg]

        rgb = np.full(frame.rgb.shape, 95, dtype=np.uint8)
        yy, xx = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
        ball = (xx - ut) ** 2 + (yy - vt) ** 2 <= 9.0 ** 2
        rgb[ball] = np.array([235, 35, 40], dtype=np.uint8)
        be._last.cameras[cam] = replace(frame, rgb=rgb)

        reg = ns["measure_region"](cam, [round(ut) + 2, round(vt) - 2], tol=25.0)
        assert reg["ok"] is True
        assert np.linalg.norm(np.asarray(reg["centroid_pixel"]) - np.array([ut, vt])) < 0.8
        uv_measured[cam] = reg["centroid_pixel"]

    tri = ns["triangulate"]([("head", uv_measured["head"]), ("right_wrist", uv_measured["right_wrist"])])
    assert np.linalg.norm(np.asarray(tri["xyz"]) - p_true) < 0.002

    servo = ns["visual_servo_shift"](
        [
            ("head", uv_measured["head"], uv_goals["head"]),
            ("right_wrist", uv_measured["right_wrist"], uv_goals["right_wrist"]),
        ],
        tri["xyz"],
    )
    true_delta = p_goal - np.asarray(tri["xyz"])
    err_mm = float(np.linalg.norm(np.asarray(servo["delta_xyz"]) - true_delta)) * 1000.0
    assert err_mm < 2.5, f"2-view 3D Jacobian visual servo error {err_mm:.2f} mm"


def test_unreachable_orientation_returns_reachable_alternatives_and_sandbox_builtins(tmp_path: Path) -> None:
    be = MockBackend()
    rt, ns = _build_api(be, tmp_path)
    # Request an inverted upward-pointing pitch=-90 orientation at tabletop height -> unreachable as requested,
    # but reachable at the exact same grasp point with tilted/flipped orientations!
    res = ns["move_to"]("right", [0.20, -0.18, 0.84], yaw=0.0, pitch=-85.0, avoid_obstacles=False)
    assert res["status"] == "path_blocked"
    alts = res.get("reachable_alternatives") or []
    assert len(alts) >= 1
    # Verify applying the first suggested quaternion reaches the exact same grasp point!
    q_alt = alts[0]["quaternion"]
    res_alt = ns["move_to"]("right", [0.20, -0.18, 0.84], quaternion=q_alt, avoid_obstacles=False)
    assert res_alt["status"] == "tracking_reached"
    assert np.linalg.norm(rt.grasp_point("right") - np.array([0.20, -0.18, 0.84])) < 0.004

    # Verify Sandbox supports chr, ord, hex, oct, bin, callable cleanly.
    sess = ProgramSession(rt)
    receipt, _ = sess.execute("labels = [chr(65 + i) for i in range(4)]; print(labels, ord('A'), hex(16), callable(move_to))")
    assert receipt["ok"] is True
    assert "['A', 'B', 'C', 'D'] 65 0x10 True" in receipt["stdout"]


def test_standard_rpc_keepalive_validates_every_action_chunk(tmp_path: Path, monkeypatch) -> None:
    adapter_root = Path(__file__).resolve().parents[2]
    xpl = types.ModuleType("XPolicyLab")
    xpl_mt = types.ModuleType("XPolicyLab.model_template")
    xpl_utils = types.ModuleType("XPolicyLab.utils")
    xpl_ac = types.ModuleType("XPolicyLab.utils.action_chunks")

    class _StubModelTemplate:
        pass

    validated_chunks: list = []

    def _validate(actions, env=None):
        del env
        assert isinstance(actions, list) and len(actions) == 1 and "left_arm_joint_state" in actions[0]
        validated_chunks.append(actions)

    xpl_mt.ModelTemplate = _StubModelTemplate
    xpl_ac.validate_action_chunk = _validate
    monkeypatch.setitem(sys.modules, "XPolicyLab", xpl)
    monkeypatch.setitem(sys.modules, "XPolicyLab.model_template", xpl_mt)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils", xpl_utils)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils.action_chunks", xpl_ac)
    monkeypatch.syspath_prepend(str(adapter_root))

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    deploy_mod = _load("knowin_std_deploy", adapter_root / "deploy.py")
    model_mod = _load("knowin_std_model", adapter_root / "model.py")

    from tests.test_host_and_isolation import _FakeTaskEnv

    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    monkeypatch.setenv("KNOWIN_AGENT_TRACE_DIR", str(tmp_path / "std_rpc_traces"))

    def _slow_thinking_runner(cfg, run_dir, backend):
        del cfg, run_dir
        time.sleep(0.05)  # Exceeds ws_keepalive_s=0.02 -> emits standard validated locked-hold keepalive!
        cur = backend.observe()
        cmds = {a: ArmCommand(ee_pose=None, gripper=1.0, joints=cur.arms[a].joints) for a in ("left", "right")}
        out = backend.step(cmds)
        assert out.observation.tick >= 1
        return {"stop_reason": "finished", "executions": 1}

    sim_model = model_mod.Model(
        {"task_name": "mock_task", "action_type": "joint", "ws_keepalive_s": 0.02},
        episode_runner=_slow_thinking_runner,
    )

    class _Client:
        def call(self, func_name: str, obs=None):
            fn = getattr(sim_model, func_name)
            return fn() if obs is None else fn(obs)

    env = _FakeTaskEnv(max_steps=4)
    deploy_mod.eval_one_episode(env, _Client())
    assert len(validated_chunks) == len(env.actions_taken) == 4


def test_v1_1_container_release_in_place_turn_fold_hinge_move_path_and_contact_stall(tmp_path: Path) -> None:
    # 1. Honest contact-resistance stall (>7.5 mm short on spring actuator) reports 'contact_stopped' + unreached_mm.
    stop_z = 0.8285
    be_lever = _InertialPdMock(max_rad_per_tick=0.085, contact_plane_z=stop_z)
    rt_l, ns_l = _build_api(be_lever, tmp_path / "lever")
    be_lever.tool_offset_flange = np.array([0.145, 0.0, 0.0], dtype=np.float64)
    ns_l["move_to"]("right", [0.18, -0.18, 0.86], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    press_res = ns_l["move_to"](
        "right", [0.18, -0.18, 0.815], yaw=0.0, pitch=90.0, path="line", slow_mode=True, allow_contact=True, avoid_obstacles=False
    )
    assert press_res["status"] == "contact_stopped", f"13.5mm stall lied as tracking_reached: {press_res}"
    assert press_res["unreached_mm"] > 10.0

    # 1b. place() obstructed >25 mm above target keeps grip closed and recovers hover cleanly!
    ns_l["set_gripper"]("right", 0.0, settle_steps=2)
    obs_blk = ns_l["place"]("right", [0.18, -0.18, 0.790], yaw=0.0, pitch=90.0, hover_m=0.07)
    assert obs_blk["status"] == "target_obstructed", f"expected target_obstructed when blocked above target: {obs_blk}"
    assert float(rt_l.obs.arms["right"].gripper_command) < 0.20

    # 2. Container-aware release_supported at z=0.90 (14 cm above table) inside a recorded container NEVER yanks upward!
    class _StaticSceneMock(MockBackend):
        def _render_rgb(self, cam_name: str) -> np.ndarray:
            del cam_name
            return np.full((480, 640, 3), 135, dtype=np.uint8)

    be = _StaticSceneMock()
    rt, ns = _build_api(be, tmp_path / "v11")
    rt.ledger.record("open_container", np.array([0.18, -0.18, 0.83]), length_m=0.18, width_m=0.18, top_z=0.90, min_z=0.765)
    ns["move_to"]("right", [0.18, -0.18, 0.90], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns["set_gripper"]("right", 0.15, settle_steps=2)
    rt.motion._holding_intent["right"] = True
    rel_box = ns["release_supported"]("right", probe_support=True, probe_dz_m=0.020)
    assert rel_box["status"] == "released_supported"

    # 3. dither_insert(..., entry_xyz=..., frame='tool') + turn_in_place(..., frame='tool') keeps grip closed and zero drift!
    ns["move_to"]("left", [-0.18, -0.18, 0.89], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns["set_gripper"]("left", 0.12, settle_steps=2)
    rt.motion._holding_intent["left"] = True
    shaft_tip0 = rt.grasp_point("left") + np.array([0.045, 0.025, -0.04], dtype=np.float64)
    ns["bind_tool_point"]("left", shaft_tip0, name="shaft_tip")
    hole_entry = np.array([-0.15, -0.15, 0.85], dtype=np.float64)
    ins = ns["dither_insert"]("left", [0.0, 0.0, -1.0], 0.028, entry_xyz=hole_entry, frame="tool")
    assert ins["status"] == "inserted"
    tp_inserted = rt.tool_point("left")
    assert tp_inserted is not None
    turn = ns["turn_in_place"]("left", -60.0, axis=[0.0, 0.0, 1.0], frame="tool")
    assert turn["status"] == "turned"
    assert abs(turn["executed_deg"] - (-60.0)) < 3.0
    assert turn["pivot_drift_mm"] < 1.5
    assert abs(float(rt.obs.arms["left"].gripper_command) - 0.12) < 1e-6

    # 4. fold_hinge sweeps both upward (-85 deg) and downward (+85 deg with surface floor!) hinged arcs.
    panel_start = np.array([0.16, -0.24, 0.84], dtype=np.float64)
    hinge_pt = np.array([0.16, -0.17, 0.84], dtype=np.float64)
    fold_up = ns["fold_hinge"]("right", panel_start, hinge_pt, [1.0, 0.0, 0.0], -85.0, gripper_width=0.35, pitch=75.0)
    assert fold_up["status"] == "folded", f"upward fold_hinge failed: {fold_up}"
    assert abs(fold_up["swept_deg"]) >= 75.0
    fold_down = ns["fold_hinge"]("right", panel_start, hinge_pt, [1.0, 0.0, 0.0], 85.0, gripper_width=0.35, pitch=75.0)
    assert fold_down["status"] == "folded", f"downward fold_hinge failed: {fold_down}"

    # 5. move_path blends a 4-waypoint container-clearing arc continuously.
    mp = ns["move_path"](
        "right",
        [[0.22, -0.24, 0.92], [0.16, -0.20, 0.95], [0.12, -0.16, 0.93], [0.14, -0.16, 0.86]],
        yaw=0.0,
        pitch=85.0,
        slow_last=True,
    )
    assert mp["status"] == "tracking_reached"
    assert mp["waypoints_completed"] == 4

    # 6. Safe read-only dir() works in Sandbox without leaking underscore/blocked attributes.
    sess = ProgramSession(rt)
    rcpt, _ = sess.execute("attrs = dir(get_observation().cameras['head']); print('rgb' in attrs, any(a.startswith('_') for a in attrs))")
    assert rcpt["ok"] is True
    assert "True False" in rcpt["stdout"]


def test_v12_sandbox_introspection_and_spring_contact_and_move_path_drop_hysteresis(tmp_path: Path) -> None:
    """Verify safe zero-reflection __class__/__name__/__doc__, progress-aware spring pressing, and move_path hysteresis."""
    be = _InertialPdMock(max_rad_per_tick=0.016, contact_plane_z=0.805)
    be.tool_offset_flange = np.array([0.145, 0.0, 0.0], dtype=np.float64)
    rt, ns = _build_api(be, tmp_path / "v12")
    sess = ProgramSession(rt)

    # 1. Safe zero-reflection introspection (__class__, __class__.__name__, __name__, __doc__) succeeds
    #    while __bases__ / __subclasses__ / __closure__ / Store remain strictly blocked!
    ok_rcpt, _ = sess.execute(
        "o = get_observation()\n"
        "c = o.cameras['head']\n"
        "print(c.__class__, c.__class__.__name__, move_to.__name__, len(move_to.__doc__) > 10)\n"
    )
    assert ok_rcpt["ok"] is True, ok_rcpt
    assert "<class 'CameraFrame'> CameraFrame move_to True" in ok_rcpt["stdout"]

    for bad_code in (
        "x = get_observation().cameras['head'].__class__.__bases__",
        "x = get_observation().cameras['head'].__class__.__subclasses__()",
        "x = get_observation.__closure__",
        "get_observation().cameras['head'].__class__ = int",
    ):
        bad_rcpt, _ = sess.execute(bad_code)
        assert bad_rcpt["ok"] is False, f"expected escape vector blocked: {bad_code}"

    # 2. Progress-aware allow_contact=True keeps pushing through viscous spring resistance all the way to bottom latch!
    be.max_rad_per_tick = 0.090
    ns["move_to"]("right", [0.22, -0.20, 0.875], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    be.max_rad_per_tick = 0.016  # heavy spring resistance during downward actuation
    press = ns["move_to"](
        "right",
        [0.22, -0.20, 0.805],
        yaw=0.0,
        pitch=90.0,
        path="line",
        slow_mode=True,
        step_m=0.004,
        settle_ticks=5,
        allow_contact=True,
        avoid_obstacles=False,
    )
    assert press["grasp_xyz"][2] <= 0.809, f"spring press quit mid-stroke: {press}"

    # 3. move_path thin-grasp hysteresis & fast free-air cruise with slow_last=True + step_m=0.005:
    be.max_rad_per_tick = 0.095
    rt.motion._holding_intent["left"] = True
    rt.motion._grasp_baseline["left"] = 0.010  # thin object (< THICK_GRASP_THRESHOLD)
    mp_thin = ns["move_path"](
        "left",
        [[-0.22, -0.22, 0.94], [-0.16, -0.20, 0.96], [-0.14, -0.18, 0.89]],
        yaw=0.0,
        pitch=85.0,
        slow_last=True,
        step_m=0.005,
        final_step_m=0.005,
    )
    assert mp_thin["status"] == "tracking_reached", f"thin grasp falsely aborted as dropped: {mp_thin}"
    assert mp_thin["ticks"] <= 34, f"intermediate cruise should stay brisk on slow_last: {mp_thin}"


def test_v13_dual_jaw_handover_and_demo_roi_aspect(tmp_path: Path) -> None:
    """Verify dual-jaw bimanual handover succeeds for orthogonal small-part transfer while blocking coplanar jaw pinch, and DemoVideo ROI preserves 1:1 aspect without corner-glare hijack."""
    from knowin_agent.perception.demo_video import _changed_roi_crops, _compose_roi_panel

    be = _InertialPdMock(max_rad_per_tick=0.14)
    rt, ns = _build_api(be, tmp_path / "v13")

    # Simulate left arm holding a small 25 mm object and handing it over in mid-air to right arm.
    transfer_pt = [0.0, -0.18, 0.96]
    mv_l = ns["move_to"]("left", [-0.14, -0.20, 0.95], yaw=0.0, pitch=20.0)
    assert mv_l["status"] == "tracking_reached"
    ns["set_gripper"]("left", 0.0)
    assert ns["arm_status"]("left")["holding"] != "no"

    # 1. Coplanar zero-offset handover (default left->right inward yaw=-90/+90, donor_roll=0, receiver_roll=0
    #    at identical point) must be rejected at 0 ticks on close precheck so closing jaws never pinch donor fingers.
    tick_before = rt.obs.tick
    bad_ho = ns["handover"](
        "left",
        "right",
        transfer_pt,
        donor_pitch=15.0,
        donor_roll=0.0,
        receiver_pitch=15.0,
        receiver_roll=0.0,
        approach_standoff_m=0.07,
    )
    assert bad_ho["status"] == "path_blocked", f"coplanar zero-offset handover should be blocked: {bad_ho}"
    assert bad_ho["stage"] == "receiver_grasp_precheck", bad_ho
    assert rt.obs.tick == tick_before, "failed handover precheck must spend 0 simulator ticks"

    # 2. Default orthogonal-roll handover (donor_roll=0, receiver_roll=90, default inward yaws -90/+90)
    #    on the same small part succeeds end-to-end!
    ok_ho = ns["handover"](
        "left",
        "right",
        transfer_pt,
        donor_pitch=15.0,
        receiver_pitch=15.0,
        approach_standoff_m=0.07,
    )
    assert ok_ho["status"] == "transferred", f"orthogonal small-object handover failed: {ok_ho}"
    assert ns["arm_status"]("right")["holding"] != "no"
    assert ns["arm_status"]("left")["opening"] > 0.90

    # 3. Pure-RGB demo ROI: when surface closure reduces internal texture edges
    #    (mean_eg < -1.5, elevated_mask=None), tiny high-edge border glare must never hijack the primary ROI.
    ref = np.full((480, 640, 3), 110, dtype=np.uint8)
    # High-texture region at center in ref (t=0) -> smooth uniform surface in cur (t=100%)
    yy, xx = np.ogrid[200:296, 270:366]
    checker = (((xx // 4) + (yy // 4)) % 2) * 120
    ref[200:296, 270:366] = np.clip(90 + checker[..., None], 0, 255).astype(np.uint8)
    cur = ref.copy()
    cur[200:296, 270:366] = 235  # uniform surface (large negative edge_gain, high energy)
    # Add tiny sharp specular glare speck in top-left room corner (positive edge_gain, <2% energy)
    cur[10:18, 12:20] = 250
    crops = _changed_roi_crops(cur, ref, max_clusters=2, elevated_mask=None)
    _, box0 = crops[0]
    assert box0[0] <= 318 <= box0[2] and box0[1] <= 248 <= box0[3], f"expected center closed box ROI, got {box0}"

    # 4. Dual-ROI panel preserves 1:1 square geometry without 2:1 horizontal squishing.
    sq = np.zeros((120, 120, 3), dtype=np.uint8)
    sq[20:100, 20:100] = 255  # 80x80 bright square
    panel = _compose_roi_panel([(sq, (0, 0, 120, 120)), (sq, (200, 0, 320, 120))], (400, 300))
    left_half = panel[:, :198, 0] > 128
    ys, xs = np.nonzero(left_half)
    drawn_w = int(xs.max() - xs.min() + 1)
    drawn_h = int(ys.max() - ys.min() + 1)
    assert abs(drawn_w - drawn_h) <= 3, f"expected 1:1 square preservation, got {drawn_w}x{drawn_h}"

    # 5. Zero-tick SceneLedger 3D OBB + Tapered Dual-Jaw AR visualizer renders cleanly with 0 ticks spent.
    rt.ledger.record(
        "target_box",
        np.array([0.0, -0.18, 0.81]),
        length_m=0.14,
        width_m=0.10,
        min_z=0.765,
        top_z=0.855,
        yaw_deg=18.0,
        tick=rt.obs.tick,
    )
    ns["bind_tool_point"]("right", [0.02, -0.16, 0.94], name="tool_tip")
    t_vis0 = rt.obs.tick
    vis = ns["visualize_scene_ledger"]()
    prev = ns["preview_plan"]("right", [0.0, -0.18, 0.89], frame="tool", camera="all", show_ledger=True)
    assert rt.obs.tick == t_vis0, "visualize_scene_ledger and preview_plan must spend 0 ticks"
    assert vis["status"] == "ok" and vis["drawn_per_camera"]["head"] == 1
    assert prev["status"] == "ok" and "tool_pixel" in prev

    # 6. Top-level reachable_alternatives helper + host-only per-tick ar_telemetry.jsonl stream.
    import json
    from knowin_agent.core.recorder import RunRecorder
    assert "reachable_alternatives(" in ns["describe"]("reachable_alternatives")
    alts = ns["reachable_alternatives"]([0.15, -0.18, 0.86], arm="right", yaw=20.0, pitch=90.0)
    assert isinstance(alts, list) and len(alts) >= 1
    rt.recorder = RunRecorder(tmp_path / "ar_rec")
    ns["wait"](ticks=2)
    ar_log = rt.recorder.run_dir / "ar_telemetry.jsonl"
    assert ar_log.exists()
    ar_rows = [json.loads(line) for line in ar_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(ar_rows) >= 2 and "arms" in ar_rows[-1] and "ledger" in ar_rows[-1]

    # 7. fold_hinge executes exact requested circular arc + analytical URDF capsule retraction without reopening.
    ns["clear_tool_point"]("right")
    ns["return_home"](open_grippers=True)
    hinge_pt = [0.060, -0.180, 0.814]
    start_up = [0.060, -0.180, 0.907]
    fh_res = ns["fold_hinge"](
        "right",
        start_up,
        hinge_pt,
        [1.0, 0.0, 0.0],
        90.0,
        steps=8,
        follow_orientation=False,
        yaw=90.0,
        pitch=60.0,
        overfold_deg=2.0,
        retract_m=0.045,
    )
    assert fh_res["status"] == "folded", fh_res
    assert fh_res["end_xyz"][2] <= 0.826, f"expected flush closed height near hinge_z=0.814, got {fh_res}"
    assert fh_res["retract"] is not None and fh_res["retract"]["status"] in ("tracking_reached", "contact_stopped")

    # 8. Explicit opt-in wait(..., stop_when_settled=True) exits early when quiet, while default wait() runs requested ticks.
    rt._saw_external_scene_motion = True
    rt._quiet_scene_ticks = 14
    w_exact = ns["wait"](ticks=20, settle_window=15)
    assert w_exact["early_settled"] is False and w_exact["waited_ticks"] == 20, w_exact
    rt._quiet_scene_ticks = 14
    w_optin = ns["wait"](ticks=50, stop_when_settled=True, settle_window=20)
    assert w_optin["early_settled"] is True and w_optin["waited_ticks"] == 6, w_optin


def test_cavity_multi_openings_ceiling_place_and_coaxial_guarded_insert(tmp_path: Path) -> None:
    """Verify multi-opening inspect_cavity + SceneLedger top_z registration, ceiling-aware place() over tall containers, and coaxial tilted guarded_insert with release."""
    be = _InertialPdMock(max_rad_per_tick=0.14)
    rt, ns = _build_api(be, tmp_path / "cavity_place_insert")

    # 1. Record a tall container (top_z = 0.965 m, where pure pitch=90 + 4 cm hang hits the arm's upper IK ceiling!)
    rt.ledger.record(
        "tall_container",
        np.array([0.02, -0.18, 0.86]),
        length_m=0.19,
        width_m=0.17,
        min_z=0.765,
        top_z=0.965,
        yaw_deg=0.0,
        tick=rt.obs.tick,
    )
    ns["move_to"]("right", [0.22, -0.18, 0.82], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns["set_gripper"]("right", 0.0, settle_steps=2)
    rt.motion._holding_intent["right"] = True
    rt.motion._held_hang_m["right"] = 0.045

    pl_res = ns["place"]("right", [0.02, -0.18, 0.790], yaw=90.0, pitch=90.0)
    assert pl_res["status"] == "placed", f"ceiling-aware tall-container place failed: {pl_res}"
    assert pl_res["hover"]["grasp_xyz"][2] >= 0.985, f"expected hover above top_z+hang, got {pl_res['hover']}"
    assert pl_res["retreat"]["grasp_xyz"][2] >= 0.985, f"expected vertical retreat above top_z, got {pl_res['retreat']}"

    # 2. Coaxial tilted guarded_insert seats an oblong part's lower end below rim_z and withdraws above top_z,
    #    including when frame='tool' (bound part center) AND leading_extent_m are both supplied.
    ns["move_to"]("right", [0.22, -0.18, 0.82], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    ns["set_gripper"]("right", 0.0, settle_steps=2)
    rt.motion._holding_intent["right"] = True
    ins_res = ns["guarded_insert"](
        "right",
        [-0.04, -0.14, 0.808],
        axis="coaxial",
        leading_extent_m=0.025,
        yaw=0.0,
        pitch=42.0,
        depth_m=0.018,
        approach_m=0.06,
        release_width=0.80,
        retract_m=0.07,
    )
    assert ins_res["status"] == "seated", f"coaxial tilted guarded_insert failed: {ins_res}"
    assert ins_res["measured_depth_m"] >= 0.015
    assert float(rt.obs.arms["right"].gripper_command) >= 0.79

    ns["move_to"]("right", [0.18, -0.20, 0.85], yaw=0.0, pitch=40.0, avoid_obstacles=False)
    ns["set_gripper"]("right", 0.0, settle_steps=2)
    rt.motion._holding_intent["right"] = True
    gp_now = np.asarray(ns["arm_status"]("right")["grasp_xyz"], dtype=np.float64)
    ns["bind_tool_point"]("right", (gp_now + np.array([-0.004, 0.003, 0.003])).tolist(), name="part_center")
    ins_tool = ns["guarded_insert"](
        "right",
        [0.04, -0.22, 0.808],
        axis="coaxial",
        leading_extent_m=0.026,
        frame="tool",
        yaw=0.0,
        pitch=38.0,
        depth_m=0.012,
        release_width=0.70,
        retract_m=0.08,
    )
    assert ins_tool["status"] == "seated" and ins_tool["measured_depth_m"] >= 0.010, ins_tool


def test_inspect_cavity_superstructure_multi_openings_and_ledger_sync(tmp_path: Path) -> None:
    """Verify inspect_cavity separates elevated open-cover top_z from horizontal rim_z, extracts 4 distinct openings, reports open_azimuth_deg, and registers top_z in SceneLedger."""
    from dataclasses import replace
    from knowin_agent.perception.types import Mask

    class _TraySeg:
        def segment(self, frame, query, *, min_score=0.35):
            del query, min_score
            m = np.zeros(frame.shape, dtype=bool)
            m[160:320, 240:400] = True
            return [Mask(binary=m, score=0.95, box_xyxy=(240, 160, 400, 320))]

    class _FixedDepth:
        def __init__(self) -> None:
            self.arr: np.ndarray | None = None

        def depth(self, frame):
            del frame
            return self.arr

    class _UniformRgbMock(MockBackend):
        def _render_rgb(self, cam_name: str) -> np.ndarray:
            del cam_name
            return np.full((480, 640, 3), 130, dtype=np.uint8)

    be = _UniformRgbMock()
    dsrc = _FixedDepth()
    rt = RobotRuntime(be, segmenter=_TraySeg(), depth_source=dsrc, run_dir=tmp_path / "tray_cav")
    hc = rt.obs.cameras["head"]
    assert hc.intrinsics is not None and hc.extrinsics is not None

    # Build a calibrated depth map: horizontal deck at z=0.808, standing rear panel (y=160..195) at z=0.925,
    # and 4 recessed circular wells at z=0.775 inside the lower deck (y=200..315).
    h, w = hc.shape
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    orig, dirs = geo.world_rays(hc.intrinsics, hc.extrinsics, uu.ravel(), vv.ravel())
    z_plane = np.full((h, w), 0.765, dtype=np.float64)
    z_plane[196:320, 240:400] = 0.808
    z_plane[160:196, 240:400] = 0.925  # upright open cover behind the 4 openings
    for wy, wx in ((228, 282), (228, 358), (286, 282), (286, 358)):
        well = (vv - wy) ** 2 + (uu - wx) ** 2 <= 16.0 ** 2
        z_plane[well] = 0.775

    # Convert world Z to camera optical depth along each ray: p = orig + t * dir, depth = dot(p - cam_pos, cam_z).
    t_ray = (z_plane.ravel() - float(orig[2])) / dirs[:, 2]
    pts_w = orig[None, :] + t_ray[:, None] * dirs
    cam_z_axis = hc.extrinsics[:3, 2]
    dsrc.arr = ((pts_w - orig[None, :]) @ cam_z_axis).reshape(h, w).astype(np.float32)
    rt.perceiver.clear_cache()

    cav = rt.inspect_cavity("compartment receptacle")
    assert cav["status"] == "measured"
    assert abs(cav["rim_z"] - 0.808) <= 0.008, f"standing cover skewed rim_z: {cav}"
    assert cav["top_z"] >= 0.915, f"missed elevated superstructure top_z: {cav}"
    assert cav["open_azimuth_deg"] is not None and -135.0 <= cav["open_azimuth_deg"] <= -45.0, cav
    assert len(cav["openings"]) == 4, f"expected 4 individual openings, got {cav['openings']}"
    entry = rt.ledger.support_below(cav["center_xyz"])
    assert entry is not None and entry.top_z >= 0.915, "inspect_cavity must record top_z in SceneLedger"

    # Simulate downward monocular scale drift after repositioning (z shifted underground by -30 mm and rear cover flattened):
    # support-plane anchoring must keep floor_z >= support_z and monotonic SceneLedger top_z must preserve >= 0.915 m.
    z_drifted = z_plane.copy() - 0.030
    z_drifted[160:196, 240:400] = 0.812 - 0.030
    t_ray2 = (z_drifted.ravel() - float(orig[2])) / dirs[:, 2]
    pts_w2 = orig[None, :] + t_ray2[:, None] * dirs
    dsrc.arr = ((pts_w2 - orig[None, :]) @ cam_z_axis).reshape(h, w).astype(np.float32)
    rt.perceiver.clear_cache()
    cav2 = rt.inspect_cavity("compartment receptacle")
    assert cav2["floor_z"] >= 0.765 - 1e-4, f"underground floor_z not anchored to support_z: {cav2}"
    assert cav2["top_z"] >= 0.915, f"monotonic container top_z lost after foreshortened re-scan: {cav2}"


def test_v14_physx_overshoot_unwedge_recovery_anti_whip_and_full_video_buffer(tmp_path: Path) -> None:
    """Verify recovery from severe PhysX joint-limit/under-table overshoot, proximal anti-whip step cap, and full-episode video buffer."""
    from knowin_agent.backends.robodojo.video import FrameRecorder
    from knowin_agent.robot_model.arx_x5 import LOWER_LIMITS, UPPER_LIMITS

    rec = FrameRecorder()
    assert rec.max_frames >= 1200, f"FrameRecorder should record full 2400-tick episodes from t=0, got {rec.max_frames}"

    be = _InertialPdMock(max_rad_per_tick=0.085)
    rt, ns = _build_api(be, tmp_path / "v14")

    # Simulate a severe PhysX rigid-body depenetration overshoot pushing right arm joints past URDF limits
    # and below the support plane (j1=4.177 > 3.1, j2=-1.024 < 0.0, j3=-2.526 < -1.75).
    q_bad = np.array([1.2602, 4.1772, -1.0235, -2.5259, 0.0063, 0.4489], dtype=np.float64)
    be._joints["right"] = q_bad.copy()
    be._last = be._render_obs()
    rt._obs = be._last

    # 1. plan_joint must NOT deadlock forever with 'joint trajectory exceeds joint limits': it must prepend
    #    a smooth table-clearing recovery prefix and cap proximal shoulder/elbow steps <= 0.125 rad/tick.
    home_flange = rt.governor.origin["right"]
    pl = rt.planner.plan("right", q_bad, home_flange, path="joint")
    assert pl.ok is True, f"plan_joint deadlocked on PhysX overshoot state: {pl}"
    prev_q = q_bad
    for wp in pl.waypoints:
        dq_prox = float(np.max(np.abs(wp[:3] - prev_q[:3])))
        assert dq_prox <= 0.125 + 1e-6, f"proximal shoulder/elbow step {dq_prox:.3f} rad exceeds anti-whip cap"
        prev_q = wp
    assert np.all(pl.waypoints[-1] >= LOWER_LIMITS - 1e-4) and np.all(pl.waypoints[-1] <= UPPER_LIMITS + 1e-4)

    # 2. return_home on a finite-velocity inertial arm must un-wedge from q_bad and converge cleanly to origin!
    rh = ns["return_home"](arms=["right"], open_grippers=True)
    assert rh["status"] == "at_initial_pose" and rh["at_origin"] is True, f"return_home failed from q_bad: {rh}"
    assert rt.governor.origin_distance()["right"]["position_m"] <= 0.012

    # 3. Also verify fallback direct_joint_home path when move_to is bypassed (e.g. bimanual blockage).
    be._joints["right"] = q_bad.copy()
    be._last = be._render_obs()
    rt._obs = be._last
    orig_move_to = rt.motion.move_to
    rt.motion.move_to = lambda *a, **kw: {"status": "path_blocked"}
    try:
        rh_direct = ns["return_home"](arms=["right"], open_grippers=False)
    finally:
        rt.motion.move_to = orig_move_to
    assert rh_direct["status"] == "at_initial_pose" and rh_direct["at_origin"] is True, rh_direct
    assert rh_direct["moves"]["right"]["path"] == "direct_joint_home"
    assert rh_direct["moves"]["right"]["status"] == "tracking_reached"


def test_v141_single_arm_return_home_and_soft_pace_advisory(tmp_path: Path) -> None:
    be = _InertialPdMock(max_rad_per_tick=0.10)
    rt, ns = _build_api(be, tmp_path / "v141")

    # Move both arms away from origin, then return ONLY left arm: left should confirm selected_at_initial_pose
    # while overall at_origin remains False (since right arm is still deployed in workspace).
    ns["move_to"]("left", [-0.18, -0.18, 0.88], yaw=0.0, pitch=85.0, avoid_obstacles=False)
    ns["move_to"]("right", [0.18, -0.18, 0.88], yaw=0.0, pitch=85.0, avoid_obstacles=False)
    rh_left = ns["return_home"](arms=["left"], open_grippers=True)
    assert rh_left["status"] == "selected_at_initial_pose", rh_left
    assert rh_left["selected_at_origin"] is True
    assert rh_left["at_origin"] is False

    rh_all = ns["return_home"](open_grippers=True)
    assert rh_all["status"] == "at_initial_pose" and rh_all["at_origin"] is True

    # Positive pace_margin_ticks must NEVER inject retry-skipping branches; pace_target is 1.0x demo_ref
    # and format_live_context reports demo_ref + home_est honestly without deceptive inflated margin numbers.
    from knowin_agent.agents.context import format_live_context

    rt.demo_analyzer.reference_ticks = lambda: 100  # 1.0x demo_ref = 100
    be._tick = 65
    panel_pos = rt.governor.panel()
    assert panel_pos["pace_target_ticks"] == 100
    assert panel_pos["pace_margin_ticks"] > 0 and "pace_note" not in panel_pos, panel_pos
    ctx_txt = format_live_context(rt)
    assert "demo_ref=100" in ctx_txt and "home_est=" in ctx_txt and "margin=" not in ctx_txt, ctx_txt
    be._tick = 105
    panel_past = rt.governor.panel()
    assert panel_past["pace_margin_ticks"] <= 0 and "Approaching or past reference execution pace" in panel_past.get("pace_note", "")


def test_v15_helical_axial_rotate_step_auto_ik_yaw_and_pitch_advance(tmp_path: Path) -> None:
    be = _InertialPdMock(max_rad_per_tick=0.12)
    rt, ns = _build_api(be, tmp_path / "v15")

    start_pt = [0.22, -0.18, 0.830]
    ns["move_to"]("right", start_pt, yaw=-120.0, pitch=90.0, avoid_obstacles=False)
    res = ns["axial_rotate_step"](
        "right",
        start_pt,
        axis=(0.0, 0.0, 1.0),
        step_deg=-180.0,
        strokes=5,
        advance_per_stroke_m=0.0018,
        retract_z_m=0.0,
        pitch=90.0,
    )
    assert res["status"] == "completed", res
    assert res["strokes_completed"] == 5
    # 5 strokes * -1.8 mm = -9.0 mm axial advance along -Z, ending with fully open jaws (1.0).
    assert abs(res["total_delta_z_m"] - (-0.009)) <= 0.0025, res
    assert float(rt.obs.arms["right"].gripper_command) >= 0.99


def test_zoom_view_attaches_axis_aligned_deskew_previews_for_skewed_planar_shape(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw

    be = MockBackend()
    rt, ns = _build_api(be, tmp_path / "deskew")

    # Render an asymmetric two-stroke L/bracket planar shape rotated +37 deg CCW on a neutral tabletop background.
    tile = Image.new("RGB", (120, 120), (225, 225, 165))
    dr = ImageDraw.Draw(tile)
    dr.line([(36, 32), (82, 32)], fill=(195, 155, 55), width=14)
    dr.line([(80, 32), (52, 92)], fill=(195, 155, 55), width=14)
    rotated = tile.rotate(37.0, resample=Image.Resampling.BICUBIC, fillcolor=(225, 225, 165))

    canvas = np.full((480, 640, 3), (225, 225, 165), dtype=np.uint8)
    canvas[180:300, 220:340] = np.asarray(rotated, dtype=np.uint8)
    rt.obs.cameras["head"].rgb[...] = canvas

    info = ns["zoom_view"]("head", [205, 165, 355, 315], zoom=3, grid_step=25)
    assert info["status"] == "ok"
    previews = info.get("deskew_previews") or []
    assert len(previews) == 1, info
    rots = previews[0]["ccw_rotations_deg"]
    # Must recover the ~-37 deg CCW de-rotation that restores the top crossbar horizontally!
    assert any(abs(r - (-37.0)) <= 6.0 for r in rots), f"expected ~-37 deg de-skew rotation in {rots}"


def test_physx_multi_revolution_wrap_unwrap_fast_return_home_and_blowup_breaker(tmp_path: Path) -> None:
    """Verify 2*pi*k PhysX depenetration wraparound does not trigger 5-turn table collisions or 385-tick return_home loops."""
    from knowin_agent.backends.robodojo.kinematics import TWO_PI, unwrap_physx_joints

    be = _InertialPdMock(max_rad_per_tick=0.10)
    rt, ns = _build_api(be, tmp_path / "wrap_v4")

    # 1. Inject exact +5 / -5 revolution PhysX wraparound like Isaac Sim articulated tunneling (+31.76, -29.25 rad).
    q_wrapped = np.array([-1.68, 0.344 + 5.0 * TWO_PI, 2.166 - 5.0 * TWO_PI, -1.52, 0.16, -0.44], dtype=np.float64)
    q_can, branch = unwrap_physx_joints(q_wrapped)
    assert np.allclose(branch, [0.0, 5.0 * TWO_PI, -5.0 * TWO_PI, 0.0, 0.0, 0.0])
    assert abs(float(q_can[1]) - 0.344) < 1e-6 and abs(float(q_can[2]) - 2.166) < 1e-6

    be._joints["right"] = q_wrapped.copy()
    be._last = be._render_obs()
    rt._obs = be._last
    rt.executor.sync_hold_joints("right", q_wrapped)

    # 2. check_reach & preflight_route must compute true <220 deg travel on the active branch (never ~1950 deg).
    chk = ns["check_reach"]([0.18, -0.20, 0.88], yaw=0.0, pitch=90.0, arms=("right",))["right"]
    assert chk["reachable"] is True and float(chk["joint_travel_deg"]) < 220.0, chk
    pf = ns["preflight_route"]("right", [[0.18, -0.20, 0.90], [0.18, -0.20, 0.86]], yaw=0.0, pitch=90.0)
    assert pf["reachable"] is True and float(pf["total_travel_deg"]) < 260.0, pf

    # 3. return_home must converge to exact t=0 SE(3) pose in <= 55 ticks without unwinding 5 revolutions!
    t0 = rt.obs.tick
    rh = ns["return_home"](arms=["right"], open_grippers=True, clear_lift_m=0.0)
    elapsed = rt.obs.tick - t0
    assert rh["status"] in ("at_initial_pose", "selected_at_initial_pose"), rh
    assert elapsed <= 55, f"return_home burned {elapsed} ticks trying to unwind multi-revolution wrap: {rh}"
    assert rt.governor.origin_distance()["right"]["position_m"] <= 0.012

    # 4. Also verify direct_joint_home fallback on wrapped joints stays fast (<= 55 ticks).
    be._joints["right"] = q_wrapped.copy()
    be._last = be._render_obs()
    rt._obs = be._last
    orig_move_to = rt.motion.move_to
    rt.motion.move_to = lambda *a, **kw: {"status": "path_blocked"}
    try:
        t1 = rt.obs.tick
        rh_fb = ns["return_home"](arms=["right"], open_grippers=False, clear_lift_m=0.0)
        elapsed_fb = rt.obs.tick - t1
    finally:
        rt.motion.move_to = orig_move_to
    assert rh_fb["status"] in ("at_initial_pose", "selected_at_initial_pose"), rh_fb
    assert elapsed_fb <= 55, f"direct_joint_home fallback burned {elapsed_fb} ticks: {rh_fb}"

    # 5. Single-tick uncommanded >1.5 rad PhysX joint jump during move_path aborts immediately on tick 1.
    orig_step = be.step
    injected = {"fired": False}

    def _blowup_step(commands):
        out = orig_step(commands)
        if not injected["fired"]:
            injected["fired"] = True
            be._joints["right"][1] += 5.0 * TWO_PI
            be._last = be._render_obs()
            return type(out)(be._last, episode_over=out.episode_over, reason=out.reason)
        return out

    be.step = _blowup_step
    try:
        t2 = rt.obs.tick
        mp = ns["move_path"]("right", [[0.18, -0.20, 0.90], [0.10, -0.18, 0.88]], yaw=0.0, pitch=80.0)
        elapsed_mp = rt.obs.tick - t2
    finally:
        be.step = orig_step
    assert mp["status"] == "blocked", mp
    assert elapsed_mp == 1, f"expected immediate 1-tick circuit breaker on PhysX wrap, got {elapsed_mp} ticks"


def test_changed_roi_crops_includes_secondary_elevated_receptacle(tmp_path: Path) -> None:
    """Verify _changed_roi_crops includes a stationary 3D-elevated destination receptacle alongside a vacated source."""
    from knowin_agent.perception.demo_video import _changed_roi_crops

    del tmp_path
    ref = np.full((480, 640, 3), 135, dtype=np.uint8)
    # Source container on right (x=400..500, y=200..300) changes heavily between ref and cur.
    ref[200:300, 400:500] = 220
    # Stationary closed receptacle on left (x=220..300, y=200..280) looks nearly identical externally.
    ref[200:280, 220:300] = 240
    cur = ref.copy()
    cur[200:300, 400:500] = 90  # source emptied

    elev = np.zeros((480, 640), dtype=bool)
    elev[200:280, 220:300] = True
    elev[200:300, 400:500] = True

    crops = _changed_roi_crops(cur, ref, max_clusters=2, elevated_mask=elev)
    assert len(crops) == 2, f"expected dual ROI covering both receptacle and source, got {len(crops)}"
    boxes = [b for _, b in crops]
    assert any(b[0] <= 260 <= b[2] and b[1] <= 240 <= b[3] for b in boxes), boxes
    assert any(b[0] <= 450 <= b[2] and b[1] <= 250 <= b[3] for b in boxes), boxes


def test_dynamic_strike_overtravel_floor_and_move_path_intermediate_cruise(tmp_path: Path) -> None:
    """Verify dynamic_strike enforces >=14 mm PD overtravel past target plane even when caller passes tiny overtravel_m, and move_path keeps non-terminal free-air carrying segments at cruise speed."""
    be = _InertialPdMock(max_rad_per_tick=0.11)
    rt, ns = _build_api(be, tmp_path / "v7_strike_cruise")

    ns["move_to"]("right", [0.18, -0.18, 0.89], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    st = ns["dynamic_strike"]("right", [0.18, -0.18, 0.835], approach_height_m=0.05, overtravel_m=0.004, retract_height_m=0.05)
    assert st["status"] == "struck" and st["reached_target_plane"] is True, st
    assert st["plane_penetration_mm"] >= 0.5, f"expected real plane crossing (>=0.5 mm), got {st}"

    ns["set_gripper"]("left", 0.0)
    mp = ns["move_path"](
        "left",
        [[-0.22, -0.22, 0.94], [-0.14, -0.22, 0.95], [-0.08, -0.20, 0.94], [-0.08, -0.20, 0.88]],
        yaw=0.0,
        pitch=85.0,
        slow_last=False,
        step_m=0.010,
    )
    assert mp["status"] == "tracking_reached", mp
    assert mp["ticks"] <= 30, f"free-air intermediate segments should cruise briskly even when slow_last=False: {mp}"


def test_stale_holding_intent_cleared_before_empty_move_and_observer_standoff(tmp_path: Path) -> None:
    """Verify stationary thick-grasp loss clears stale _holding_intent before subsequent empty-arm recovery motion, tapered 8 mm neck retention does not falsely abort, and observer_view_candidates enforces standoff from a held object."""
    from dataclasses import replace

    be = MockBackend()
    rt, ns = _build_api(be, tmp_path / "v8_drop_and_observer")

    # 1. Simulate a thick grasp (opening=0.22 at cmd=0.0) that later slips out while stationary (opening -> 0.0).
    ns["set_gripper"]("left", 0.0)
    rt.motion._holding_intent["left"] = True
    rt.motion._grasp_baseline["left"] = 0.22
    be._last.arms["left"] = replace(be._last.arms["left"], gripper_command=0.0, gripper_opening=0.0)
    ns["wait"](ticks=1)

    rec = ns["move_path"](
        "left",
        [[-0.22, -0.22, 0.94], [-0.16, -0.22, 0.96]],
        yaw=-45.0,
        pitch=60.0,
    )
    assert rec["status"] == "tracking_reached", f"stale holding_intent caused phantom drop on empty recovery move: {rec}"
    assert rt.motion._holding_intent["left"] is False

    # 2. Tapered object shifting from 0.060 onto an 0.008 neck (>= 0.006) stays retained without false 'dropped'.
    rt.motion._holding_intent["left"] = True
    rt.motion._grasp_baseline["left"] = 0.060
    be._last.arms["left"] = replace(be._last.arms["left"], gripper_command=0.0, gripper_opening=0.008)
    obs_neck = be.observe()
    dropped, streak = rt.motion._check_drop("left", obs_neck, 1)
    assert not dropped and streak == 0

    # 3. When left arm is holding an object, right-arm observer_view_candidates enforces >= 0.16 m grasp standoff and includes grasp_xyz.
    rt.motion._holding_intent["left"] = True
    l_gp = rt.grasp_point("left")
    cands = ns["observer_view_candidates"]("right", l_gp.tolist(), distances_m=(0.18, 0.24, 0.30, 0.36), pitches_deg=(25.0, 45.0, 65.0))
    for c in cands:
        assert "grasp_xyz" in c and "flange_xyz" in c
        assert float(np.linalg.norm(np.asarray(c["grasp_xyz"]) - l_gp)) >= 0.159, c

    # 4. On a zero-lag arm, closed-loop dynamic_strike cuts off immediately on plane crossing (<= 11 mm, never grinding >= 13.5 mm for 6 ticks).
    ns["move_to"]("right", [0.18, -0.18, 0.89], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    st_fast = ns["dynamic_strike"]("right", [0.18, -0.18, 0.835], approach_height_m=0.05, overtravel_m=0.008, retract_height_m=0.05)
    assert st_fast["status"] == "struck" and st_fast["reached_target_plane"] is True, st_fast
    assert 2.0 <= st_fast["plane_penetration_mm"] <= 12.0, f"expected clean immediate contact rebound, got {st_fast}"


def test_carrying_allow_contact_caps_pd_windup_and_syncs_hold_joints(tmp_path: Path) -> None:
    """Verify drop-guarded payload transport with allow_contact=True caps joint lag wind-up on solid contact and syncs hold joints without restricting guard_drop=False compliant actuation."""
    from dataclasses import replace

    from knowin_agent.backends.base import ArmCommand

    be = MockBackend()
    rt, ns = _build_api(be, tmp_path / "v11_carrying_contact_cap")

    ns["move_to"]("left", [-0.18, -0.20, 0.94], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    frozen_q = be._last.arms["left"].joints.copy()
    rt.motion._holding_intent["left"] = True
    rt.motion._grasp_baseline["left"] = 0.25
    be._last.arms["left"] = replace(be._last.arms["left"], gripper_command=0.0, gripper_opening=0.25)

    max_windup_rad = 0.0
    orig_step = be.step

    def _rim_stalled_step(commands: dict[str, ArmCommand]) -> StepOutcome:
        nonlocal max_windup_rad
        out_raw = orig_step(commands)
        cmd_q = commands["left"].joints
        if cmd_q is not None:
            max_windup_rad = max(max_windup_rad, float(np.max(np.abs(cmd_q - frozen_q))))
        be._last.arms["left"] = replace(
            be._last.arms["left"],
            joints=frozen_q.copy(),
            ee_pose=rt.planner.fk("left", frozen_q),
            gripper_command=0.0,
            gripper_opening=0.25,
        )
        return replace(out_raw, observation=be._last)

    be.step = _rim_stalled_step  # type: ignore[method-assign]
    res = ns["move_path"](
        "left",
        [[-0.18, -0.20, 0.90], [-0.18, -0.20, 0.85], [-0.18, -0.20, 0.79]],
        yaw=0.0,
        pitch=90.0,
        allow_contact=True,
        step_m=0.010,
    )
    assert res["status"] == "contact_stopped", res
    assert max_windup_rad < 0.42, f"carrying allow_contact wound up full path ({max_windup_rad:.3f} rad) instead of capping at rim stall"
    assert float(np.max(np.abs(rt.executor._held_joints["left"] - frozen_q))) < 1e-4


def test_ik_near_gimbal_wait_antialiased_shimmer_and_guarded_seat_stop(tmp_path: Path) -> None:
    """Verify Clean-V13 first-principles upgrades:
    1) DLS IK converges on pitch=90/roll=90 lateral vertical-slot & outer-table poses;
    2) wait() 2x2 anti-aliasing + drift check settles sub-pixel high-frequency stripe shimmer;
    3) downward guarded carrying (allow_contact=False) stops cleanly upon upward rigid seat resistance.
    """
    from dataclasses import replace
    from knowin_agent.backends.base import ArmCommand, CameraFrame, StepOutcome

    be = MockBackend()
    rt, ns = _build_api(be, tmp_path / "v13_upgrades")

    # 1. Near-gimbal pitch=90, roll=90 lateral vertical-stand poses must converge cleanly.
    r1 = ns["check_reach"]([0.304, -0.055, 0.945], yaw=13.0, pitch=90.0, roll=90.0, arms=["right"])["right"]
    assert r1["reachable"] is True, r1
    r2 = ns["check_reach"]([0.304, -0.079, 0.951], yaw=13.0, pitch=90.0, roll=90.0, arms=["right"])["right"]
    assert r2["reachable"] is True, r2

    # 2. High-contrast 1-px vertical stripes oscillating out-of-phase (+/-22 intensity per column) must report settled.
    base_img = np.zeros((160, 224, 3), dtype=np.uint8)
    base_img[:, 0::2, :] = 190
    base_img[:, 1::2, :] = 70
    flip_tick = [0]
    orig_step = be.step

    def _shimmer_step(commands: dict[str, ArmCommand]) -> StepOutcome:
        out_raw = orig_step(commands)
        flip_tick[0] += 1
        img = base_img.copy()
        if flip_tick[0] % 2 == 1:
            img[40:104, 64:128:2, :] = 168
            img[40:104, 65:128:2, :] = 92
        hc = be._last.cameras["head"]
        be._last.cameras["head"] = CameraFrame(
            name=hc.name, rgb=img, intrinsics=hc.intrinsics, extrinsics=hc.extrinsics, depth=hc.depth
        )
        return replace(out_raw, observation=be._last)

    be.step = _shimmer_step  # type: ignore[method-assign]
    w_shim = ns["wait"](ticks=12, stop_when_settled=True, settle_window=4)
    assert w_shim["scene_settled"] is True and w_shim["early_settled"] is True and w_shim["waited_ticks"] <= 5, w_shim
    be.step = orig_step  # type: ignore[method-assign]

    # 3. Guarded downward carrying (allow_contact=False) stops advancing deeper waypoints within 2 ticks of rigid seat stop.
    ns["move_to"]("right", [0.10, -0.18, 0.92], yaw=20.0, pitch=90.0, avoid_obstacles=False)
    seat_q = be._last.arms["right"].joints.copy()
    rt.motion._holding_intent["right"] = True
    rt.motion._grasp_baseline["right"] = 0.45
    be._last.arms["right"] = replace(be._last.arms["right"], gripper_command=0.0, gripper_opening=0.45)
    max_cmd_dz_below_seat = 0.0
    seat_z = float(rt.planner.fk("right", seat_q).position[2])

    def _seat_stop_step(commands: dict[str, ArmCommand]) -> StepOutcome:
        nonlocal max_cmd_dz_below_seat
        out_raw = orig_step(commands)
        cmd_q = commands["right"].joints
        if cmd_q is not None:
            cmd_z = float(rt.planner.fk("right", cmd_q).position[2])
            max_cmd_dz_below_seat = max(max_cmd_dz_below_seat, seat_z - cmd_z)
        be._last.arms["right"] = replace(
            be._last.arms["right"],
            joints=seat_q.copy(),
            ee_pose=rt.planner.fk("right", seat_q),
            gripper_command=0.0,
            gripper_opening=0.45,
        )
        return replace(out_raw, observation=be._last)

    be.step = _seat_stop_step  # type: ignore[method-assign]
    down_res = ns["move_to"]("right", [0.10, -0.18, 0.85], yaw=20.0, pitch=90.0, path="linear", slow_mode=True)
    assert down_res["status"] == "blocked", down_res
    assert down_res["resistance_axis"] == "z_from_below", down_res
    assert max_cmd_dz_below_seat < 0.025, f"over-drove {max_cmd_dz_below_seat*1000:.1f} mm past rigid seat"


def test_coaxial_guarded_insert_open_standoff_ceiling_route_and_arrival_roi(tmp_path: Path) -> None:
    """Verify Clean-R3 general robotics upgrades:
    1) coaxial guarded_insert backs off toward the open wrist-approach side (never behind entry into an upright cover)
       and advances vertically (-Z) straight down the bore centerline without outward rim drift;
    2) preflight_route, check_reach, and move_path automatically relax top-down wrist tilt on high obstacle-clearing
       waypoints (z >= support_z + 0.185) while tabletop grasps estimate true carried hang height;
    3) _changed_roi_crops prioritizes arrival assemblies (positive foreground edge gain) over vacated elevated stands.
    """
    from dataclasses import replace
    from knowin_agent.perception.demo_video import _changed_roi_crops

    be = MockBackend()
    rt, ns = _build_api(be, tmp_path / "r3_upgrades")
    sup_z = float(rt.support_z)

    # 1. Record a tall rear-covered receptacle at y=-0.11 (top_z=0.925) and stage left arm holding an oblong part in front.
    rt.ledger.record("tall_receptacle", np.array([0.0, -0.11, 0.812]), length_m=0.14, width_m=0.08, min_z=sup_z, top_z=0.925)
    ns["move_to"]("left", [-0.03, -0.16, 0.88], yaw=-10.0, pitch=58.0, avoid_obstacles=False)
    be._last.arms["left"] = replace(be._last.arms["left"], gripper_command=0.0, gripper_opening=0.35)
    rt.motion._holding_intent["left"] = True
    rt.motion._grasp_baseline["left"] = 0.35

    max_y_seen = -1.0
    push_xys: list[np.ndarray] = []
    orig_move_to = rt.motion.move_to

    def _spy_move_to(arm: str, target_flange: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal max_y_seen
        gp_tgt = rt.planner.model.grasp_pose_from_flange(target_flange).position
        lbl = str(kwargs.get("label", ""))
        if "approach" in lbl:
            max_y_seen = max(max_y_seen, float(gp_tgt[1]))
            assert kwargs.get("avoid_obstacles") is False, "nearby open-side hover must not trigger arch_clear over lid"
        if "push" in lbl:
            push_xys.append(gp_tgt[:2].copy())
        return orig_move_to(arm, target_flange, *args, **kwargs)

    rt.motion.move_to = _spy_move_to  # type: ignore[method-assign]
    entry_pt = [-0.03, -0.115, 0.812]
    ins = ns["guarded_insert"](
        "left",
        entry_pt,
        axis="coaxial",
        yaw=-10.0,
        pitch=58.0,
        depth_m=0.014,
        step_m=0.007,
        leading_extent_m=0.028,
        release_width=0.65,
    )
    rt.motion.move_to = orig_move_to  # type: ignore[method-assign]
    assert ins["status"] == "seated", ins
    assert max_y_seen < entry_pt[1] - 0.015, f"approach standoff drifted behind entry ({max_y_seen:.4f} vs {entry_pt[1]:.4f})"
    assert len(push_xys) >= 2 and float(np.linalg.norm(push_xys[-1] - push_xys[0])) < 1e-4, f"vertical bore push drifted in XY: {push_xys}"

    # 2. Tall tabletop grasp (z = sup_z + 0.052) estimates realistic carried hang (~60 mm), and high z=1.02 route succeeds!
    ns["move_to"]("left", [-0.20, -0.20, sup_z + 0.052], yaw=-90.0, pitch=90.0, avoid_obstacles=False)
    be._last.arms["left"] = replace(be._last.arms["left"], gripper_command=0.30, gripper_opening=0.30)
    orig_step = be.step

    def _catch_tall_step(commands: Any) -> Any:
        out = orig_step(commands)
        cmd_g = float(be._last.arms["left"].gripper_command)
        be._last.arms["left"] = replace(be._last.arms["left"], gripper_opening=max(cmd_g, 0.28))
        return replace(out, observation=be._last)

    be.step = _catch_tall_step  # type: ignore[method-assign]
    ns["set_gripper"]("left", 0.0, settle_steps=2)
    hang_m, _ = rt.motion.held_envelope("left")
    assert hang_m >= 0.055, f"expected tall tabletop grasp hang >= 55 mm, got {hang_m}"

    high_pts = [[-0.20, -0.20, 1.02], [-0.04, -0.15, 1.02], [-0.04, -0.15, 0.86]]
    chk_hi = ns["check_reach"]([-0.04, -0.15, 1.02], yaw=-90.0, pitch=90.0, arms=("left",))["left"]
    assert chk_hi["reachable"] is True, chk_hi
    pf_hi = ns["preflight_route"]("left", high_pts, yaw=-90.0, pitch=90.0)
    assert pf_hi["reachable"] is True, pf_hi
    pf_mid_cross = ns["preflight_route"]("right", [[-0.014, -0.198, 0.935], [-0.035, -0.186, 0.928]], yaw=90.0, pitch=90.0)
    assert pf_mid_cross["reachable"] is True, pf_mid_cross
    pf_mid_shld = ns["preflight_route"]("left", [[-0.01, -0.39, 0.94], [-0.248, -0.382, 0.94]], yaw=-90.0, pitch=90.0)
    assert pf_mid_shld["reachable"] is True, pf_mid_shld
    mp_hi = ns["move_path"]("left", high_pts, yaw=-90.0, pitch=90.0)
    be.step = orig_step  # type: ignore[method-assign]
    assert mp_hi["status"] == "tracking_reached", mp_hi

    # 3. _changed_roi_crops prioritizes 2 newly occupied destinations over a large vacated elevated stand.
    h, w = 360, 640
    ref_img = np.full((h, w, 3), 210, dtype=np.uint8)
    cur_img = np.full((h, w, 3), 210, dtype=np.uint8)
    elev = np.zeros((h, w), dtype=bool)
    # Center elevated black stand (x=250..390, y=120..220): had bright textured panel at t=0, empty uniform black at t=end.
    ref_img[120:220, 250:390] = 35
    ref_img[130:205, 265:375] = 235
    ref_img[150:185, 290:350] = 80
    cur_img[120:220, 250:390] = 35
    elev[120:220, 250:390] = True
    # Left arrival stand (x=60..130, y=130..210) & Right arrival rack (x=490..545, y=130..215): gain sharp object edges in cur_img!
    for x0_a, x1_a in ((60, 130), (490, 545)):
        elev[130:215, x0_a:x1_a] = True
        cur_img[135:210, x0_a:x1_a] = 50
        cur_img[145:200:8, x0_a + 6 : x1_a - 6] = 230
    crops = _changed_roi_crops(cur_img, ref_img, max_clusters=2, elevated_mask=elev, min_secondary_ratio=0.06)
    assert len(crops) == 2
    cxs = sorted(0.5 * (box[0] + box[2]) for _, box in crops)
    assert cxs[0] < 200.0 and cxs[1] > 430.0, f"expected left & right arrival ROIs, got centers {cxs}"
