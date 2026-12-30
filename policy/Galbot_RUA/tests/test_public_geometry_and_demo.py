"""Functional & public-asset regression tests for Galbot-RUA (RoboDojo)."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest

from galbot_rua import driver
from galbot_rua.demo import storyboard
from galbot_rua.runtime.hosts import robodojo_kinematics as kin
from galbot_rua.runtime.hosts import robodojo_sight as sight
from galbot_rua.runtime.hosts import robodojo_tools as tools
from galbot_rua.runtime.robodojo import ArmState, State
from galbot_rua.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot


PKG_ROOT = Path(__file__).resolve().parents[1] / "galbot_rua"

PRIVATE_ENV_PATTERNS = (
    r"\b(?:10\.\d+|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+\b",
    r"/home/[A-Za-z0-9_.-]+/",
    r"sk-[A-Za-z0-9]{20,}",
)


def test_no_private_ips_or_credentials_in_package() -> None:
    violations: list[str] = []
    for path in sorted(PKG_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".md", ".yml", ".yaml", ".json"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in PRIVATE_ENV_PATTERNS:
            for m in re.finditer(pat, text):
                line = text.count("\n", 0, m.start()) + 1
                violations.append(f"{path.relative_to(PKG_ROOT)}:{line} matched {pat}")
    assert not violations, "Private addresses or credentials found:\n" + "\n".join(violations)


def test_public_embodiment_analytical_constants() -> None:
    # Exact pi/2 base yaw from public env_cfg/robot/dual_x5.yml
    assert kin.BASES["left"][1] == math.pi / 2.0
    assert kin.BASES["right"][1] == math.pi / 2.0
    # Public URDF prismatic stroke (2 * 0.044 = 0.088 m)
    assert math.isclose(kin.GRIPPER_JOINT_UPPER_M, 0.044, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(kin.GRIPPER_MAX_SPAN_M, 0.088, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(kin.TIP_OFFSET, 0.08657 + 0.0710, rel_tol=0, abs_tol=1e-9)
    # Public camera pinhole specs from env_cfg/camera/template.py
    assert math.isclose(sight.HEAD_FOCAL_PX, 640.0 * 10.0 / 22.212, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(sight.WRIST_FOCAL_PX, 640.0 * 13.0 / 20.955, rel_tol=0, abs_tol=1e-9)
    # Analytically derived wrist camera mount from X5A.urdf x robot_config.yml
    m = sight.WRIST_MOUNT_MATRIX
    assert m.shape == (4, 4)
    rot = m[:3, :3]
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-9)
    assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-9)
    opt_axis = -rot[:, 2]
    pitch_deg = math.degrees(math.atan2(-opt_axis[2], opt_axis[0]))
    assert math.isclose(pitch_deg, 30.0, abs_tol=0.05)


def test_rgb_robot_camera_meta_matches_analytical_views() -> None:
    q = (0.0, 0.5, 0.6, -0.8, 0.0, 0.0)
    pose_r = kin.fk("right", q)
    ee_pos = tuple(float(v) for v in pose_r[:3, 3])
    ee_quat = kin.quat_wxyz(pose_r[:3, :3])
    arm_st = ArmState(
        tcp_pos=tuple(float(v) for v in kin.tcp(pose_r)),
        pitch=0.0,
        yaw=0.0,
        roll=0.0,
        eef_pos=ee_pos,
        eef_quat=ee_quat,
        gripper=1.0,
        joints=q,
    )
    st = State(step=0, task="Move the target object.", left=arm_st, right=arm_st, truncated=False)

    class _StubRobot(RobodojoOfficialColourRobot):
        def __init__(self) -> None:
            pass

        def state(self, step: int = -1) -> State:
            del step
            return st

    stub = _StubRobot()
    head_meta = stub.camera_meta("cam_head")
    head_v = sight.head_view()
    assert np.allclose(head_meta["extrinsic_matrix"], head_v.pose, atol=1e-9)
    assert math.isclose(head_meta["intrinsic_matrix"][0][0], head_v.fx, abs_tol=1e-9)

    wrist_meta = stub.camera_meta("cam_right_wrist")
    wrist_v = sight.wrist_view([*ee_pos, *ee_quat])
    assert np.allclose(wrist_meta["extrinsic_matrix"], wrist_v.pose, atol=1e-9)
    assert math.isclose(wrist_meta["intrinsic_matrix"][0][0], wrist_v.fx, abs_tol=1e-9)


def _render_box_mask(
    view: sight.View, center_xy: tuple[float, float], size_xyz: tuple[float, float, float]
) -> np.ndarray:
    cx, cy = center_xy
    sx, sy, sz = size_xyz
    xs = np.linspace(cx - sx / 2.0, cx + sx / 2.0, 15)
    ys = np.linspace(cy - sy / 2.0, cy + sy / 2.0, 15)
    zs = np.linspace(kin.TABLE_Z, kin.TABLE_Z + sz, 15)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    r, c, d = view.project(pts)
    mask = np.zeros(view.shape, dtype=bool)
    ok = (d > 0.05) & (r >= 0) & (r < view.shape[0] - 1) & (c >= 0) & (c < view.shape[1] - 1)
    rr = np.round(r[ok]).astype(int)
    cc = np.round(c[ok]).astype(int)
    mask[rr, cc] = True
    grown = mask.copy()
    grown[1:] |= mask[:-1]
    grown[:-1] |= mask[1:]
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    return grown


def test_two_view_triangulation_and_single_view_table_fallback() -> None:
    head = sight.head_view()
    w_rot = kin.orientation(pitch=55.0, yaw=20.0, roll=0.0)
    w_pos = np.array([0.22, -0.22, kin.TABLE_Z + 0.34])
    w_quat = kin.quat_wxyz(w_rot)
    wrist = sight.wrist_view([*w_pos, *w_quat])

    box_xy = (0.04, -0.04)
    box_size = (0.06, 0.05, 0.08)
    m_head = _render_box_mask(head, box_xy, box_size)
    m_wrist = _render_box_mask(wrist, box_xy, box_size)
    assert m_head.sum() > 100 and m_wrist.sum() > 100

    res2 = sight.measure(sight.Sight(head, m_head), [[sight.Sight(wrist, m_wrist)]])
    assert res2 is not None
    assert res2["views"] == 2
    assert abs(res2["height_m"] - box_size[2]) < 0.015
    geo2 = tools.object_geometry(res2["points"])
    assert geo2 is not None
    assert abs(geo2["center_xyz"][0] - box_xy[0]) < 0.015
    assert abs(geo2["center_xyz"][1] - box_xy[1]) < 0.015
    assert abs(geo2["top_z"] - (kin.TABLE_Z + box_size[2])) < 0.015

    res1 = sight.measure(sight.Sight(head, m_head), [])
    assert res1 is not None
    assert res1["views"] == 1
    assert res1["height_m"] == 0.0
    geo1 = tools.object_geometry(res1["points"])
    assert geo1 is not None
    assert geo1["height_m"] == 0.0
    assert geo1["length_m"] > 0.02 and geo1["width_m"] > 0.02


def test_urdf_robot_self_masking() -> None:
    q_home = [0.0, 0.5, 0.6, -0.8, 0.0, 0.0]
    pose_r = kin.fk("right", q_home)
    ee_r = [*pose_r[:3, 3].tolist(), *kin.quat_wxyz(pose_r[:3, :3])]
    state = {
        "left_arm_joint_state": q_home,
        "right_arm_joint_state": q_home,
        "left_ee_joint_state": [0.8],
        "right_ee_joint_state": [0.8],
        "right_ee_pose": ee_r,
    }
    head = sight.head_view()
    mask = sight.robot_pixels(head, state)
    assert mask.shape == sight.IMAGE_SHAPE
    assert mask.sum() > 500
    housing_pt = pose_r[:3, 3] + pose_r[:3, 0] * 0.04
    far_pt = np.array([0.0, 0.35, kin.TABLE_Z + 0.01])
    hits = tools._on_robot(state, np.vstack([housing_pt, far_pt]))
    assert bool(hits[0]) is True
    assert bool(hits[1]) is False


class _MockEnv:
    def __init__(self, start_q: dict[str, list[float]], held_opening: float = 0.0) -> None:
        self.q = {arm: list(vals) for arm, vals in start_q.items()}
        self.g = {arm: 1.0 for arm in kin.ARMS}
        self.held_opening = held_opening
        self.step_count = 0

    def get_obs(self) -> dict[str, Any]:
        st: dict[str, Any] = {}
        for arm in kin.ARMS:
            st[f"{arm}_arm_joint_state"] = list(self.q[arm])
            st[f"{arm}_ee_joint_state"] = [self.g[arm]]
            pose = kin.fk(arm, self.q[arm])
            st[f"{arm}_ee_pose"] = [*pose[:3, 3].tolist(), *kin.quat_wxyz(pose[:3, :3])]
        return {"state": st, "vision": {}}

    def step(self, action: dict[str, list[float]]):
        self.step_count += 1
        for arm in kin.ARMS:
            self.q[arm] = list(action[f"{arm}_arm_joint_state"])
            cmd_g = float(action[f"{arm}_ee_joint_state"][0])
            self.g[arm] = max(cmd_g, self.held_opening) if cmd_g == 0.0 else cmd_g
        return self.get_obs(), 0.0, False, {"status": {"step": self.step_count, "over": False}}


class _MockPrimitives:
    def __init__(self, env: _MockEnv) -> None:
        self.env = env
        self._last_obs = env.get_obs()

    def _check_cancelled(self) -> None:
        return None


def test_motion_grip_and_home_contracts() -> None:
    start_q = {
        "left": [0.0, 0.6, 0.8, -0.9, 0.0, 0.0],
        "right": [0.0, 0.6, 0.8, -0.9, 0.0, 0.0],
    }
    env = _MockEnv(start_q, held_opening=0.5)
    prim = _MockPrimitives(env)

    cur_tcp = kin.tcp(kin.fk("right", start_q["right"]))
    target_xyz = [float(cur_tcp[0]), float(cur_tcp[1]) + 0.05, float(cur_tcp[2])]
    mv_ok = tools.move_pose(prim, start_q, target_xyz, arm="right")
    assert mv_ok["reached"] is True
    assert mv_ok["ik_error"] is None
    assert "lag_mm" in mv_ok

    steps_before = env.step_count
    mv_far = tools.move_pose(prim, start_q, [1.5, 1.5, 1.5], arm="right")
    assert mv_far["reached"] is False
    assert mv_far["steps_used"] == 0
    assert mv_far["ik_error"] is not None
    assert env.step_count == steps_before

    gr_hold = tools.grip(prim, arm="right", gripper=1)
    assert gr_hold["holding"] is True
    assert math.isclose(gr_hold["width_m"], round(0.088 * 0.5, 4), abs_tol=1e-4)
    env.held_opening = 0.0
    gr_empty = tools.grip(prim, arm="right", gripper=1)
    assert gr_empty["holding"] is False
    assert gr_empty["width_m"] == 0.0

    hm = tools.home(prim, start_q, arm="right")
    assert hm["reached"] is True
    assert "lifted_m" not in hm


def test_storyboard_kinematic_summary() -> None:
    t_len = 60
    eef = np.zeros((t_len, 16), dtype=float)
    eef[:, 3] = 1.0
    eef[:, 11] = 1.0
    eef[:, 7] = 1.0
    eef[:, 15] = 1.0
    eef[:, 8] = np.linspace(0.2, 0.0, t_len)
    eef[:, 9] = np.linspace(-0.2, 0.1, t_len)
    eef[:, 10] = 0.90 - 0.08 * np.sin(np.linspace(0.0, 2.0 * math.pi, t_len))
    eef[15:45, 15] = 0.25

    anchors, stages = storyboard.detect_event_anchors_from_eef(eef)
    assert len(anchors) >= 4
    assert len(stages) >= 4

    analysis = storyboard.extract_macro_cycles_from_eef(eef)
    assert analysis["cycle_count"] >= 1
    for cyc in analysis["cycles"]:
        assert "z_span_m" in cyc
    lines = storyboard.synthesize_cross_demo_summary([analysis])
    assert any("Macro-cycles across demos" in ln for ln in lines)


class _CountingModelClient:
    model = "gpt-6.3-astra"
    reasoning_effort = "max"
    last_response_model = "gpt-6.3-astra"
    last_response_id = "resp_test"
    unidentified_responses = 0
    model_drift_detected = False
    observed_response_models = ["gpt-6.3-astra"]

    def __init__(self, reply_text: str = "Valid demo plan.", raise_exc: Exception | None = None) -> None:
        self.calls: list[str] = []
        self.reply_text = reply_text
        self.raise_exc = raise_exc

    def decide(self, *, instructions: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]):
        self.calls.append("decision" if tools else "demo_synthesis")
        if self.raise_exc is not None:
            raise self.raise_exc
        if not tools:
            return (
                [{"type": "message", "content": [{"type": "output_text", "text": self.reply_text}]}],
                {"input_tokens": 100, "output_tokens": 20},
            )
        return (
            [{"type": "function_call", "name": "finish", "call_id": "c1", "arguments": '{"status":"success"}'}],
            {"input_tokens": 100, "output_tokens": 20},
        )


def test_mandatory_official_demo_gate(tmp_path: Path, monkeypatch) -> None:
    tool_calls: list[str] = []
    generic_instruction = "Move the target object onto the goal surface."

    def fake_execute_tool(name: str, args: dict[str, Any]):
        tool_calls.append(name)
        return {"images": ["cam_head.png"], "state": {}}, []

    mc1 = _CountingModelClient()
    with pytest.raises(driver.OfficialDemoRequiredError, match="official_demo_root is not configured"):
        driver.run_direct_episode(
            tool_reference_body="ref",
            official_instruction=generic_instruction,
            execute_tool=fake_execute_tool,
            model_client=mc1,
            official_demo_root=None,
            evidence_dir=tmp_path / "ev1",
        )
    assert tool_calls == []
    assert mc1.calls == []

    bad_dir = tmp_path / "bad_demo_root"
    bad_dir.mkdir()
    mc2 = _CountingModelClient()
    with pytest.raises(driver.OfficialDemoRequiredError, match="containing data/"):
        driver.run_direct_episode(
            tool_reference_body="ref",
            official_instruction=generic_instruction,
            execute_tool=fake_execute_tool,
            model_client=mc2,
            official_demo_root=bad_dir,
            evidence_dir=tmp_path / "ev2",
        )
    assert tool_calls == []
    assert mc2.calls == []

    empty_data_root = tmp_path / "empty_demo_root"
    (empty_data_root / "data").mkdir(parents=True)
    mc3 = _CountingModelClient()
    with pytest.raises(driver.OfficialDemoRequiredError, match="No unambiguous official task match"):
        driver.run_direct_episode(
            tool_reference_body="ref",
            official_instruction=generic_instruction,
            execute_tool=fake_execute_tool,
            model_client=mc3,
            official_demo_root=empty_data_root,
            evidence_dir=tmp_path / "ev3",
        )
    assert mc3.calls == []

    fake_overview = {
        "status": "ok",
        "demos_loaded": 1,
        "demos_loaded_ids": [0],
        "images_b64": ["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="],
        "summary_text": "Official demo summary",
        "stages_count": 3,
        "primary_demo_id": 0,
    }
    monkeypatch.setattr(driver, "_official_overview", lambda *a, **kw: fake_overview)

    mc4 = _CountingModelClient(reply_text="   ")
    with pytest.raises(driver.OfficialDemoRequiredError, match="empty brief"):
        driver.run_direct_episode(
            tool_reference_body="ref",
            official_instruction=generic_instruction,
            execute_tool=fake_execute_tool,
            model_client=mc4,
            official_demo_root=empty_data_root,
            evidence_dir=tmp_path / "ev4",
        )
    assert mc4.calls == ["demo_synthesis"]

    mc5 = _CountingModelClient(raise_exc=RuntimeError("transport glitch"))
    with pytest.raises(driver.OfficialDemoRequiredError, match="synthesis failed"):
        driver.run_direct_episode(
            tool_reference_body="ref",
            official_instruction=generic_instruction,
            execute_tool=fake_execute_tool,
            model_client=mc5,
            official_demo_root=empty_data_root,
            evidence_dir=tmp_path / "ev5",
        )
    assert mc5.calls == ["demo_synthesis"]


def test_calibrated_rgb_api_surface() -> None:
    """Verify the calibrated multi-view RGB perception and geometry tool surface."""
    from galbot_rua.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot
    from galbot_rua.runtime.submission import cells

    for method in ("back_project", "triangulate", "ray_at_z", "locate", "segment", "scene_diff"):
        assert hasattr(RobodojoOfficialColourRobot, method)
    assert cells.TOOLS == frozenset({
        "view_env_state",
        "move_pose",
        "move_both_pose",
        "preview_pose",
        "grip",
        "home",
        "locate",
        "back_project",
        "segment",
    })


def test_direct_client_streaming_retry_and_sam_fail_fast(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify DirectResponsesClient streams with backoff retries and Model._get_sam fails fast when missing."""
    import sys
    from types import ModuleType, SimpleNamespace
    from galbot_rua import model_client as mc

    if "XPolicyLab" not in sys.modules:
        xpl_pkg = ModuleType("XPolicyLab")
        xpl_mt = ModuleType("XPolicyLab.model_template")
        xpl_mt.ModelTemplate = object
        monkeypatch.setitem(sys.modules, "XPolicyLab", xpl_pkg)
        monkeypatch.setitem(sys.modules, "XPolicyLab.model_template", xpl_mt)
    import model as xpl_model

    monkeypatch.setattr(mc.time, "sleep", lambda _s: None)
    attempts = {"n": 0}

    class _FakeStream:
        def __init__(self, resp: Any):
            self._resp = resp

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def get_final_response(self):
            return self._resp

    class _FakeResponses:
        def stream(self, **kwargs):
            attempts["n"] += 1
            assert kwargs["store"] is False
            assert kwargs["parallel_tool_calls"] is False
            assert kwargs["include"] == ["reasoning.encrypted_content"]
            if attempts["n"] == 1:
                raise RuntimeError("HTTP 429 rate_limit_exceeded")
            return _FakeStream(
                SimpleNamespace(
                    id="resp_test_1",
                    status="completed",
                    model="gpt-6.3-astra",
                    output=[{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}],
                    usage={"input_tokens": 10, "output_tokens": 2},
                )
            )

    monkeypatch.setenv("GALBOT_STRICT_MODEL_MATCH", "1")
    client = mc.DirectResponsesClient(
        model="gpt-6.3-astra",
        reasoning_effort="low",
        max_retries=3,
        client=SimpleNamespace(responses=_FakeResponses()),
    )
    out, usage = client.decide(instructions="hi", history=[], tools=[])
    assert attempts["n"] == 2
    assert client.last_response_model == "gpt-6.3-astra"
    assert len(out) == 1 and usage == {"input_tokens": 10, "output_tokens": 2}

    # Missing SAM checkpoint must raise FileNotFoundError instead of silently returning None
    demo_root = tmp_path / "demos"
    (demo_root / "data").mkdir(parents=True)
    monkeypatch.delenv("GALBOT_SAM_CHECKPOINT", raising=False)
    monkeypatch.delenv("SAM3_CHECKPOINT_PATH", raising=False)
    monkeypatch.setenv("GALBOT_OFFICIAL_DEMO_ROOT", str(demo_root))
    monkeypatch.setenv("GALBOT_RUN_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(xpl_model, "_POLICY_DIR", tmp_path / "empty_policy")
    m = xpl_model.Model({"action_type": "joint", "env_cfg_type": "arx_x5"})
    with pytest.raises(FileNotFoundError, match="SAM 3.1 checkpoint not found"):
        m._get_sam()


def test_direct_client_retries_all_5xx_including_proxy_520(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all HTTP 5xx responses (e.g. Cloudflare 520/524) retry while 4xx client errors fail fast."""
    from types import SimpleNamespace
    from galbot_rua import model_client as mc

    class _StatusError(RuntimeError):
        def __init__(self, status_code: int, message: str = "http error"):
            super().__init__(message)
            self.status_code = status_code

    for code in (408, 409, 429, 500, 502, 503, 504, 520, 521, 522, 524, 530, 599):
        assert mc._is_retryable_error(_StatusError(code)), f"HTTP {code} should be retryable"
    for code in (400, 401, 403, 404, 413, 422):
        assert not mc._is_retryable_error(_StatusError(code)), f"HTTP {code} should fail fast"

    monkeypatch.setattr(mc.time, "sleep", lambda _s: None)
    attempts = {"n": 0}

    class _FakeStream:
        def __init__(self, resp: Any):
            self._resp = resp

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def get_final_response(self):
            return self._resp

    class _FakeResponses:
        def stream(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise _StatusError(520, "Error code: 520 - Web server is returning an unknown error")
            return _FakeStream(
                SimpleNamespace(
                    id="resp_test_520_recover",
                    status="completed",
                    model="gpt-6.3-astra",
                    output=[{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}],
                    usage={"input_tokens": 12, "output_tokens": 2},
                )
            )

    monkeypatch.setenv("GALBOT_STRICT_MODEL_MATCH", "1")
    client = mc.DirectResponsesClient(
        model="gpt-6.3-astra",
        reasoning_effort="low",
        max_retries=3,
        client=SimpleNamespace(responses=_FakeResponses()),
    )
    out, usage = client.decide(instructions="hi", history=[], tools=[])
    assert attempts["n"] == 2
    assert len(out) == 1 and usage == {"input_tokens": 12, "output_tokens": 2}


def test_direct_client_ignores_sse_keepalive_before_response_created(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SSE keepalive events emitted by proxies before response.created do not break streaming."""
    import json
    import httpx
    from openai import OpenAI
    from galbot_rua import model_client as mc

    sse_events = [
        {"type": "keepalive"},
        {"type": "ping"},
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_keepalive_ok",
                "object": "response",
                "created_at": 1700000000,
                "status": "in_progress",
                "model": "gpt-6.3-astra",
                "output": [],
                "parallel_tool_calls": False,
                "tools": [],
                "tool_choice": "auto",
            },
        },
        {"type": "keepalive"},
        {
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": "resp_keepalive_ok",
                "object": "response",
                "created_at": 1700000000,
                "status": "completed",
                "model": "gpt-6.3-astra",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "OK", "annotations": []}],
                    }
                ],
                "parallel_tool_calls": False,
                "tools": [],
                "tool_choice": "auto",
                "usage": {
                    "input_tokens": 20,
                    "input_tokens_details": {"cached_tokens": 10},
                    "output_tokens": 3,
                    "output_tokens_details": {"reasoning_tokens": 1},
                    "total_tokens": 23,
                },
            },
        },
    ]
    sse_body = "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events).encode("utf-8")
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        req_json = json.loads(request.content.decode("utf-8"))
        assert req_json.get("stream") is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    sdk_client = OpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        max_retries=0,
    )
    monkeypatch.setenv("GALBOT_STRICT_MODEL_MATCH", "1")
    client = mc.DirectResponsesClient(
        model="gpt-6.3-astra",
        reasoning_effort="low",
        max_retries=2,
        client=sdk_client,
    )
    out, usage = client.decide(instructions="hi", history=[], tools=[])
    assert calls["n"] == 1
    assert client.last_response_id == "resp_keepalive_ok"
    assert client.last_response_model == "gpt-6.3-astra"
    assert len(out) == 1
    assert (usage or {}).get("input_tokens") == 20


def test_direct_client_retries_truncated_sse_stream_without_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a truncated SSE stream (missing response.completed) automatically retries and recovers."""
    import json
    import httpx
    from openai import OpenAI
    from galbot_rua import model_client as mc

    monkeypatch.setattr(mc.time, "sleep", lambda _s: None)
    truncated_body = (
        "data: "
        + json.dumps(
            {
                "type": "response.created",
                "sequence_number": 0,
                "response": {
                    "id": "resp_trunc",
                    "object": "response",
                    "created_at": 1700000000,
                    "status": "in_progress",
                    "model": "gpt-6.3-astra",
                    "output": [],
                    "parallel_tool_calls": False,
                    "tools": [],
                    "tool_choice": "auto",
                },
            }
        )
        + "\n\n"
    ).encode("utf-8")
    complete_body = (
        truncated_body.decode("utf-8")
        + "data: "
        + json.dumps(
            {
                "type": "response.completed",
                "sequence_number": 1,
                "response": {
                    "id": "resp_recovered",
                    "object": "response",
                    "created_at": 1700000000,
                    "status": "completed",
                    "model": "gpt-6.3-astra",
                    "output": [
                        {
                            "id": "msg_2",
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "RECOVERED", "annotations": []}],
                        }
                    ],
                    "parallel_tool_calls": False,
                    "tools": [],
                    "tool_choice": "auto",
                    "usage": {"input_tokens": 15, "output_tokens": 2, "total_tokens": 17},
                },
            }
        )
        + "\n\n"
    ).encode("utf-8")
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=truncated_body if calls["n"] == 1 else complete_body,
        )

    sdk_client = OpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        max_retries=0,
    )
    monkeypatch.setenv("GALBOT_STRICT_MODEL_MATCH", "1")
    client = mc.DirectResponsesClient(
        model="gpt-6.3-astra",
        reasoning_effort="low",
        max_retries=3,
        client=sdk_client,
    )
    out, usage = client.decide(instructions="hi", history=[], tools=[])
    assert calls["n"] == 2
    assert client.last_response_id == "resp_recovered"
    assert len(out) == 1 and (usage or {}).get("input_tokens") == 15
