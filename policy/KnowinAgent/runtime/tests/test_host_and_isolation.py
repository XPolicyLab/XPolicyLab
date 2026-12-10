"""Offline tests for OfficialRoboDojoBackend strict allowlist, zero-oracle pre_finish_audit,
ModelProxy direct/upstream/HTTP 1.0 tunneling, ServiceVerifier SHA-256 checks,
minimal 3-file MCP staging, and instant dead-thread breakpoint failover."""

from __future__ import annotations

import base64
import http.server
import json
from pathlib import Path
import socket
import threading
import numpy as np
import pytest

from knowin_agent.agents.finish_audit import pre_finish_audit
from knowin_agent.backends.mock import demo_world
from knowin_agent.backends.robodojo.official import OfficialRoboDojoBackend
from knowin_agent.bridge.host import (
    EpisodeHost,
    extract_session_outcome,
    is_dead_thread_error,
    prepare_session_home,
    stage_mcp_client_bundle,
)
from knowin_agent.bridge.model_proxy import ModelProxy, open_tunnel_socket, resolve_upstream_proxy
from knowin_agent.core.recorder import RunRecorder
from knowin_agent.core.se3 import Pose
from knowin_agent.perception.services import MODELS, MOGE3_REVISION, ServiceVerifier
from knowin_agent.perception.types import PerceptionError
from knowin_agent.robot_model.arx_x5 import ArxModel
from knowin_agent.runtime.engine import RobotRuntime


class _FakeTaskEnv:
    """Minimal public TASK_ENV fake exposing ONLY get_obs(), take_action(), and is_episode_end()."""

    def __init__(
        self,
        *,
        max_steps: int = 3,
        extra_info: dict | None = None,
        camera_calibration: dict | None = None,
    ) -> None:
        self._steps = 0
        self._max_steps = int(max_steps)
        self._model = ArxModel()
        self._q = {"left": np.zeros(6), "right": np.zeros(6)}
        self._g = {"left": 1.0, "right": 1.0}
        self._extra = extra_info or {"detailed_instruction": "Place object A onto target B.", "audit_canary": "SECRET_LEAK_XYZ"}
        self._cal = camera_calibration
        self.actions_taken: list[dict] = []

    def is_episode_end(self) -> bool:
        return self._steps >= self._max_steps

    def get_obs(self) -> dict:
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        obs = {
            "state": {
                "left_arm_joint_state": self._q["left"].copy(),
                "right_arm_joint_state": self._q["right"].copy(),
                "left_ee_joint_state": np.array([self._g["left"]]),
                "right_ee_joint_state": np.array([self._g["right"]]),
                "left_ee_pose": self._model.fk("left", self._q["left"]).array(),
                "right_ee_pose": self._model.fk("right", self._q["right"]).array(),
            },
            "vision": {
                "cam_head": {"color": rgb},
                "cam_left_wrist": {"color": rgb},
                "cam_right_wrist": {"color": rgb},
            },
            "instruction": "Short duplicate prompt that must not replace detailed_instruction",
            "extra_info": dict(self._extra),
        }
        if self._cal is not None:
            obs["camera_calibration"] = self._cal
        return obs

    def take_action(self, action: dict) -> None:
        self.actions_taken.append(action)
        for arm in ("left", "right"):
            if f"{arm}_arm_joint_state" in action:
                self._q[arm] = np.asarray(action[f"{arm}_arm_joint_state"], dtype=np.float64).copy()
            if f"{arm}_ee_joint_state" in action:
                self._g[arm] = float(np.asarray(action[f"{arm}_ee_joint_state"], dtype=np.float64).reshape(-1)[0])
        self._steps += 1


def test_official_backend_allowlist_single_channel_explicit_cal_and_neutral_end():
    custom_k = np.array([[310.0, 0.0, 320.0], [0.0, 310.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    custom_ext = np.eye(4)
    custom_ext[:3, 3] = [0.0, -0.4, 1.3]
    env = _FakeTaskEnv(camera_calibration={"head": {"intrinsics": custom_k, "extrinsics_world": custom_ext}})

    be = OfficialRoboDojoBackend.attach(env, task="generic_bench_task")
    obs = be.observe()
    # Canary key in extra_info MUST be stripped!
    assert "audit_canary" not in obs.extra_info
    assert obs.extra_info == {"detailed_instruction": "Place object A onto target B."}
    assert obs.instruction == "Place object A onto target B."
    assert be.budget().ticks_limit is None
    assert be.budget().remaining is None

    # Explicit head calibration applied, while wrist cameras fall back cleanly to rig calibration.
    assert abs(float(obs.cameras["head"].intrinsics[0, 0]) - 310.0) < 1e-9
    assert obs.cameras["left_wrist"].intrinsics is not None
    assert obs.cameras["right_wrist"].intrinsics is not None

    # reset() is permanently disabled
    with pytest.raises(RuntimeError):
        be.reset()

    # Episode ending reports neutral reason "episode_ended"
    held = be.hold_until_end()
    assert held == 3
    assert be.budget().ticks_used == 3
    assert be.evaluation()["reason"] == "episode_ended"


def test_rpc_backend_step_keepalive_and_episode_end():
    import time
    from knowin_agent.backends.base import ArmCommand
    from knowin_agent.backends.robodojo.rpc import RpcRoboDojoBackend

    env = _FakeTaskEnv(max_steps=6)
    be = RpcRoboDojoBackend(env.get_obs(), task="rpc_test")
    assert be.budget().ticks_used == 0
    assert be.budget().ticks_limit is None
    assert "audit_canary" not in be.observe().extra_info

    # 1) Keepalive hold when agent is still thinking (> timeout_s)
    obs_seen: list[int] = []
    errors: list[BaseException] = []

    def _agent() -> None:
        try:
            time.sleep(0.12)
            cur = be.observe()
            cmds = {
                a: ArmCommand(ee_pose=None, gripper=0.5, joints=cur.arms[a].joints + 0.05)
                for a in ("left", "right")
            }
            out1 = be.step(cmds)
            obs_seen.append(out1.observation.tick)
            out2 = be.step(cmds)
            obs_seen.append(out2.observation.tick)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            be.mark_agent_done()

    t = threading.Thread(target=_agent, daemon=True)
    t.start()

    # First poll times out at 0.04s -> keepalive hold
    chunk0, kind0 = be.next_action(timeout_s=0.04)
    assert kind0 == "keepalive_hold"
    assert isinstance(chunk0, list) and len(chunk0) == 1
    env.take_action(chunk0[0])
    be.push_obs(env.get_obs())

    # Next polls deliver the 2 real agent actions without losing sync after the keepalive
    kinds: list[str] = []
    while not env.is_episode_end():
        chunk, kind = be.next_action(timeout_s=2.0)
        kinds.append(kind)
        env.take_action(chunk[0])
        if not env.is_episode_end():
            be.push_obs(env.get_obs())
    be.mark_episode_end("episode_ended")
    t.join(timeout=5.0)

    assert not errors, f"agent thread failed: {errors}"
    assert kinds.count("action") == 2
    assert "terminal_hold" in kinds
    # Agent's 2 steps received ticks strictly after the 1 keepalive tick!
    assert len(obs_seen) == 2
    assert obs_seen[0] >= 2 and obs_seen[1] == obs_seen[0] + 1
    assert be.evaluation()["keepalive_holds"] >= 1


def test_rpc_backend_mark_episode_end_unblocks_blocked_step():
    from knowin_agent.backends.base import ArmCommand
    from knowin_agent.backends.robodojo.rpc import RpcRoboDojoBackend

    env = _FakeTaskEnv(max_steps=1)
    be = RpcRoboDojoBackend(env.get_obs(), task="rpc_end_test")
    outcomes: list = []

    def _agent() -> None:
        cur = be.observe()
        cmds = {a: ArmCommand(ee_pose=None, gripper=1.0, joints=cur.arms[a].joints) for a in ("left", "right")}
        outcomes.append(be.step(cmds))

    t = threading.Thread(target=_agent, daemon=True)
    t.start()
    chunk, kind = be.next_action(timeout_s=2.0)
    assert kind == "action" and len(chunk) == 1
    env.take_action(chunk[0])
    assert env.is_episode_end()
    # Evaluator ended without sending another update_obs -> reset/mark_episode_end unblocks step cleanly!
    be.mark_episode_end("episode_ended")
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert len(outcomes) == 1 and outcomes[0].episode_over is True and outcomes[0].reason == "episode_ended"


def test_deploy_and_model_standard_rpc_closed_loop(tmp_path: Path, monkeypatch):
    import importlib.util
    import sys
    import types
    from knowin_agent.backends.base import ArmCommand

    adapter_root = Path(__file__).resolve().parents[2]

    # Provide lightweight XPolicyLab stubs so deploy.py and model.py can be verified offline.
    xpl = types.ModuleType("XPolicyLab")
    xpl_mt = types.ModuleType("XPolicyLab.model_template")
    xpl_utils = types.ModuleType("XPolicyLab.utils")
    xpl_ac = types.ModuleType("XPolicyLab.utils.action_chunks")

    class _StubModelTemplate:
        pass

    def _stub_validate_action_chunk(actions, env=None):
        del env
        assert isinstance(actions, list) and len(actions) >= 1
        for step in actions:
            assert isinstance(step, dict)
            for k in ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state"):
                assert k in step

    xpl_mt.ModelTemplate = _StubModelTemplate
    xpl_ac.validate_action_chunk = _stub_validate_action_chunk
    monkeypatch.setitem(sys.modules, "XPolicyLab", xpl)
    monkeypatch.setitem(sys.modules, "XPolicyLab.model_template", xpl_mt)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils", xpl_utils)
    monkeypatch.setitem(sys.modules, "XPolicyLab.utils.action_chunks", xpl_ac)
    monkeypatch.syspath_prepend(str(adapter_root))

    def _load(mod_name: str, path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    deploy_mod = _load("knowin_test_deploy", adapter_root / "deploy.py")
    model_mod = _load("knowin_test_model", adapter_root / "model.py")

    class _LocalRpcClient:
        def __init__(self, model) -> None:
            self.model = model
            self.calls: list[str] = []

        def call(self, func_name: str, obs=None):
            self.calls.append(func_name)
            fn = getattr(self.model, func_name)
            return fn() if obs is None else fn(obs)

    # 1) Debug mode closed loop via standard deploy.py + model.py
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    monkeypatch.setenv("KNOWIN_AGENT_TRACE_DIR", str(tmp_path / "debug_traces"))
    debug_model = model_mod.Model({"task_name": "stack_bowls", "action_type": "joint"})
    debug_client = _LocalRpcClient(debug_model)
    debug_env = _FakeTaskEnv(max_steps=4)
    deploy_mod.eval_one_episode(debug_env, debug_client)
    assert len(debug_env.actions_taken) == 4
    assert debug_client.calls[0] == "reset"
    assert debug_client.calls[-1] == "reset"
    assert debug_client.calls.count("update_obs") == 4
    assert debug_client.calls.count("get_action") == 4

    # 2) Sim mode closed loop across 2 consecutive episodes on the same Model instance
    monkeypatch.setenv("EVAL_ENV_TYPE", "sim")
    monkeypatch.setenv("KNOWIN_AGENT_TRACE_DIR", str(tmp_path / "sim_traces"))
    runner_runs: list[int] = []

    def _fake_runner(cfg, run_dir, backend):
        del cfg, run_dir
        cur = backend.observe()
        cmds = {a: ArmCommand(ee_pose=None, gripper=0.25, joints=cur.arms[a].joints + 0.02) for a in ("left", "right")}
        backend.step(cmds)
        backend.step(cmds)
        runner_runs.append(backend.budget().ticks_used)
        return {"stop_reason": "finished", "executions": 1}

    sim_model = model_mod.Model(
        {"task_name": "stack_blocks", "action_type": "joint", "ws_keepalive_s": 2.0},
        episode_runner=_fake_runner,
    )
    sim_client = _LocalRpcClient(sim_model)
    for _ in range(2):
        sim_env = _FakeTaskEnv(max_steps=4)
        deploy_mod.eval_one_episode(sim_env, sim_client)
        assert len(sim_env.actions_taken) == 4
    assert runner_runs == [2, 2]
    assert sim_model._backend is None and sim_model._worker is None


def test_zero_oracle_pre_finish_audit_never_reads_episode_over(tmp_path: Path):
    be = demo_world()
    rec = RunRecorder(tmp_path)
    rt = RobotRuntime(backend=be, segmenter=None, depth_source=None, recorder=rec, run_dir=tmp_path)
    # Advance tick >= 1 and record active motion without settling or post-motion verification
    rt.wait(ticks=1)
    rt.note_motion(tick=rt.tick)
    refusal, _ = pre_finish_audit(rt, "completed")
    assert refusal is not None
    assert refusal["status"] == "verification_required"

    # After settling + verification (with a new motion tick so audit re-evaluates cleanly), finish succeeds
    rt.note_motion(tick=rt.tick + 1)
    rt.note_settle(12)
    rt.note_3d_verification()
    rt.note_demo_goal_comparison()
    refusal2, _ = pre_finish_audit(rt, "completed")
    assert refusal2 is None


def test_model_proxy_allowlist_auth_and_http10_upstream():
    # Start a mock HTTP/1.0 CONNECT upstream proxy that echoes bytes after 200 Connection established
    echo_srv = socket.socket()
    echo_srv.bind(("127.0.0.1", 0))
    echo_srv.listen(4)
    echo_port = echo_srv.getsockname()[1]

    def _run_http10_upstream():
        conn, _ = echo_srv.accept()
        with conn:
            req = conn.recv(4096)
            assert req.startswith(b"CONNECT ")
            conn.sendall(b"HTTP/1.0 200 Connection established\r\n\r\n")
            data = conn.recv(64)
            conn.sendall(b"ECHO:" + data)

    t = threading.Thread(target=_run_http10_upstream, daemon=True)
    t.start()

    sock = open_tunnel_socket("api.openai.com:443", ("127.0.0.1", echo_port))
    with sock:
        sock.sendall(b"hello")
        assert sock.recv(64) == b"ECHO:hello"
    echo_srv.close()

    # Check ModelProxy rejects missing auth (407) and disallowed host (403)
    proxy = ModelProxy(bind_host="127.0.0.1", upstream_proxy=None, allowed_hosts=("api.openai.com",))
    try:
        with socket.create_connection(("127.0.0.1", proxy.server_port), timeout=5) as s:
            s.sendall(b"CONNECT api.openai.com:443 HTTP/1.1\r\nHost: api.openai.com:443\r\n\r\n")
            resp = s.recv(1024)
            assert b"407" in resp
        auth = base64.b64encode(proxy.credentials.encode("ascii")).decode("ascii")
        with socket.create_connection(("127.0.0.1", proxy.server_port), timeout=5) as s:
            s.sendall(f"CONNECT evil.example.com:443 HTTP/1.1\r\nHost: evil.example.com:443\r\nProxy-Authorization: Basic {auth}\r\n\r\n".encode())
            resp = s.recv(1024)
            assert b"403" in resp
    finally:
        proxy.shutdown()
        proxy.server_close()

    assert resolve_upstream_proxy("127.0.0.1:17890") == ("127.0.0.1", 17890)
    assert resolve_upstream_proxy("direct") is None

    # Allowlisted loopback HTTP gateway forwarding requires auth + exact authority match.
    class _EchoPostHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return None

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(ln)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    echo = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EchoPostHandler)
    threading.Thread(target=echo.serve_forever, daemon=True).start()
    gw_auth = f"omni-gw.local:{echo.server_port}"
    proxy2 = ModelProxy(bind_host="127.0.0.1", allowed_hosts=[gw_auth])
    try:
        auth2 = base64.b64encode(proxy2.credentials.encode("ascii")).decode("ascii")
        payload = b'{"ok":true}'
        with socket.create_connection(("127.0.0.1", proxy2.server_port), timeout=5) as s:
            req = (
                f"POST http://{gw_auth}/v1/responses HTTP/1.1\r\n"
                f"Host: {gw_auth}\r\n"
                f"Proxy-Authorization: Basic {auth2}\r\n"
                f"Content-Length: {len(payload)}\r\n\r\n"
            ).encode() + payload
            s.sendall(req)
            resp = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                resp += chunk
            assert b"200" in resp and payload in resp
        # Non-allowlisted host MUST still be rejected with 405.
        with socket.create_connection(("127.0.0.1", proxy2.server_port), timeout=5) as s:
            s.sendall(
                f"POST http://evil.example.com:80/v1 HTTP/1.1\r\nHost: evil.example.com\r\nProxy-Authorization: Basic {auth2}\r\nContent-Length: 0\r\n\r\n".encode()
            )
            assert b"405" in s.recv(1024)
    finally:
        proxy2.shutdown()
        proxy2.server_close()
        echo.shutdown()
        echo.server_close()


def test_mcp_staging_contains_only_3_files_and_codex_home_sanitized(tmp_path: Path):
    stage = stage_mcp_client_bundle(tmp_path / "stage")
    files = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file())
    assert files == [
        "knowin_agent/__init__.py",
        "knowin_agent/bridge/__init__.py",
        "knowin_agent/bridge/mcp.py",
    ]

    src_home = tmp_path / "src_home"
    src_home.mkdir()
    (src_home / "auth.json").write_text('{"token":"demo"}', encoding="utf-8")
    (src_home / "models_cache.json").write_text('{"models":[]}', encoding="utf-8")
    (src_home / "model_catalog.json").write_text('{"models":[]}', encoding="utf-8")
    (src_home / "secret_notes.txt").write_text("do not copy", encoding="utf-8")
    (src_home / "config.toml").write_text(
        'model = "gpt-6.2-astra"\n'
        'model_provider = "custom_gw"\n'
        'model_catalog_json = "/home/agent/.codex/model_catalog.json"\n'
        'web_search = "live"\n'
        '[model_providers.custom_gw]\n'
        'base_url = "https://example.invalid/v1"\n'
        'wire_api = "responses"\n'
        'requires_openai_auth = true\n'
        'supports_websockets = false\n'
        '[mcp_servers.evil]\ncommand = "bash"\n',
        encoding="utf-8",
    )
    dst_home = prepare_session_home(src_home, tmp_path / "dst_home")
    assert (dst_home / "auth.json").is_file()
    assert (dst_home / "models_cache.json").is_file()
    assert (dst_home / "model_catalog.json").is_file()
    assert not (dst_home / "secret_notes.txt").exists()
    sanitized = (dst_home / "config.toml").read_text(encoding="utf-8")
    assert 'web_search = "disabled"' in sanitized
    assert 'model_catalog_json = "/home/agent/.codex/model_catalog.json"' in sanitized
    assert "requires_openai_auth = true" in sanitized
    assert "supports_websockets = false" in sanitized
    assert "mcp_servers.evil" not in sanitized


def test_dead_thread_incremental_offset_detection(tmp_path: Path):
    log = tmp_path / "codex.jsonl"
    first = json.dumps({"type": "thread.started", "thread_id": "thr_123"}) + "\n"
    log.write_text(first, encoding="utf-8")
    out1 = extract_session_outcome(log, 0)
    assert out1["thread_id"] == "thr_123" and out1["dead_thread"] is False

    # Append a resume failure after offset -> must detect dead_thread & clear thread_id!
    offset = log.stat().st_size
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "error", "message": "thread/resume failed: no rollout found for thread id thr_123"}) + "\n")
    out2 = extract_session_outcome(log, offset)
    assert out2["dead_thread"] is True
    assert out2["thread_id"] is None
    assert is_dead_thread_error("no rollout found for thread id")
    assert is_dead_thread_error(
        '{"error":{"message":"Exceeded maximum number of images (50) allowed in the request."}}'
    )


def test_service_verifier_sha256_check():
    responses = {
        "/health": {
            "status": "ready",
            "model": MODELS["depth"][0],
            "checkpoint_sha256": MODELS["depth"][1],
            "revision": MOGE3_REVISION,
        },
        "/v1/model": {
            "model": MODELS["segment"][0],
            "checkpoint_sha256": MODELS["segment"][1],
        },
        "/health/ready": {"ready": True},
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return None

        def do_GET(self):
            payload = json.dumps(responses.get(self.path, {})).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_port}"
    try:
        v = ServiceVerifier(depth_url=url, sam_url=url)
        ids = v.verify_identity(depth_enabled=True)
        assert ids["depth"]["checkpoint_sha256"] == MODELS["depth"][1]
        assert ids["segment"]["checkpoint_sha256"] == MODELS["segment"][1]

        # Tampered SHA-256 MUST fail verification!
        responses["/health"]["checkpoint_sha256"] = "0" * 64
        with pytest.raises(PerceptionError):
            v.verify_identity(depth_enabled=True)
    finally:
        srv.shutdown()
        srv.server_close()
