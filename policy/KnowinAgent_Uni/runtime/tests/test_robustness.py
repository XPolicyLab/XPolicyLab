"""Regression tests for MCP delivery, observer aiming, skill shadowing, and the host queue."""

from __future__ import annotations

from concurrent.futures import Future
import os
from pathlib import Path
import socket
import tempfile
import threading

import numpy as np
import pytest

from knowin_agent.backends.mock import demo_world
from knowin_agent.bridge.host import EpisodeHost
from knowin_agent.bridge.mcp import SocketClient
from knowin_agent.core.recorder import RunRecorder
from knowin_agent.perception.types import Mask
from knowin_agent.program.sdk import build_kinematics_ops
from knowin_agent.program.session import ProgramSession
from knowin_agent.program.skill_compiler import SkillCompilationError
from knowin_agent.robot_model.arx_x5 import gripper_orientation
from knowin_agent.runtime.engine import RobotRuntime


class _DummySeg:
    def segment(self, frame, text, *, min_score=0.45, max_masks=16):
        h, w = frame.shape
        m = np.zeros((h, w), dtype=bool)
        m[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = True
        return [Mask(binary=m, score=0.9, box_xyxy=(w / 3, h / 3, 2 * w / 3, 2 * h / 3), label=text)]


def _make_runtime(tmp_path: Path) -> tuple[RobotRuntime, RunRecorder]:
    rec = RunRecorder(tmp_path)
    rt = RobotRuntime(backend=demo_world(), segmenter=_DummySeg(), depth_source=None, recorder=rec, run_dir=tmp_path)
    return rt, rec


def test_mcp_client_never_resends_a_delivered_request() -> None:
    short_dir = tempfile.mkdtemp(prefix="ka_", dir="/tmp")
    sock_path = os.path.join(short_dir, "m.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    received: list[bytes] = []

    def _serve() -> None:
        c1, _ = srv.accept()
        received.append(c1.recv(4096))
        c1.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    cli = SocketClient(sock_path, timeout=5.0)
    try:
        with pytest.raises(ConnectionError):
            cli.request({"op": "call", "name": "exec"})
        t.join(timeout=5.0)
        srv.settimeout(0.5)
        with pytest.raises(socket.timeout):
            srv.accept()
        assert len(received) == 1
    finally:
        cli.close()
        srv.close()
        os.unlink(sock_path)
        os.rmdir(short_dir)


def test_mcp_client_default_has_no_read_timeout(monkeypatch) -> None:
    monkeypatch.delenv("KNOWIN_AGENT_MCP_TIMEOUT", raising=False)
    short_dir = tempfile.mkdtemp(prefix="ka_", dir="/tmp")
    sock_path = os.path.join(short_dir, "m.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(1)
    try:
        cli = SocketClient(sock_path)
        assert cli.timeout is None
        cli.close()
    finally:
        srv.close()
        os.unlink(sock_path)
        os.rmdir(short_dir)


def test_observer_view_candidates_aim_flange_axis_at_target(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    kops = build_kinematics_ops(rt)
    tgt = np.array([0.0, -0.18, 0.80])
    cands = kops["observer_view_candidates"]("left", tgt, azimuths_deg=(-45.0, 45.0, -90.0, 90.0))
    assert cands, "expected at least one reachable off-axis observer pose"
    # Target lies to the left arm's +x side, so the inward-looking azimuth must be the reachable one.
    assert cands[0]["yaw"] < 0.0
    for c in cands:
        rot = gripper_orientation(c["yaw"], c["pitch"], 0.0)
        aim = np.asarray(c["flange_xyz"]) + c["distance_m"] * rot[:, 0]
        assert np.linalg.norm(aim - tgt) < 2e-3, c


def test_skill_functions_cannot_shadow_sdk_names(tmp_path: Path) -> None:
    rt, rec = _make_runtime(tmp_path)
    sess = ProgramSession(rt, recorder=rec)
    with pytest.raises(SkillCompilationError, match="shadow"):
        sess.compiler.register(
            name="safe_wait",
            summary="helper shadows SDK wait",
            phases=["wait"],
            invariants=["none"],
            verification_gates=["none"],
            code="def wait(ticks=1):\n    return ticks\n\ndef safe_wait(n=1):\n    return wait(n)\n",
        )
    assert sess.sandbox.globals["wait"] is not None
    assert sess.sandbox.is_protected("wait")


def test_gripper_fully_open_requires_open_command_and_open_jaws(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    rt.motion.set_gripper("left", 1.0, settle_steps=4)
    assert rt.governor.gripper_fully_open("left")
    rt.motion.set_gripper("left", 0.9, settle_steps=4)
    assert not rt.governor.gripper_fully_open("left")


def test_host_rejects_requests_left_by_an_exited_session() -> None:
    host = EpisodeHost(kit=None)  # type: ignore[arg-type]
    fut: Future = Future()
    host._work_q.put(({"op": "call", "name": "exec"}, fut))
    host._reject_stale_requests()
    assert host._work_q.empty()
    assert isinstance(fut.exception(timeout=0), RuntimeError)
