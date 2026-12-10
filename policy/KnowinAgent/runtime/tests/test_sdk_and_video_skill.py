"""Offline tests for SDK primitives, DemoVideoAnalyzer (including compare_with_demo_goal),
SkillCompiler AST parameterization guard, variadic run_skill, and mandatory private skill logging."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from PIL import Image
import pytest

from knowin_agent.backends.mock import demo_world
from knowin_agent.core.recorder import RunRecorder
from knowin_agent.perception.demo_video import DemoVideoAnalyzer
from knowin_agent.perception.types import Mask
from knowin_agent.program.sdk import build_geometry_ops, build_motion_ops
from knowin_agent.program.session import ProgramSession
from knowin_agent.program.skill_compiler import SkillCompilationError, SkillCompiler
from knowin_agent.runtime.engine import RobotRuntime


class _DummySeg:
    def segment(self, frame, text, *, min_score=0.45, max_masks=16):
        h, w = frame.shape
        m = np.zeros((h, w), dtype=bool)
        m[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = True
        return [Mask(binary=m, score=0.9, box_xyxy=(w / 3, h / 3, 2 * w / 3, 2 * h / 3), label=text)]


class _DummyDepth:
    def depth(self, frame):
        return np.full(frame.shape, 0.72, dtype=np.float64)


def _make_runtime(tmp_path: Path, *, demo_root: Path | None = None) -> tuple[RobotRuntime, RunRecorder]:
    be = demo_world()
    rec = RunRecorder(tmp_path)
    rt = RobotRuntime(
        backend=be,
        segmenter=_DummySeg(),
        depth_source=_DummyDepth(),
        recorder=rec,
        run_dir=tmp_path,
        demo_root=demo_root,
    )
    return rt, rec


def test_geometry_sdk_per_pixel_ray_validity_and_zero_vector_guard(tmp_path: Path):
    rt, _ = _make_runtime(tmp_path)
    gops = build_geometry_ops(rt)
    pts, valid = gops["ray_plane_points"](None, "head", [(320, 240), (300, 240)], plane_z=0.76, return_valid_mask=True)
    assert pts.shape == (2, 3)
    assert bool(np.all(valid))
    assert np.allclose(pts[:, 2], 0.76, atol=1e-4)

    # Zero-norm line axis MUST raise a clean ValueError instead of NaN / ZeroDivisionError
    with pytest.raises(ValueError, match="non-zero"):
        gops["endpoint_on_line_ray"](None, "head", [320, 240], [0.1, 0.2, 0.8], [0.0, 0.0, 0.0])


def test_release_supported_never_opens_blindly_when_roi_unobservable(tmp_path: Path):
    rt, _ = _make_runtime(tmp_path)
    mops = build_motion_ops(rt)
    rt.motion.set_gripper("left", 0.0)
    # Remove head camera extrinsics so ROI projection is unobservable -> MUST NOT blindly open!
    rt.backend._last.cameras["head"] = replace(rt.backend._last.cameras["head"], extrinsics=None)
    res = mops["release_supported"]("left", camera="head")
    assert res["status"] == "support_unverified"
    assert rt.backend.observe().arms["left"].gripper_command < 0.1


def test_skill_compiler_blocks_literal_3d_allows_unit_axes_and_logs_privately(tmp_path: Path):
    rt, rec = _make_runtime(tmp_path)
    sess = ProgramSession(rt, recorder=rec)

    # 1. Hardcoded 3D workspace coordinate MUST be rejected with SkillCompilationError!
    with pytest.raises(SkillCompilationError, match="hardcoded 3D coordinate"):
        sess.compiler.register(
            name="hardcoded_move",
            summary="illegal hardcoded target",
            phases=["move"],
            invariants=["none"],
            verification_gates=["none"],
            code="def hardcoded_move(arm):\n    return move_to(arm, [0.18, 0.22, 0.86])\n",
        )

    # 2. Parameterized skill using a unit direction vector (0, 0, -1) MUST be allowed!
    good_code = (
        "def linear_probe(arm, start_xyz, dist_m=0.02, axis=(0, 0, -1)):\n"
        "    return {'arm': arm, 'start': list(start_xyz), 'dist': float(dist_m), 'axis': list(axis)}\n"
    )
    ok = sess.compiler.register(
        name="linear_probe",
        summary="Parameterized directional probe",
        phases=["probe"],
        invariants=["keep unit axis"],
        verification_gates=["distance verified"],
        code=good_code,
    )
    assert ok["status"] == "registered"

    # 3. Variadic positional + keyword dispatch via ProgramAPI.run_skill(name, *args, **kwargs)
    out = sess.api.run_skill("linear_probe", "left", [0.1, 0.0, 0.9], 0.03, axis=(0.0, 1.0, 0.0))
    assert out == {"arm": "left", "start": [0.1, 0.0, 0.9], "dist": 0.03, "axis": [0.0, 1.0, 0.0]}

    # 4. Mandatory host-private skill audit trace MUST contain full source code
    trace_path = tmp_path / "private" / "episode_skills_trace.jsonl"
    assert trace_path.is_file()
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(r.get("name") == "linear_probe" and "def linear_probe" in r.get("code", "") for r in rows)

    # 5. Episode-end cleanup MUST wipe all registered skills
    sess.cleanup_episode_local()
    assert sess.compiler.names() == []


def _create_tiny_mp4(path: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=1",
        "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=15)
    return res.returncode == 0 and path.is_file()


def test_demo_video_analyzer_security_paths_and_goal_comparison(tmp_path: Path):
    demo_root = tmp_path / "demos"
    # Official RoboDojo flat layout (`root/RoboDojo/<base>/arx_x5/preview_video/episode_0000000_cam_head.mp4`)
    # plus `_random` suffix stripping.
    pv_dir = demo_root / "RoboDojo" / "sample_task" / "arx_x5" / "preview_video"
    mp4 = pv_dir / "episode_0000000_cam_head.mp4"
    if not _create_tiny_mp4(mp4):
        pytest.skip("ffmpeg unavailable in test environment")

    # Add decoy forbidden file & symlink to confirm strict rejection
    (pv_dir / "episode_0000000.parquet").write_bytes(b"PAR1dummy")
    (pv_dir / "episode_0000000_cam_left_wrist.mp4").symlink_to(mp4)

    analyzer = DemoVideoAnalyzer("sample_task_random", demo_root)
    assert analyzer.available() is True

    out_dir = tmp_path / "images"
    info, imgs = analyzer.inspect_task_demo(out_dir)
    assert info["status"] == "ok"
    assert "head" in info["cameras"]
    assert "left_wrist" not in info["cameras"]
    assert len(imgs) >= 1 and all(p.is_file() for p in imgs)

    # Zero-oracle side-by-side Live vs Official Demo t=100% plate
    rt, _ = _make_runtime(tmp_path / "run", demo_root=demo_root)
    rt.demo_analyzer = analyzer
    cmp_info, cmp_imgs = analyzer.compare_with_demo_goal(rt.backend.observe(), out_dir, focus_camera="head")
    assert cmp_info["status"] == "ok"
    assert len(cmp_imgs) == 1 and cmp_imgs[0].name.startswith("live_vs_demo_goal") and cmp_imgs[0].suffix == ".jpg"
    with Image.open(cmp_imgs[0]) as im:
        assert im.width >= 320 and im.height >= 120


def test_tool_dispatcher_end_to_end_exec_skill_and_finish(tmp_path: Path):
    from knowin_agent.assembly import assemble

    be = demo_world()
    cfg = {
        "perception": {"depth": "none"},
        "limits": {"max_executions": 10, "wall_seconds": 300.0},
        "image_side": 320,
    }
    kit = assemble(cfg, tmp_path / "ep", backend=be, segmenter=_DummySeg(), depth_source=None)
    try:
        # 1. Inspect schemas
        names = {s["name"] for s in kit.tools.tool_schemas()}
        assert {"exec", "synthesize_episode_skill", "inspect_task_demo", "compare_with_demo_goal", "finish"}.issubset(names)

        # 2. Register a parameterized skill via ToolDispatcher
        r_reg = kit.tools.dispatch(
            "synthesize_episode_skill",
            {
                "name": "nudge_wait",
                "summary": "Wait N ticks",
                "phases": ["wait"],
                "invariants": ["none"],
                "verification_gates": ["tick advanced"],
                "code": "def nudge_wait(ticks=2):\n    return wait(ticks=int(ticks))\n",
            },
        )
        assert r_reg["ok"] is True

        # 3. Execute Python program invoking the registered skill + budget check
        r_exec = kit.tools.dispatch("exec", {"code": "res = run_skill('nudge_wait', 3)\nprint(res['tick'])"})
        assert r_exec["ok"] is True
        assert "3" in r_exec["result"]

        # 4. First finish triggers zero-oracle self-verification audit (only 3 settle ticks);
        #    second finish after review completes cleanly.
        r_fin1 = kit.tools.dispatch("finish", {"outcome": "completed", "summary": "done"})
        assert "verification_required" in r_fin1["result"]
        assert kit.tools.finished is False
        r_fin2 = kit.tools.dispatch("finish", {"outcome": "completed", "summary": "verified"})
        assert r_fin2["ok"] is True
        assert kit.tools.finished is True
    finally:
        kit.cleanup_episode_local()
        assert kit.session.compiler.names() == []
        be.close()
