"""Unit tests for host-mode isolation and built-in Codex tool lockdown."""

from __future__ import annotations

import http.server
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT if (REPO_ROOT / "deploy.yml").is_file() else REPO_ROOT / "policy" / "E5prit_RUA"

_candidate_roots: list[Path] = [REPO_ROOT]
_env_robodojo = os.environ.get("ROBODOJO_ROOT", "").strip()
if _env_robodojo:
    _candidate_roots.append(Path(_env_robodojo).expanduser().resolve())
if len(REPO_ROOT.parents) >= 3 and (REPO_ROOT.parents[2] / "XPolicyLab").is_dir():
    _candidate_roots.append(REPO_ROOT.parents[2])
for _p in _candidate_roots:
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _install_xpolicylab_stub() -> None:
    if importlib.util.find_spec("XPolicyLab") is not None:
        return
    xpl = types.ModuleType("XPolicyLab")
    model_tpl = types.ModuleType("XPolicyLab.model_template")
    utils = types.ModuleType("XPolicyLab.utils")
    action_chunks = types.ModuleType("XPolicyLab.utils.action_chunks")
    process_data = types.ModuleType("XPolicyLab.utils.process_data")

    class ModelTemplate:  # noqa: D101
        pass

    def get_robot_action_dim_info(env_cfg_type: str) -> dict[str, object]:
        return {
            "env_cfg_type": env_cfg_type,
            "arms": ("left", "right"),
            "arm_joint_dim": 6,
            "ee_joint_dim": 1,
        }

    def get_robot_state_schema(action_type: str, dim_info: dict[str, object]) -> list[str]:
        del action_type, dim_info
        return [
            "left_arm_joint_state",
            "left_ee_joint_state",
            "right_arm_joint_state",
            "right_ee_joint_state",
        ]

    def validate_robot_state_dict(
        state: dict[str, object],
        dim_info: dict[str, object],
        action_type: str,
    ) -> None:
        del dim_info, action_type
        if not isinstance(state, dict) or not state:
            raise ValueError("invalid robot state dict")

    model_tpl.ModelTemplate = ModelTemplate  # type: ignore[attr-defined]
    action_chunks.validate_robot_state_dict = validate_robot_state_dict  # type: ignore[attr-defined]
    process_data.get_robot_action_dim_info = get_robot_action_dim_info  # type: ignore[attr-defined]
    process_data.get_robot_state_schema = get_robot_state_schema  # type: ignore[attr-defined]
    utils.action_chunks = action_chunks  # type: ignore[attr-defined]
    utils.process_data = process_data  # type: ignore[attr-defined]
    xpl.model_template = model_tpl  # type: ignore[attr-defined]
    xpl.utils = utils  # type: ignore[attr-defined]
    sys.modules["XPolicyLab"] = xpl
    sys.modules["XPolicyLab.model_template"] = model_tpl
    sys.modules["XPolicyLab.utils"] = utils
    sys.modules["XPolicyLab.utils.action_chunks"] = action_chunks
    sys.modules["XPolicyLab.utils.process_data"] = process_data


_install_xpolicylab_stub()

from e5prit_rua.core.link.session_host import (
    DISABLED_AGENT_TOOL_FEATURES,
    _build_codex_cmd,
    collect_codex_session_usage,
    execute_episode_session,
    prepare_session_home,
    resolve_codex_home_source,
    sanitize_codex_config,
)
from e5prit_rua.core.orchestrator.critic import VisualAuditAgent

if (REPO_ROOT / "policy" / "E5prit_RUA" / "model.py").is_file():
    from policy.E5prit_RUA import model as model_mod
else:
    if str(POLICY_DIR) not in sys.path:
        sys.path.insert(0, str(POLICY_DIR))
    import model as model_mod

Model = model_mod.Model
_NullSegmenter = model_mod._NullSegmenter
_make_debug_mock_backend = model_mod._make_debug_mock_backend


def _has_config_flag(argv: list[str], opt: str) -> bool:
    for idx in range(len(argv) - 1):
        if argv[idx] == "-c" and argv[idx + 1] == opt:
            return True
    return False


def _flag_value(argv: list[str], flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


class TestHostIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="e5prit-iso-test-")
        self.tmp_root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_model_trace_dir_uses_pure_uuid(self) -> None:
        trace_root = self.tmp_root / "traces"
        canary_cfg_ep = self.tmp_root / "canary_cfg_episode_dir"
        canary_env_ep = self.tmp_root / "canary_env_episode_dir"
        env_patch = {
            "E5PRIT_RUA_TRACE_DIR": str(trace_root),
            "E5PRIT_RUA_EPISODE_DIR": str(canary_env_ep),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False):
            model = Model(
                {
                    "task_name": "canary_secret_label",
                    "env_cfg_type": "arx_x5",
                    "action_type": "joint",
                    "episode_dir": str(canary_cfg_ep),
                }
            )
            model._episode_idx = 1
            dir1 = model._trace_dir()
            model._episode_idx = 2
            dir2 = model._trace_dir()

        self.assertTrue(dir1.is_dir())
        self.assertTrue(dir2.is_dir())
        self.assertNotEqual(dir1, dir2)
        self.assertFalse(canary_cfg_ep.exists())
        self.assertFalse(canary_env_ep.exists())
        for path, ep_tag in ((dir1, "ep001"), (dir2, "ep002")):
            self.assertEqual(path.parent, trace_root)
            self.assertTrue(path.name.startswith("ep-"), msg=path.name)
            self.assertNotIn("canary_secret_label", str(path))
            self.assertNotIn("canary_cfg_episode_dir", str(path))
            self.assertNotIn("canary_env_episode_dir", str(path))
            self.assertNotIn(ep_tag, str(path))

    def test_sanitize_codex_config_disables_builtin_tools(self) -> None:
        raw_toml = "\n".join(
            [
                'model = "demo-model"',
                'approval_policy = "never"',
                "[model_providers.demo]",
                'base_url = "https://example.invalid/v1"',
                'secret_token = "should-be-dropped"',
                "[features]",
                "shell_tool = true",
                "view_image = true",
            ]
        )
        sanitized = sanitize_codex_config(raw_toml)
        self.assertIn('model = "demo-model"', sanitized)
        self.assertIn('base_url = "https://example.invalid/v1"', sanitized)
        self.assertNotIn("approval_policy", sanitized)
        self.assertNotIn("secret_token", sanitized)
        self.assertIn("[features]", sanitized)
        features_tail = sanitized.split("[features]", 1)[1]
        for flag in DISABLED_AGENT_TOOL_FEATURES:
            self.assertIn(f"{flag} = false", features_tail)
            self.assertNotIn(f"{flag} = true", features_tail)

    def test_build_codex_cmd_host_and_docker_disable_tools(self) -> None:
        host_ws = self.tmp_root / "ws-ephemeral"
        host_cmd = _build_codex_cmd(
            is_docker=False,
            codex_bin="codex",
            ws_root=host_ws,
            mcp_py=sys.executable,
            mcp_pp=str(REPO_ROOT),
            mcp_sock="/tmp/fake.sock",
            tool_timeout=120,
            cfg_model="demo-model",
            cfg_effort="medium",
            extra_args=[],
            resume_tid=None,
        )
        self.assertEqual(_flag_value(host_cmd, "-C"), str(host_ws))
        self.assertEqual(_flag_value(host_cmd, "--sandbox"), "read-only")
        for flag in DISABLED_AGENT_TOOL_FEATURES:
            self.assertTrue(_has_config_flag(host_cmd, f"features.{flag}=false"), msg=flag)

        docker_cmd = _build_codex_cmd(
            is_docker=True,
            codex_bin="codex",
            ws_root=host_ws,
            mcp_py="python3",
            mcp_pp="/opt/e5prit_rua/src",
            mcp_sock="/run/e5prit_rua/e5prit_rua.sock",
            tool_timeout=120,
            cfg_model="demo-model",
            cfg_effort="medium",
            extra_args=[],
            resume_tid=None,
        )
        self.assertEqual(_flag_value(docker_cmd, "-C"), "/workspace")
        for flag in DISABLED_AGENT_TOOL_FEATURES:
            self.assertTrue(_has_config_flag(docker_cmd, f"features.{flag}=false"), msg=flag)

    def test_execute_episode_session_host_isolation_end_to_end(self) -> None:
        canary_parent = self.tmp_root / "canary_secret_label-ep009-host"
        run_dir = canary_parent / "run_001"
        sibling_dir = canary_parent / "sibling_prior_ep"
        sibling_dir.mkdir(parents=True)
        (sibling_dir / "old_trace.txt").write_text("prior", encoding="utf-8")

        home_src = self.tmp_root / "empty_codex_home"
        home_src.mkdir()

        dump_path = self.tmp_root / "mock_codex_capture.json"
        stub_path = self.tmp_root / "mock_codex_stub.py"
        stub_source = "\n".join(
            [
                f"#!{sys.executable}",
                "import json, os, pathlib, sys",
                "_ = sys.stdin.read()",
                "cwd = os.getcwd()",
                "codex_home = os.environ.get('CODEX_HOME', '')",
                "cfg_file = pathlib.Path(codex_home) / 'config.toml'",
                "cfg_text = cfg_file.read_text(encoding='utf-8') if cfg_file.is_file() else ''",
                "payload = {",
                "    'cwd': cwd,",
                "    'argv': sys.argv,",
                "    'codex_home': codex_home,",
                "    'config_toml': cfg_text,",
                "    'cwd_entries': sorted(os.listdir(cwd)),",
                "    'parent_entries': sorted(os.listdir(pathlib.Path(cwd).parent)),",
                "}",
                "pathlib.Path(os.environ['E5PRIT_ISOLATION_TEST_DUMP']).write_text(",
                "    json.dumps(payload), encoding='utf-8'",
                ")",
                "print(json.dumps({'type': 'thread.started', 'thread_id': 't-mock-1'}), flush=True)",
            ]
        )
        stub_path.write_text(stub_source + "\n", encoding="utf-8")
        stub_path.chmod(stub_path.stat().st_mode | stat.S_IXUSR)

        cfg = {
            "backend": {"task": "canary_secret_label"},
            "agent": {
                "binary": str(stub_path),
                "codex_home_source": str(home_src),
                "python": sys.executable,
                "pythonpath": str(REPO_ROOT),
                "isolation": {"kind": "host"},
            },
            "critic": {"enabled": False},
            "perception": {"depth": "none"},
            "wam4d": {"enabled": False},
            "limits": {"wall_seconds": 60.0, "max_resumes": 0},
        }
        backend = _make_debug_mock_backend()
        try:
            with mock.patch.dict(os.environ, {"E5PRIT_ISOLATION_TEST_DUMP": str(dump_path)}, clear=False):
                execute_episode_session(cfg, run_dir, backend=backend, segmenter=_NullSegmenter())
        finally:
            backend.close()

        self.assertTrue(dump_path.is_file(), "mock codex stub did not run")
        captured = json.loads(dump_path.read_text(encoding="utf-8"))
        proc_cwd = Path(captured["cwd"])
        argv = list(captured["argv"])
        codex_home = Path(captured["codex_home"])

        self.assertEqual(str(proc_cwd), _flag_value(argv, "-C"))
        for token in (str(proc_cwd), *argv):
            self.assertNotIn("canary_secret_label", token)
            self.assertNotIn("ep009", token)
            self.assertNotIn(str(run_dir), token)

        self.assertFalse(proc_cwd.is_relative_to(run_dir))
        self.assertFalse(proc_cwd.is_relative_to(run_dir.parent))
        self.assertEqual(captured["cwd_entries"], [])
        parent_entries = captured["parent_entries"]
        for forbidden in ("config.json", "private", "sibling_prior_ep"):
            self.assertNotIn(forbidden, parent_entries)
        for entry in parent_entries:
            self.assertNotIn("canary_secret_label", entry)

        for flag in DISABLED_AGENT_TOOL_FEATURES:
            self.assertTrue(_has_config_flag(argv, f"features.{flag}=false"), msg=flag)
            self.assertIn(f"{flag} = false", captured["config_toml"])

        self.assertTrue((run_dir / "config.json").is_file())
        self.assertTrue((run_dir / "result.json").is_file())
        self.assertTrue((run_dir / "token_usage.json").is_file())
        self.assertTrue((run_dir / "agent-01-task" / "prompt.md").is_file())
        self.assertTrue((run_dir / "agent-01-task" / "codex.jsonl").is_file())
        self.assertTrue((run_dir / "agent-01-task" / "codex_usage.json").is_file())
        self.assertFalse(proc_cwd.exists())
        self.assertFalse(codex_home.exists())

    def test_collect_codex_session_usage_recovers_mid_turn_tokens(self) -> None:
        codex_home = self.tmp_root / "usage_home"
        rollout_dir = codex_home / "sessions" / "2026" / "12" / "24"
        rollout_dir.mkdir(parents=True)
        rollout_file = rollout_dir / "rollout-mock.jsonl"
        rollout_file.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "type": "event_msg",
                            "payload": {
                                "type": "token_count",
                                "info": {
                                    "total_token_usage": {
                                        "input_tokens": 1000,
                                        "cached_input_tokens": 400,
                                        "output_tokens": 200,
                                        "reasoning_output_tokens": 50,
                                    }
                                },
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "event_msg",
                            "payload": {
                                "type": "token_count",
                                "info": {
                                    "total_token_usage": {
                                        "input_tokens": 3500,
                                        "cached_input_tokens": 1500,
                                        "output_tokens": 600,
                                        "reasoning_output_tokens": 120,
                                    }
                                },
                            },
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        codex_jsonl = self.tmp_root / "codex_mid_turn.jsonl"
        codex_jsonl.write_text(json.dumps({"type": "thread.started", "thread_id": "t1"}) + "\n", encoding="utf-8")
        snap = collect_codex_session_usage(codex_home, codex_jsonl)
        self.assertEqual(snap["source"], "codex_session_rollout")
        self.assertEqual(snap["input_tokens"], 2000)
        self.assertEqual(snap["cache_read_tokens"], 1500)
        self.assertEqual(snap["output_tokens"], 480)
        self.assertEqual(snap["thinking_tokens"], 120)
        self.assertEqual(snap["total_tokens"], 4100)
        self.assertEqual(snap["turns_completed"], 0)
        self.assertEqual(snap["api_calls"], 2)
        self.assertTrue(snap["halted_mid_turn"])
        self.assertFalse(snap["token_accounting_incomplete"])

        empty_home = self.tmp_root / "empty_usage_home"
        empty_home.mkdir()
        empty_snap = collect_codex_session_usage(empty_home, codex_jsonl)
        self.assertEqual(empty_snap["source"], "none")
        self.assertEqual(empty_snap["total_tokens"], 0)
        self.assertTrue(empty_snap["token_accounting_incomplete"])

    def test_critic_host_mode_isolation(self) -> None:
        run_dir = self.tmp_root / "critic_run"
        home_src = self.tmp_root / "critic_home_src"
        stage_root = self.tmp_root / "critic_stage"
        run_dir.mkdir()
        home_src.mkdir()
        stage_root.mkdir()
        img_file = self.tmp_root / "evidence.jpg"
        img_file.write_bytes(b"\xff\xd8\xff\xd9")

        seen: dict[str, object] = {}

        def _fake_exec(cmd: list[str], *, cwd: str, input: str, timeout: float) -> object:
            cwd_path = Path(cwd)
            seen["cmd"] = list(cmd)
            seen["cwd"] = cwd
            seen["timeout"] = timeout
            seen["has_schema"] = (cwd_path / "schema.json").is_file()
            seen["has_img"] = (cwd_path / "img_0.jpg").is_file()
            seen["input_len"] = len(input)
            verdict_json = json.dumps(
                {
                    "passed": True,
                    "confidence": 0.9,
                    "failure_modes": [],
                    "summary": "ok",
                    "next_action_hint": "",
                }
            )
            stdout = json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": verdict_json}})
            return types.SimpleNamespace(returncode=0, stdout=stdout, stderr="")

        host_critic = VisualAuditAgent(
            run_dir=run_dir,
            home_source=home_src,
            stage_root=stage_root,
            contained=False,
            iso={},
            proxy_url="",
            prepare_home_fn=prepare_session_home,
            exec_fn=_fake_exec,
        )
        verdict = host_critic({"attempt": 1, "image_paths": [str(img_file)], "instruction": "check"})
        self.assertIsNotNone(verdict)
        self.assertTrue(verdict["passed"])
        cmd = list(seen["cmd"])  # type: ignore[arg-type]
        captured_cwd = str(seen["cwd"])
        self.assertEqual(_flag_value(cmd, "-C"), captured_cwd)
        self.assertTrue(seen["has_schema"])
        self.assertTrue(seen["has_img"])
        for flag in DISABLED_AGENT_TOOL_FEATURES:
            self.assertTrue(_has_config_flag(cmd, f"features.{flag}=false"), msg=flag)
        self.assertFalse(Path(captured_cwd).exists())

        docker_critic = VisualAuditAgent(
            run_dir=run_dir,
            home_source=home_src,
            stage_root=stage_root,
            contained=True,
            iso={"image": "demo:latest"},
            proxy_url="http://127.0.0.1:8080",
            prepare_home_fn=prepare_session_home,
        )
        docker_argv = docker_critic._build_codex_argv("/critic_evidence/schema.json", [], workdir="/should-be-ignored")
        self.assertNotIn("-C", docker_argv)
        for flag in DISABLED_AGENT_TOOL_FEATURES:
            self.assertTrue(_has_config_flag(docker_argv, f"features.{flag}=false"), msg=flag)

    def test_codex_cli_honors_prepared_home_disabled_features(self) -> None:
        codex_bin = shutil.which("codex")
        if codex_bin is None:
            self.skipTest("codex binary not found")
        empty_src = self.tmp_root / "cli_src_home"
        prepared_home = self.tmp_root / "cli_prepared_home"
        empty_src.mkdir()
        prepare_session_home(empty_src, prepared_home, contained=False)
        proc_env = os.environ.copy()
        proc_env["CODEX_HOME"] = str(prepared_home)
        completed = subprocess.run(
            [codex_bin, "features", "list"],
            env=proc_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        features: dict[str, str] = {}
        for line in completed.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                features[parts[0]] = parts[-1].lower()
        # codex-cli 0.177.3 statically displays unified_exec=true in `features list`
        # even when disabled; actual tool schema removal is verified on the wire below.
        for flag in ("shell_tool", "unified_exec_tty", "view_image", "shell_snapshot", "multi_agent"):
            self.assertIn(flag, features, msg=f"missing feature {flag!r} in codex features list")
            self.assertEqual(features[flag], "false", msg=f"feature {flag!r} stayed {features[flag]!r}")

        captured: list[dict[str, object]] = []

        class _WireProbeHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8", errors="replace")
                captured.append(json.loads(body))
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"probe stop"}}')

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                del format, args

        srv = http.server.HTTPServer(("127.0.0.1", 0), _WireProbeHandler)
        port = srv.server_port
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            wire_src = self.tmp_root / "wire_src_home"
            wire_home = self.tmp_root / "wire_prepared_home"
            cli_home = self.tmp_root / "wire_user_home"
            ws_dir = self.tmp_root / f"ws-wire-{uuid.uuid4().hex[:12]}"
            for d in (wire_src, cli_home, ws_dir):
                d.mkdir()
            (wire_src / "config.toml").write_text(
                "\n".join(
                    [
                        'model = "gpt-5.4"',
                        'model_provider = "probe"',
                        "[model_providers.probe]",
                        'name = "probe"',
                        f'base_url = "http://127.0.0.1:{port}/v1"',
                        'wire_api = "responses"',
                        'env_key = "PROBE_KEY"',
                        "supports_websockets = false",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            prepare_session_home(wire_src, wire_home, contained=False)
            real_codex = Path.home() / ".local" / "bin" / "codex"
            wire_codex_bin = str(real_codex) if real_codex.is_file() else codex_bin
            cmd = [
                wire_codex_bin,
                "exec",
                "--skip-git-repo-check",
                "--json",
                "-C",
                str(ws_dir),
                "--sandbox",
                "read-only",
                *[tok for flag in DISABLED_AGENT_TOOL_FEATURES for tok in ("-c", f"features.{flag}=false")],
                "-",
            ]
            wire_env = {
                "PATH": os.environ["PATH"],
                "HOME": str(cli_home),
                "CODEX_HOME": str(wire_home),
                "PROBE_KEY": "sk-probe",
                "HTTP_PROXY": "http://127.0.0.1:1",
                "HTTPS_PROXY": "http://127.0.0.1:1",
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            }
            subprocess.run(
                cmd,
                input="hello",
                text=True,
                capture_output=True,
                env=wire_env,
                cwd=ws_dir,
                timeout=30,
                check=False,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertGreaterEqual(len(captured), 1, "expected at least one loopback /v1/responses POST")
        tools = captured[0].get("tools") or []
        tool_names = {
            str(entry.get("name") or entry.get("type"))
            for entry in tools  # type: ignore[union-attr]
            if isinstance(entry, dict)
        }
        forbidden_tools = {
            "exec_command",
            "write_stdin",
            "shell",
            "local_shell",
            "container.exec",
            "view_image",
            "apply_patch",
            "web_search",
            "multi_agent_v1",
        }
        leaked = tool_names & forbidden_tools
        self.assertFalse(leaked, msg=f"forbidden built-in tools exposed on wire: {sorted(leaked)}")
        input_blob = json.dumps(captured[0].get("input") or [], ensure_ascii=False)
        self.assertIn(f"<cwd>{ws_dir}</cwd>", input_blob)
        self.assertNotIn("canary_secret_label", input_blob)

    def test_deploy_yml_locks_model_and_effort(self) -> None:
        import yaml

        deploy_yml = POLICY_DIR / "deploy.yml"
        cfg = yaml.safe_load(deploy_yml.read_text(encoding="utf-8"))
        self.assertEqual(cfg["agent"]["model"], "gpt-6.3-astra")
        self.assertEqual(cfg["agent"]["effort"], "xhigh")
        self.assertEqual(cfg["critic"]["model"], "gpt-6.3-astra")
        self.assertEqual(cfg["critic"]["effort"], "high")
        self.assertIsNone(cfg["perception"]["demo_video_root"])

        cleared_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {
                "E5PRIT_RUA_MODEL",
                "E5PRIT_RUA_EFFORT",
                "E5PRIT_RUA_CRITIC_MODEL",
                "E5PRIT_RUA_CRITIC_EFFORT",
                "E5PRIT_RUA_DEMO_VIDEO_ROOT",
            }
        }
        with mock.patch.dict(os.environ, cleared_env, clear=True):
            ep_cfg = Model(cfg)._build_episode_config()
            self.assertEqual(ep_cfg["agent"]["model"], "gpt-6.3-astra")
            self.assertEqual(ep_cfg["agent"]["effort"], "xhigh")
            self.assertEqual(ep_cfg["critic"]["model"], "gpt-6.3-astra")
            self.assertEqual(ep_cfg["critic"]["effort"], "high")

        override_env = {
            **cleared_env,
            "E5PRIT_RUA_MODEL": "override-model",
            "E5PRIT_RUA_EFFORT": "low",
            "E5PRIT_RUA_CRITIC_MODEL": "override-critic",
            "E5PRIT_RUA_CRITIC_EFFORT": "medium",
        }
        with mock.patch.dict(os.environ, override_env, clear=True):
            ep_cfg_ov = Model(cfg)._build_episode_config()
            self.assertEqual(ep_cfg_ov["agent"]["model"], "override-model")
            self.assertEqual(ep_cfg_ov["agent"]["effort"], "low")
            self.assertEqual(ep_cfg_ov["critic"]["model"], "override-critic")
            self.assertEqual(ep_cfg_ov["critic"]["effort"], "medium")

    def test_preview_video_auto_discovery_and_opt_out(self) -> None:
        from e5prit_rua.core.engine import bootstrap
        from e5prit_rua.core.vision.reference_clip import ReferenceClipAnalyzer

        mp4_hdr = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"

        # 1. Direct layout: <root>/<scenario>/arx_x5/preview_video/episode_00/cam_head.mp4
        direct_root = self.tmp_root / "direct_pv"
        direct_ep = direct_root / "sample_scene" / "arx_x5" / "preview_video" / "episode_00"
        direct_ep.mkdir(parents=True)
        (direct_ep / "cam_head.mp4").write_bytes(mp4_hdr)
        self.assertTrue(ReferenceClipAnalyzer("sample_scene", clip_root=direct_root).available())

        # 2. Nested HF data/ layout: <root>/data/<scenario>/arx_x5/preview_video/episode_00/cam_head.mp4
        data_root = self.tmp_root / "data_pv"
        data_ep = data_root / "data" / "sample_scene" / "arx_x5" / "preview_video" / "episode_00"
        data_ep.mkdir(parents=True)
        (data_ep / "cam_head.mp4").write_bytes(mp4_hdr)
        self.assertTrue(ReferenceClipAnalyzer("sample_scene", clip_root=data_root).available())
        self.assertTrue(model_mod._has_valid_preview_root(data_root))
        self.assertTrue(bootstrap._has_preview_mp4s(data_root))

        # 3. Symlinked preview root must be rejected
        sym_root = self.tmp_root / "sym_pv"
        sym_root.symlink_to(data_root)
        self.assertFalse(ReferenceClipAnalyzer("sample_scene", clip_root=sym_root).available())
        self.assertFalse(model_mod._has_valid_preview_root(sym_root))
        self.assertFalse(bootstrap._has_preview_mp4s(sym_root))

        # 4. Symlinked intermediate data/ hop must be rejected
        sym_hop_root = self.tmp_root / "sym_hop_pv"
        sym_hop_root.mkdir()
        (sym_hop_root / "data").symlink_to(data_root / "data")
        self.assertFalse(ReferenceClipAnalyzer("sample_scene", clip_root=sym_hop_root).available())
        self.assertFalse(model_mod._has_valid_preview_root(sym_hop_root))
        self.assertFalse(bootstrap._has_preview_mp4s(sym_hop_root))

        # 5. bootstrap._find_clip_directory honors explicit override, "none" opt-out, and auto-discovery
        fake_weights_pv = self.tmp_root / "fake_repo" / "weights" / "preview_videos"
        fake_ep = fake_weights_pv / "data" / "sample_scene" / "arx_x5" / "preview_video" / "episode_00"
        fake_ep.mkdir(parents=True)
        (fake_ep / "cam_head.mp4").write_bytes(mp4_hdr)

        fake_bootstrap_file = self.tmp_root / "fake_repo" / "e5prit_rua" / "core" / "engine" / "bootstrap.py"
        fake_bootstrap_file.parent.mkdir(parents=True)
        fake_bootstrap_file.touch()

        clean_env = {k: v for k, v in os.environ.items() if k != "E5PRIT_RUA_DEMO_VIDEO_ROOT"}
        with mock.patch.object(bootstrap, "__file__", str(fake_bootstrap_file)):
            with mock.patch.dict(os.environ, clean_env, clear=True):
                self.assertEqual(bootstrap._find_clip_directory({}, {"demo_video_root": None}, {}), str(fake_weights_pv))
                self.assertIsNone(bootstrap._find_clip_directory({}, {"demo_video_root": "none"}, {}))
                self.assertEqual(
                    bootstrap._find_clip_directory({}, {"demo_video_root": str(direct_root)}, {}),
                    str(direct_root),
                )
            with mock.patch.dict(os.environ, {**clean_env, "E5PRIT_RUA_DEMO_VIDEO_ROOT": "none"}, clear=True):
                self.assertIsNone(bootstrap._find_clip_directory({}, {"demo_video_root": None}, {}))
            with mock.patch.dict(
                os.environ,
                {**clean_env, "E5PRIT_RUA_DEMO_VIDEO_ROOT": str(direct_root)},
                clear=True,
            ):
                self.assertEqual(bootstrap._find_clip_directory({}, {"demo_video_root": None}, {}), str(direct_root))

        # 6. Model._build_episode_config auto-discovers weights/preview_videos, overrides, and opts out
        fake_model_file = self.tmp_root / "fake_repo" / "policy" / "E5prit_RUA" / "model.py"
        fake_model_file.parent.mkdir(parents=True, exist_ok=True)
        fake_model_file.touch()
        m = Model({"env_cfg_type": "arx_x5", "action_type": "joint", "perception": {"demo_video_root": None}})
        m._e5prit_root = self.tmp_root / "fake_repo"
        with mock.patch.object(model_mod, "__file__", str(fake_model_file)):
            with mock.patch.dict(os.environ, clean_env, clear=True):
                self.assertEqual(m._build_episode_config()["perception"]["demo_video_root"], str(fake_weights_pv))
            with mock.patch.dict(os.environ, {**clean_env, "E5PRIT_RUA_DEMO_VIDEO_ROOT": "none"}, clear=True):
                self.assertIsNone(m._build_episode_config()["perception"]["demo_video_root"])
            with mock.patch.dict(
                os.environ,
                {**clean_env, "E5PRIT_RUA_DEMO_VIDEO_ROOT": str(direct_root)},
                clear=True,
            ):
                self.assertEqual(m._build_episode_config()["perception"]["demo_video_root"], str(direct_root))

    def test_wam4d_service_sha256_and_strict_identity(self) -> None:
        import hashlib
        import re
        from services import wam4d_service
        from e5prit_rua.core.vision.http_clients import EndpointGuard, WAM4D_WEIGHT_SHA256
        from e5prit_rua.core.vision.models import VisionError

        self.assertEqual(wam4d_service.OFFICIAL_WEIGHT_SHA256, WAM4D_WEIGHT_SHA256)
        dl_text = (POLICY_DIR / "download_checkpoint.sh").read_text(encoding="utf-8")
        repro_text = (POLICY_DIR / "docs" / "reproduction.md").read_text(encoding="utf-8")
        for key, digest in wam4d_service.OFFICIAL_WEIGHT_SHA256.items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$", msg=f"{key} sha256 must be 64 lowercase hex chars")
            self.assertIn(digest, dl_text, msg=f"{key} sha256 missing in download_checkpoint.sh")
            self.assertIn(digest, repro_text, msg=f"{key} sha256 missing in docs/reproduction.md")
        del re

        wam_root = self.tmp_root / "wam_bundle"
        files = {
            "gae4d": wam_root / "weights" / "gae4d" / "gae4d_encoder.safetensors",
            "physbrain": wam_root / "weights" / "physbrain" / "model-1214.pt",
            "wam4d": wam_root / "weights" / "wam4d" / "best.safetensors",
        }
        expected: dict[str, str] = {}
        for key, path in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = f"fake-weight-{key}".encode("utf-8")
            path.write_bytes(payload)
            expected[key] = hashlib.sha256(payload).hexdigest()

        digests, combined = wam4d_service.verify_wam_weights(wam_root, expected_sha256=expected)
        self.assertEqual(digests, expected)
        self.assertEqual(combined, wam4d_service.combined_weights_sha256(expected))

        unv_digests, unv_combined = wam4d_service.verify_wam_weights(wam_root, skip_sha256=True)
        self.assertEqual(unv_combined, "unverified")
        self.assertEqual(set(unv_digests.values()), {"unverified"})

        files["wam4d"].write_bytes(b"tampered")
        with self.assertRaises(SystemExit):
            wam4d_service.verify_wam_weights(wam_root, expected_sha256=expected)

        def _check_server(**kwargs: object) -> dict[str, object]:
            srv = wam4d_service.create_server("127.0.0.1", 0, runner=wam4d_service._MockWam4dRunner(), **kwargs)
            thr = threading.Thread(target=srv.serve_forever, daemon=True)
            thr.start()
            try:
                guard = EndpointGuard(wam_url=f"http://127.0.0.1:{srv.server_port}", timeout=5.0)
                return guard._check_wam_service()
            finally:
                srv.shutdown()
                srv.server_close()
                thr.join(timeout=2.0)

        good_combined = wam4d_service.combined_weights_sha256(wam4d_service.OFFICIAL_WEIGHT_SHA256)
        info = _check_server(
            model_id=wam4d_service.MODEL_ID,
            revision=wam4d_service.REVISION,
            checkpoint_sha256=good_combined,
            weights_sha256=wam4d_service.OFFICIAL_WEIGHT_SHA256,
            mock=False,
        )
        self.assertTrue(info["stateless"])
        self.assertEqual(info["model"], wam4d_service.MODEL_ID)

        with self.assertRaisesRegex(VisionError, "wam_service_mock_rejected"):
            _check_server(
                model_id=wam4d_service.MODEL_ID,
                revision=wam4d_service.REVISION,
                checkpoint_sha256=good_combined,
                weights_sha256=wam4d_service.OFFICIAL_WEIGHT_SHA256,
                mock=True,
            )

        bad_weights = dict(wam4d_service.OFFICIAL_WEIGHT_SHA256, wam4d="0" * 64)
        with self.assertRaisesRegex(VisionError, "wam_service_checksum_mismatch"):
            _check_server(
                model_id=wam4d_service.MODEL_ID,
                revision=wam4d_service.REVISION,
                checkpoint_sha256=wam4d_service.combined_weights_sha256(bad_weights),
                weights_sha256=bad_weights,
                mock=False,
            )

    def test_wam4d_service_stateless_predict_and_reset_endpoint(self) -> None:
        import numpy as np
        from services import wam4d_service
        from e5prit_rua.core.link.wam_client import RemoteWamClient

        recorded_episode_ids: list[str] = []
        reset_calls = 0

        class _TrackingRunner:
            def predict(self, obs: dict[str, object], instruction: str) -> list[list[float]]:
                del instruction
                recorded_episode_ids.append(str(obs.get("episode_id", "")))
                return [[0.0] * 14]

            def reset(self) -> None:
                nonlocal reset_calls
                reset_calls += 1

        srv = wam4d_service.create_server(
            "127.0.0.1",
            0,
            runner=_TrackingRunner(),
            model_id=wam4d_service.MODEL_ID,
            revision=wam4d_service.REVISION,
            checkpoint_sha256=wam4d_service.combined_weights_sha256(wam4d_service.OFFICIAL_WEIGHT_SHA256),
            weights_sha256=wam4d_service.OFFICIAL_WEIGHT_SHA256,
            mock=False,
        )
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}"
            c1 = RemoteWamClient(url, timeout_s=5.0)
            c2 = RemoteWamClient(url, timeout_s=5.0)
            self.assertNotEqual(c1.episode_id, c2.episode_id)
            obs_input = {"q0": [0.0] * 14, "step": 0}
            r1 = c1.predict(obs_input, "hold")
            r2 = c2.predict(obs_input, "hold")
            self.assertNotIn("episode_id", obs_input)
            self.assertEqual(r1["status"], "ok")
            self.assertEqual(r2["status"], "ok")
            self.assertEqual(recorded_episode_ids, [c1.episode_id, c2.episode_id])
            self.assertTrue(c1.reset())
            self.assertEqual(reset_calls, 1)
        finally:
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=2.0)

        events: list[tuple[str, object]] = []

        class _FakeHistory:
            def __init__(self, sample: dict[str, object]) -> None:
                self._sample = sample

            def attach(self, sample: dict[str, object]) -> dict[str, object]:
                return dict(sample)

        class _FakeModel:
            def __init__(self) -> None:
                self._replan_counter = 7
                self._prev_tail = "stale"

            def reset(self) -> None:
                events.append(("reset", self._replan_counter))

            def infer_atomic(self, sample: dict[str, object]) -> list[dict[str, list[float]]]:
                events.append(("infer", sample["client_id"]))
                self._replan_counter = 99
                self._prev_tail = "dirty"
                return [
                    {
                        "left_arm_joint_state": [0.0] * 6,
                        "left_ee_joint_state": [0.0],
                        "right_arm_joint_state": [0.0] * 6,
                        "right_ee_joint_state": [0.0],
                    }
                ]

        runner = wam4d_service.Wam4dRunner.__new__(wam4d_service.Wam4dRunner)
        runner._history_cls = _FakeHistory
        runner._model = _FakeModel()
        blank = np.zeros((4, 4, 3), dtype=np.uint8)
        obs = {"rgb": {"head": blank, "left_wrist": blank, "right_wrist": blank}, "q0": [0.0] * 14, "step": 0}
        runner.predict(obs, "hold")
        runner.predict(obs, "hold")
        self.assertEqual(runner._model._replan_counter, 0)
        self.assertIsNone(runner._model._prev_tail)
        infer_client_ids = [val for kind, val in events if kind == "infer"]
        self.assertEqual(len(infer_client_ids), 2)
        self.assertNotEqual(infer_client_ids[0], infer_client_ids[1])
        for cid in infer_client_ids:
            self.assertTrue(str(cid).startswith("stateless-"))
        self.assertEqual([kind for kind, _ in events], ["reset", "infer", "reset", "reset", "infer", "reset"])

    def test_resolve_codex_home_source_precedence(self) -> None:
        cfg_dir = self.tmp_root / "cfg_home"
        e5_dir = self.tmp_root / "e5_home"
        generic_dir = self.tmp_root / "generic_home"
        fake_home = self.tmp_root / "fake_user_home"
        default_dir = fake_home / ".codex"
        base_env = {k: v for k, v in os.environ.items() if k not in {"E5PRIT_RUA_CODEX_HOME", "CODEX_HOME"}}

        with mock.patch.object(Path, "home", return_value=fake_home):
            with mock.patch.dict(os.environ, base_env, clear=True):
                self.assertEqual(resolve_codex_home_source({}), default_dir)
                self.assertEqual(resolve_codex_home_source({"codex_home_source": str(cfg_dir)}), cfg_dir)
            with mock.patch.dict(os.environ, {**base_env, "CODEX_HOME": str(generic_dir)}, clear=True):
                self.assertEqual(resolve_codex_home_source({}), generic_dir)
                self.assertEqual(resolve_codex_home_source({"codex_home_source": str(cfg_dir)}), cfg_dir)
            with mock.patch.dict(
                os.environ,
                {**base_env, "CODEX_HOME": str(generic_dir), "E5PRIT_RUA_CODEX_HOME": str(e5_dir)},
                clear=True,
            ):
                self.assertEqual(resolve_codex_home_source({}), e5_dir)
                self.assertEqual(resolve_codex_home_source({"codex_home_source": str(cfg_dir)}), cfg_dir)

        auth_src = self.tmp_root / "auth_only_src"
        auth_src.mkdir()
        (auth_src / "auth.json").write_text('{"tokens":{}}', encoding="utf-8")
        prepared = self.tmp_root / "auth_only_prepared"
        prepare_session_home(auth_src, prepared, contained=False)
        copied_auth = prepared / "auth.json"
        self.assertTrue(copied_auth.is_file())
        self.assertEqual(stat.S_IMODE(copied_auth.stat().st_mode), 0o600)
        cfg_text = (prepared / "config.toml").read_text(encoding="utf-8")
        for flag in DISABLED_AGENT_TOOL_FEATURES:
            self.assertIn(f"{flag} = false", cfg_text)

    def test_loopback_http_bypasses_proxy_env(self) -> None:
        from services import verify_services, wam4d_service
        from e5prit_rua.core.link.wam_client import RemoteWamClient

        srv = wam4d_service.create_server(
            "127.0.0.1",
            0,
            runner=wam4d_service._MockWam4dRunner(),
            model_id=wam4d_service.MODEL_ID,
            revision=wam4d_service.REVISION,
            checkpoint_sha256=wam4d_service.combined_weights_sha256(wam4d_service.OFFICIAL_WEIGHT_SHA256),
            weights_sha256=wam4d_service.OFFICIAL_WEIGHT_SHA256,
            mock=False,
        )
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}"
            hostile_env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"NO_PROXY", "no_proxy", "http_proxy", "HTTP_PROXY", "ALL_PROXY", "all_proxy"}
            }
            hostile_env.update(
                {
                    "http_proxy": "http://127.0.0.1:9",
                    "HTTP_PROXY": "http://127.0.0.1:9",
                    "ALL_PROXY": "http://127.0.0.1:9",
                }
            )
            with mock.patch.dict(os.environ, hostile_env, clear=True):
                health = verify_services._fetch_json(f"{url}/health", 5.0)
                self.assertEqual(health.get("model"), wam4d_service.MODEL_ID)
                client = RemoteWamClient(url, timeout_s=5.0)
                pred = client.predict({"q0": [0.0] * 14, "step": 0}, "hold")
                self.assertEqual(pred.get("status"), "ok")
                self.assertTrue(client.reset())
        finally:
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=2.0)

    def test_requirements_manifests_pin_numpy1_and_service_deps(self) -> None:
        req_main = (POLICY_DIR / "requirements.txt").read_text(encoding="utf-8")
        pyproject = (POLICY_DIR / "pyproject.toml").read_text(encoding="utf-8")
        req_sam3 = (POLICY_DIR / "services" / "requirements-sam3.txt").read_text(encoding="utf-8")
        req_moge3 = (POLICY_DIR / "services" / "requirements-moge3.txt").read_text(encoding="utf-8")
        req_wam4d = (POLICY_DIR / "services" / "requirements-wam4d.txt").read_text(encoding="utf-8")

        for text in (req_main, pyproject, req_sam3, req_moge3, req_wam4d):
            self.assertIn("numpy>=1.26,<2", text)
            self.assertIn("opencv-python-headless>=4.8,<4.12", text)
        for text in (req_sam3, req_moge3, req_wam4d):
            self.assertIn("scipy>=1.11,<1.16", text)
        self.assertIn("setuptools<81", req_sam3)
        self.assertIn("psutil>=5.9", req_sam3)
        self.assertNotIn("decord", req_sam3)
        self.assertIn("matplotlib>=3.8,<3.10", req_moge3)
        self.assertIn("contourpy>=1.0.1,<1.4", req_moge3)
        self.assertIn("requests>=2.31", req_wam4d)
        self.assertIn("transformers>=5.0,<5.40", req_wam4d)

    def test_session_host_fatal_error_fast_fails_without_resumes_and_closes_pipes(self) -> None:
        import gc
        import warnings

        run_dir = self.tmp_root / "fatal_run"
        home_src = self.tmp_root / "fatal_home_src"
        home_src.mkdir()
        counter_file = self.tmp_root / "stub_count.txt"
        stub_path = self.tmp_root / "fatal_codex_stub.py"
        stub_source = "\n".join(
            [
                f"#!{sys.executable}",
                "import json, os, pathlib, sys",
                "_ = sys.stdin.read()",
                "cnt_path = pathlib.Path(os.environ['E5PRIT_FATAL_STUB_COUNT'])",
                "n = int(cnt_path.read_text(encoding='utf-8')) if cnt_path.is_file() else 0",
                "cnt_path.write_text(str(n + 1), encoding='utf-8')",
                "print(json.dumps({'type': 'thread.started', 'thread_id': 't-fatal-1'}), flush=True)",
                "print(json.dumps({'type': 'error', 'message': \"You've hit your usage limit. Please try again later.\"}), flush=True)",
                "raise SystemExit(1)",
            ]
        )
        stub_path.write_text(stub_source + "\n", encoding="utf-8")
        stub_path.chmod(stub_path.stat().st_mode | stat.S_IXUSR)

        cfg = {
            "backend": {"task": "fatal_test"},
            "agent": {
                "binary": str(stub_path),
                "codex_home_source": str(home_src),
                "python": sys.executable,
                "pythonpath": str(REPO_ROOT),
                "isolation": {"kind": "host"},
            },
            "critic": {"enabled": False},
            "perception": {"depth": "none"},
            "wam4d": {"enabled": False},
            "limits": {"wall_seconds": 60.0, "max_resumes": 4},
        }
        backend = _make_debug_mock_backend()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                with mock.patch.dict(os.environ, {"E5PRIT_FATAL_STUB_COUNT": str(counter_file)}, clear=False):
                    summary = execute_episode_session(cfg, run_dir, backend=backend, segmenter=_NullSegmenter())
                gc.collect()
        finally:
            backend.close()

        self.assertTrue(str(summary["stop_reason"]).startswith("agent_fatal_error:"), msg=summary["stop_reason"])
        self.assertEqual(summary["agent_resumes"], [])
        self.assertEqual(int(counter_file.read_text(encoding="utf-8")), 1)
        res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(res_warnings, [], msg=str([str(w.message) for w in res_warnings]))

if __name__ == "__main__":
    unittest.main()
