"""Public offline contract tests. Run from a clean, installed Linux policy environment."""
import json
import os
from pathlib import Path
import stat
import asyncio
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from XPolicyLab.policy.BetaHarness import deploy, review_gateway as review
from XPolicyLab.policy.BetaHarness.episode_runtime import public_folder, validate_service
from XPolicyLab.policy.BetaHarness.download_demos import entries, ensure
from XPolicyLab.policy.BetaHarness.check_bundle import load
from XPolicyLab.policy.BetaHarness.release_check import check_policy
from betaharness.finish_critic import DIRECTIVE, PLAIN_SCHEMA, SCHEMA


def sample():
    state = {k: np.zeros(n) for k, n in deploy.joint_widths().items()}
    colors = {c: {"color": np.full((15, 31, 3), [100, 19, 42], np.uint8), "other": "discard"}
              for c in deploy.CAMERAS}
    return dict(state=state, vision=colors, instruction="discard",
                extra_info=dict(detailed_instruction="Public detail", private="discard"))


def public():
    return dict(public=dict(step=4, instruction="Public detail", body=None,
                            live_capture=dict(left=4, right=4, head=4), timeline=[[1, "look", "head"]],
                            history=[], images=["live"]), schema=PLAIN_SCHEMA,
                directive=DIRECTIVE, ttl=118, panels=["png"])


def route(steps=(0,), cameras=("head",)):
    return dict(tool="view_history", step=list(steps), camera=list(cameras))


class TestAdapter(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "Linux process groups")
    def test_cancel_also_retires_client_descendant(self):
        from XPolicyLab.policy.BetaHarness.episode_launcher import _retire_client

        async def probe():
            # A session leader exits on TERM, but its child ignores TERM.
            script = ("import os,signal,time\n"
                      "if os.fork() == 0:\n"
                      "    signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
                      "    print('ready',flush=True)\n"
                      "time.sleep(6)")
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", script, stdout=asyncio.subprocess.PIPE,
                start_new_session=True)
            self.assertEqual(await asyncio.wait_for(proc.stdout.readline(), 3), b"ready\n")
            await asyncio.wait_for(_retire_client(proc, .25), 2)
            self.assertEqual(await asyncio.wait_for(proc.stdout.read(), 1), b"")

        asyncio.run(probe())

    def test_installation(self):
        data, _ = load()
        self.assertTrue(check_policy("codex"))
        self.assertIn("betaharness/preview_kernel.c", data)

    def test_standard_projection(self):
        raw = sample()
        raw["unexpected"] = object()
        view = deploy.public_frame(raw)
        self.assertEqual(set(view), {"state", "vision", "extra_info"})
        self.assertEqual(view["extra_info"], {"detailed_instruction": "Public detail"})
        self.assertEqual(set(view["state"]), set(deploy.joint_widths()))
        for cam in view["vision"].values():
            self.assertEqual(set(cam), {"color"})
            self.assertEqual(cam["color"][0, 0].tolist(), [100, 19, 42])

    def test_joint_schema_comes_from_the_framework(self):
        deploy.joint_widths.cache_clear()
        self.addCleanup(deploy.joint_widths.cache_clear)
        with patch("XPolicyLab.utils.process_data.get_robot_action_dim_info",
                   return_value={"arm_dim": [4, 5], "ee_dim": [1, 1]}) as read:
            state = deploy.public_frame(sample())["state"]
            self.assertEqual(len(state["left_arm_joint_state"]), 4)
            self.assertEqual(len(deploy.checked(state)["right_arm_joint_state"]), 5)
            state["left_arm_joint_state"] = np.zeros(6)
            with self.assertRaises(ValueError):
                deploy.checked(state)
            read.assert_called_once_with("arx_x5")

    def test_public_instruction(self):
        raw = sample()
        del raw["extra_info"]
        with patch.dict(os.environ, EVAL_ENV_TYPE="sim"):
            with self.assertRaises(ValueError):
                deploy.public_frame(raw)
        with patch.dict(os.environ, EVAL_ENV_TYPE="debug"):
            self.assertEqual(deploy.public_frame(raw)["extra_info"]["detailed_instruction"], "discard")
            raw["extra_info"] = {"detailed_instruction": ""}
            with self.assertRaises(ValueError):
                deploy.public_frame(raw)

    def test_no_second_decoder(self):
        for val in (b"compressed", np.arange(18, dtype=np.uint8)):
            raw = sample()
            raw["vision"]["cam_head"]["color"] = val
            got = deploy.public_frame(raw)["vision"]["cam_head"]["color"]
            self.assertEqual(bytes(got), bytes(val))

    def test_joint_validation(self):
        for n in (np.nan, -0.1, 1.01):
            state = sample()["state"]
            state["right_ee_joint_state"][0] = n
            with self.assertRaises(ValueError):
                deploy.checked(state)

    def test_hold_uses_last_command(self):
        raw = sample()
        prev = {k: v.copy() for k, v in raw["state"].items()}
        prev["right_ee_joint_state"][0] = .58
        raw["state"]["left_arm_joint_state"][1] = 1.2
        hold = deploy._build_hold_action(raw, prev)
        self.assertEqual(hold["right_ee_joint_state"][0], .58)
        self.assertEqual(hold["left_arm_joint_state"][1], 1.2)

    def test_client_rejection_no_retry(self):
        events = []
        class Env:
            def is_episode_end(self): return False
            def get_obs(self): return sample()
            def take_action(self, action):
                events.append("step")
                return False
        class Client:
            def call(self, func_name, **kw):
                events.append(func_name)
                return [sample()["state"]]
        with self.assertRaises(RuntimeError):
            deploy.eval_one_episode(Env(), Client())
        self.assertEqual(events, ["reset", "update_obs", "get_action", "step", "reset"])

    def test_entry_scope(self):
        self.assertEqual(public_folder("entry"), public_folder("entry_random"))
        for entry in ("../x", "/abs", "a.mp4", "a:b", "a\\b", "a/b", "a\nb", True):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                public_folder(entry)
        self.assertIsNone(public_folder(None))

    def test_installer_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first = entries()[0]
            with self.assertRaises(FileNotFoundError):
                ensure(first, root, True)
            self.assertFalse(list(root.iterdir()))
            with self.assertRaises(ValueError):
                ensure(dict(first, path="data/RoboDojo/../private.dat"), root, False)
            path = root.joinpath(*Path(first["path"]).parts[2:])
            path.parent.mkdir(parents=True)
            path.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                ensure(first, root, False)
            self.assertEqual(path.read_bytes(), b"invalid")

    def test_endpoints(self):
        with patch.dict(os.environ, FIXTURE_KEY="placeholder"):
            validate_service("https://example.invalid/v1", "FIXTURE_KEY")
            validate_service("http://127.0.0.1:9898/v1", "FIXTURE_KEY")
            for url in ("http://example.invalid", "https://user@example.invalid", "https://example.invalid?k=x",
                        "https://example.invalid#k", "/path", None):
                with self.assertRaises(ValueError):
                    validate_service(url, "FIXTURE_KEY")


class TestReview(unittest.TestCase):
    def test_boundaries(self):
        valid = [route([0, 1]), route([0, 1], ["left", "right"])]
        self.assertEqual(len(review._select(json.dumps(dict(calls=valid)), 2)), 2)
        for invalid in ([route()]*3, [route([0,1,2]),route([0,1])], [route([True])], [route([-1])],
                        [route([3])], [route([4])], [route([1], ["other"])], [route([1,1])],
                        [dict(route(),tool="python")], [dict(route(),unexpected=True)]):
            with self.subTest(q=invalid), self.assertRaises(ValueError):
                review._select(json.dumps(dict(calls=invalid)), 3)
        with self.assertRaises(ValueError):
            review._select('{"calls":[],"calls":[]}', 2)

    def test_blank_context(self):
        ok = public()
        review._public(ok)
        for name in ("notes", "tool_trace", "evaluation"):
            bad = public()
            bad["public"][name] = "untrusted"
            with self.assertRaises(ValueError):
                review._public(bad)
        bad = public()
        bad["public"]["timeline"][0][1] = "text"
        with self.assertRaises(ValueError):
            review._public(bad)

    def test_demo_schema_binding(self):
        data = public()
        data["public"]["images"].append("demo")
        data["panels"].append("png")
        with self.assertRaises(ValueError):
            review._public(data)
        data["schema"] = SCHEMA
        self.assertIn("demo_alignment", review._public(data) and data["schema"]["required"])

    def test_no_stale_calls(self):
        stop = threading.Event()
        with self.assertRaises(TimeoutError):
            review._remaining(time.monotonic()-1, stop)
        stop.set()
        with self.assertRaises(TimeoutError):
            review._remaining(time.monotonic()+1, stop)

    def test_private_relay(self):
        with tempfile.TemporaryDirectory() as private:
            root = Path(private)
            self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
            path = root/"one"
            path.write_text('{"x":1}')
            with self.assertRaises(ValueError):
                review._read(path, 1)
            p = root/"two"
            p.symlink_to(path)
            with self.assertRaises(ValueError):
                review._read(p, 20)
            with review.review_service(root, "https://example.invalid", "UNUSED"):
                self.assertFalse((root/"answer-1.json").exists())


if __name__ == "__main__":
    unittest.main()
