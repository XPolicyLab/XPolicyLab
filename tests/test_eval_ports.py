"""The scripts with which eval.sh gives each evaluation a policy server of its own."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

UTILS = Path(__file__).resolve().parents[1] / "utils"
SERVE = "import socket, sys, time; s = socket.create_server(('127.0.0.1', int(sys.argv[1]))); time.sleep(60)"


class FreePortTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.taken = Path(folder.name) / "ports"
        text = (UTILS / "get_free_port.sh").read_text()
        self.assertEqual(text.count('"/tmp/xpolicylab_ports"'), 1)
        self.script = Path(folder.name) / "get_free_port.sh"
        self.script.write_text(text.replace("/tmp/xpolicylab_ports", str(self.taken)))

    def port(self, _=None):
        done = subprocess.run(["bash", str(self.script)], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return int(done.stdout)

    def test_a_port_is_given_out_once(self):
        # Without the folder two of 300 are the same in most runs.
        with ThreadPoolExecutor(4) as pool:
            ports = list(pool.map(self.port, range(300)))
        self.assertEqual(len(set(ports)), len(ports))
        self.assertEqual({int(file.name) for file in self.taken.iterdir()}, set(ports))

    def test_a_port_that_was_given_out_long_ago_is_free_again(self):
        self.taken.mkdir()
        old, new, other = (self.taken / name for name in ("40001", "40003", "notes"))
        for file in (old, new, other):
            file.touch()
        for file in (old, other):
            os.utime(file, (time.time() - 86400,) * 2)
        port = self.port()
        self.assertEqual({file.name for file in self.taken.iterdir()}, {"40003", "notes", str(port)})

    def test_a_link_in_place_of_the_folder_is_refused(self):
        elsewhere = self.taken.with_name("elsewhere")
        elsewhere.mkdir()
        (elsewhere / "123").touch()
        os.utime(elsewhere / "123", (0, 0))
        self.taken.symlink_to(elsewhere)
        done = subprocess.run(["bash", str(self.script)], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual([file.name for file in elsewhere.iterdir()], ["123"])


@unittest.skipUnless(os.path.exists("/proc/net/tcp"), "needs Linux")
class WaitForServerTests(unittest.TestCase):
    def start(self, *command):
        process = subprocess.Popen(command, start_new_session=True)
        self.addCleanup(process.wait)
        self.addCleanup(os.killpg, process.pid, 9)
        return process

    def wait_for(self, port, process):
        return subprocess.run(
            ["bash", str(UTILS / "wait_for_policy_server.sh"), "localhost", str(port), str(process.pid), "Policy server", "20"],
            capture_output=True, text=True, timeout=60,
        )

    def setUp(self):
        with socket.create_server(("127.0.0.1", 0)) as free:
            self.port = free.getsockname()[1]

    def test_the_client_starts_when_the_server_listens(self):
        # The server itself, and one that a launcher started, such as conda or torchrun.
        for command in ((sys.executable, "-c", SERVE, str(self.port)),
                        ("bash", "-c", f'"{sys.executable}" -c "{SERVE}" {self.port}; true')):
            with self.subTest(command=command[0]):
                process = self.start(*command)
                done = self.wait_for(self.port, process)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn("ready on", done.stdout)
                os.killpg(process.pid, 15)
                time.sleep(0.5)

    def test_the_server_of_another_evaluation_is_not_used(self):
        other = self.start(sys.executable, "-c", SERVE, str(self.port))
        self.assertEqual(self.wait_for(self.port, other).returncode, 0)
        loading = self.start("sleep", "60")  # this evaluation's server, which has not opened the port yet
        done = self.wait_for(self.port, loading)
        self.assertEqual(done.returncode, 1)
        self.assertIn("another process listens on it", done.stderr)
        self.assertNotIn("ready on", done.stdout)


if __name__ == "__main__":
    unittest.main()
