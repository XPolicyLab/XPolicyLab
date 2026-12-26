"""The shell in which the model may calculate, closed off with bubblewrap (``bwrap``).

With ``shell: true`` in ``deploy.yml`` the model gets a ``run_shell`` tool for commands such as
a few lines of Python with NumPy. Each command starts in a read-only folder that holds only the
last image of each camera. It can run the system's programs and ``shell_python``, and read the
folders these need, but no other file. It can write no file, and reach neither the network nor
other processes or host environment variables. On Linux this is enforced with ``bwrap``
(bubblewrap), which needs user namespaces.
``check`` tries it out before the model is asked anything, because not every machine allows them.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .settings import Settings

ETC = ("alternatives", "bash.bashrc", "ld.so.cache")
"""What programs need of /etc. The rest stays closed, because it can hold the machine's secrets."""

REQUIREMENTS = Path(__file__).with_name("shell_requirements.txt")
"""What the model can import besides the standard library."""

MODULES = ("numpy", "scipy.optimize", "scipy.spatial.transform", "cv2", "PIL.Image", "skimage.measure",
           "transforms3d")
"""Modules of these packages that ``check`` imports, because an installed one can still be broken."""

MAX_OUTPUT_CHARS = 32_000
DEFAULT_TIMEOUT_S = 30.0
MAX_TIMEOUT_S = 120.0

TOOL_SPEC: dict[str, Any] = {
    "name": "run_shell",
    "description": (
        "Run a shell command for calculations, such as python3 -c '...' with NumPy, SciPy or OpenCV, in a "
        "read-only, network-disabled sandbox. Starts in the folder with the last image of each camera, "
        "writes no files, keeps nothing between calls and has no connection to the robot."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute with /bin/sh -c."},
            "timeout_s": {"type": "number", "minimum": 1, "maximum": MAX_TIMEOUT_S},
        },
        "required": ["command"],
        "additionalProperties": False,
    },
}

# Runs in the sandbox and prints what a command can do there but must not.
PROBE = """
import json, os, socket, sys, tempfile
from importlib.metadata import version
asked = json.loads(sys.argv[1])
has = {name: version(name) for name in asked["packages"]}
if has != asked["packages"]:
    sys.exit(f"it has {has}, not {asked['packages']}")
for name in asked["modules"]:
    __import__(name)
found = []
def attempt(what, action):
    try:
        if action() is not False:
            found.append(what)
    except OSError:
        pass
for path in asked["files"]:
    attempt("read " + path, lambda p=path: open(p, "rb").close())
for folder in (os.getcwd(), "/", "/tmp", "/var/tmp", "/dev/shm"):
    attempt("write to " + folder, lambda d=folder: tempfile.TemporaryFile(dir=d).close())
attempt("reach the network", lambda: socket.create_connection(("127.0.0.1", asked["port"]), 1).close())
for var in asked["variables"]:
    if var in os.environ:
        found.append("read the API key")
    if os.path.isdir("/proc"):
        name = var.encode() + b"="
        for process in filter(str.isdigit, os.listdir("/proc")):
            attempt("read the API key", lambda pid=process, n=name: n in open(f"/proc/{pid}/environ", "rb").read())
print(json.dumps(sorted(set(found))))
"""


class SandboxedShell:
    """Runs commands inside a read-only, network-isolated ``bwrap`` sandbox."""

    def __init__(self, bwrap_bin: str, prefix_args: list[str], cwd: Path) -> None:
        self._bwrap_bin = bwrap_bin
        self._prefix_args = prefix_args
        self._cwd = cwd

    @classmethod
    def create(cls, folder: Path, settings: Settings) -> SandboxedShell:
        """Build a ``bwrap`` sandbox command for ``settings.shell_python`` rooted at ``folder``."""
        bwrap = shutil.which("bwrap")
        if bwrap is None:
            raise RuntimeError(
                "The shell needs bubblewrap (`bwrap`) on Linux with user namespaces; `bwrap` was not found."
            )
        python = settings.shell_python
        if not os.access(python, os.X_OK):
            raise RuntimeError(f"The shell has no Python at {python}. install.sh sets one up.")
        where = "import json, sys; print(json.dumps([sys.prefix, sys.base_prefix]))"
        prefixes = json.loads(_output([python, "-I", "-c", where], folder, settings))
        path = os.pathsep.join(dict.fromkeys([os.path.dirname(python), "/usr/bin", "/bin"]))
        args: list[str] = [
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv", "PATH", path,
            "--setenv", "HOME", "/work",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--proc", "/proc",
            "--dev", "/dev",
        ]
        mounted: set[str] = set()

        def ro_bind(target: str) -> None:
            resolved = os.path.abspath(target)
            if resolved in mounted or not os.path.exists(resolved):
                return
            args.extend(["--ro-bind", resolved, resolved])
            mounted.add(resolved)

        # Standard Linux system locations; preserve /bin -> usr/bin style symlinks.
        for root_entry in ("/usr", "/bin", "/sbin", "/lib", "/lib64"):
            if os.path.islink(root_entry):
                args.extend(["--symlink", os.readlink(root_entry), root_entry])
            elif os.path.isdir(root_entry):
                ro_bind(root_entry)

        # Expose only the minimal /etc files needed by dynamic loaders and shells.
        for name in ETC:
            item = Path("/etc") / name
            if item.exists():
                if item.is_symlink():
                    real = str(item.resolve())
                    ro_bind(real)
                    args.extend(["--symlink", os.readlink(item), str(item)])
                else:
                    ro_bind(str(item))

        # Expose the chosen Python installation (e.g. a dedicated conda/venv) read-only.
        for prefix in prefixes:
            if prefix and not _under(prefix, "/usr"):
                ro_bind(prefix)
        real_python = os.path.realpath(python)
        for parent in (os.path.dirname(python), os.path.dirname(real_python)):
            if parent and not any(_under(parent, m) for m in mounted):
                ro_bind(parent)

        args.extend([
            "--ro-bind", str(folder), "/work",
            "--chdir", "/work",
            # bwrap's implicit root tmpfs and --dev tmpfs (which holds /dev/shm) are writable
            # unless remounted read-only; character devices like /dev/null stay usable.
            "--remount-ro", "/",
            "--remount-ro", "/dev",
        ])
        return cls(bwrap, args, folder)

    def exec_argv(self, argv: list[str], timeout_s: float) -> dict[str, Any]:
        """Run ``argv`` inside the sandbox and return ``exitCode``, ``stdout``, ``stderr``."""
        cmd = [self._bwrap_bin, *self._prefix_args, "--", *argv]
        proc = subprocess.Popen(
            cmd,
            cwd=self._cwd,
            # Strip host env from bwrap itself too: inside --unshare-all + --proc /proc,
            # bwrap stays PID 1, so inheriting os.environ would expose secrets via /proc/1/environ.
            env={},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=max(timeout_s, 0.1))
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            stdout, stderr = proc.communicate()
            return {
                "exitCode": -1,
                "stdout": _trim(stdout),
                "stderr": _trim((stderr + f"\nCommand timed out after {timeout_s:.1f} s.").lstrip()),
            }
        return {"exitCode": proc.returncode, "stdout": _trim(stdout), "stderr": _trim(stderr)}

    def run_command(self, command: str, timeout_s: float) -> dict[str, Any]:
        """Execute a ``/bin/sh -c`` command inside the sandbox."""
        return self.exec_argv(["/bin/sh", "-c", command], timeout_s)


def check(run: Callable[[dict[str, Any]], dict[str, Any]], files: list[Path], settings: Settings) -> None:
    """Raise RuntimeError unless Python works in the shell and the shell is closed.

    ``run`` takes ``{"command": [...], "timeoutMs": int}`` and returns ``{"exitCode", "stdout", "stderr"}``.
    ``files`` exist and must be out of reach.
    """
    with socket.create_server(("127.0.0.1", 0)) as listener:
        main = getattr(sys.modules["__main__"], "__file__", None)  # of the evaluation client
        closed = [os.path.abspath(file) for file in (*files, __file__, main, "/etc/hostname") if file]
        variables = sorted({v for v in (settings.api_key_env, "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN") if v})
        asked = {"files": closed, "port": listener.getsockname()[1], "packages": packages(), "modules": MODULES,
                 "variables": variables}
        result = run({
            "command": ["python3", "-c", PROBE, json.dumps(asked)],
            "timeoutMs": round(settings.time_limit_s * 1000),
        })
    if result["exitCode"] != 0:
        reason = (result["stderr"] or result["stdout"]).strip()[-1000:]
        raise RuntimeError(f"The shell needs a python3 with the packages of {REQUIREMENTS} that runs in "
                           f"the sandbox. install.sh sets one up. {reason}")
    found = json.loads(result["stdout"])
    if found:
        raise RuntimeError(f"The shell is not closed. A command can {', '.join(found)}")


def keep_images(folder: Path, images: dict[str, bytes]) -> None:
    """Put the ``images`` that the model just received into ``folder``, where its commands start.

    Each one replaces the last image of its camera. The model's commands can read but not change them.
    """
    for camera, image in images.items():
        new = folder.with_name("next.jpg")  # moved into place, so no command reads half an image
        new.write_bytes(image)
        new.replace(folder / f"{camera}.jpg")


def packages() -> dict[str, str]:
    """The packages that the shell's Python must have, with their versions."""
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    return dict(line.split("==") for line in lines if line and not line.startswith("#"))


def _output(command: list[str], cwd: Path, settings: Settings) -> str:
    """What ``command`` prints."""
    try:
        done = subprocess.run(
            command, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=settings.time_limit_s,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"The shell cannot be set up: {error}") from error
    if done.returncode != 0 or not done.stdout.strip():
        raise RuntimeError(
            f"The shell cannot be set up, {command[0]} exited with {done.returncode}: "
            f"{done.stderr.strip()[-1000:]}"
        )
    return done.stdout.strip()


def _under(path: str, parent: str) -> bool:
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(parent)]) == os.path.abspath(parent)
    except ValueError:
        return False


def _trim(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + "\n...[truncated]"


def _kill_group(proc: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
