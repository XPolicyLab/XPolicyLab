"""The shell in which the model may calculate, closed off with bubblewrap (``bwrap``).

With ``shell: true`` in ``deploy.yml`` the model gets a ``run_shell`` tool for commands such as
a few lines of Python with NumPy. Each command starts in a folder of the model's own, the only
place where it can write. What it leaves there stays until the episode ends. The subfolder
``images`` holds the camera images and robot states that the model received, which it can only
read. A command can run the system's programs and ``shell_python``, and read the folders these
need, but no other file. It can reach neither the network nor other processes or host environment
variables. On Linux this is enforced with ``bwrap`` (bubblewrap), which needs user namespaces.
``check`` tries it out before the model is asked anything, because not every machine allows them.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from .settings import Settings

ETC = ("alternatives", "bash.bashrc", "ld.so.cache")
"""What programs need of /etc. The rest stays closed, because it can hold the machine's secrets."""

HOME = "/work"
"""Where the sandbox shows the model's own folder."""

IMAGES = "images"
"""The folder in the model's own that holds the camera images, which it can only read."""

REQUIREMENTS = Path(__file__).with_name("shell_requirements.txt")
"""What the model can import besides the standard library."""

MODULES = ("numpy", "scipy.optimize", "scipy.spatial.transform", "cv2", "PIL.Image", "skimage.measure",
           "sklearn.cluster", "shapely", "matplotlib.pyplot", "transforms3d")
"""Modules of these packages that ``check`` imports, because an installed one can still be broken."""

VARIABLES = {"MPLBACKEND": "Agg", "JOBLIB_MULTIPROCESSING": "0", "PYTHONDONTWRITEBYTECODE": "1"}
"""Without these Matplotlib looks for a screen, scikit-learn warns that it cannot share memory, and
Python leaves files of its own next to the model's scripts."""

MAX_OUTPUT_BYTES = 32_000
"""Of each of a command's two output streams. The middle of a longer one is left out."""

DEFAULT_TIMEOUT_S = 30.0
MAX_TIMEOUT_S = 120.0

TOOL_SPEC: dict[str, Any] = {
    "name": "run_shell",
    "description": (
        "Run a shell command for calculations, such as python3 -c '...' with NumPy, SciPy, or OpenCV, in a "
        "sandbox with no network access. Starts in your own working directory, with camera images in its "
        "read-only images/ subdirectory. Only files you write there persist between calls. No connection to "
        "the robot."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute with /bin/sh -c."},
            "timeout_s": {
                "type": "number", "minimum": 1, "maximum": MAX_TIMEOUT_S,
                "description": f"Seconds after which the command is stopped, {DEFAULT_TIMEOUT_S:g} by default.",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
    # Claude Code would put a longer result into a file that the model cannot open.
    "_meta": {"anthropic/maxResultSizeChars": 200_000},
}

# Runs in the sandbox and prints what a command can do there but must not.
PROBE = """
import json, os, resource, socket, sys, tempfile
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
    attempt("read " + path, lambda p=path: os.listdir(p) if os.path.isdir(p) else open(p, "rb").close())
for folder in ("images", "/", "/tmp", "/var/tmp", "/dev/shm"):
    attempt("write to " + folder, lambda d=folder: tempfile.TemporaryFile(dir=d).close())
if resource.getrlimit(resource.RLIMIT_FSIZE) != (asked["file_bytes"],) * 2:
    found.append("write files of any size")
if len(os.sched_getaffinity(0)) > asked["cpus"]:
    found.append("use more processors")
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
    """Runs commands inside a network-isolated ``bwrap`` sandbox that can write to one folder only."""

    def __init__(self, bwrap: list[str], prefix_args: list[str], folder: Path) -> None:
        self._bwrap = bwrap
        self._prefix_args = prefix_args
        self._folder = folder

    @classmethod
    def create(cls, folder: Path, settings: Settings) -> SandboxedShell:
        """Build a ``bwrap`` sandbox command for ``settings.shell_python`` rooted at ``folder``."""
        bwrap, prlimit = shutil.which("bwrap"), shutil.which("prlimit")
        if bwrap is None or prlimit is None:
            raise RuntimeError(
                "The shell needs bubblewrap (`bwrap`) on Linux with user namespaces, and `prlimit`; "
                f"`{'prlimit' if bwrap else 'bwrap'}` was not found."
            )
        python = settings.shell_python
        if not os.access(python, os.X_OK):
            raise RuntimeError(f"The shell has no Python at {python}. install.sh sets one up.")
        where = "import json, sys; print(json.dumps([sys.prefix, sys.base_prefix]))"
        prefixes = json.loads(_output([python, "-I", "-c", where], folder, settings))
        prefixes += _other_names(python, prefixes[1])
        if any(_under(path, HOME) for path in (python, *prefixes)):
            raise RuntimeError(f"The shell's Python must not lie in {HOME}, where the sandbox shows the model's "
                               "folder. Set shell_python to one elsewhere.")
        path = os.pathsep.join(dict.fromkeys([os.path.dirname(python), "/usr/bin", "/bin"]))
        args: list[str] = [
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv", "PATH", path,
            "--setenv", "HOME", HOME,
            "--setenv", "TMPDIR", HOME,
            *(part for name, value in VARIABLES.items() for part in ("--setenv", name, value)),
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
            "--bind", str(folder), HOME,
            "--ro-bind", str(folder / IMAGES), f"{HOME}/{IMAGES}",
            "--chdir", HOME,
            # bwrap's implicit root tmpfs and --dev tmpfs (which holds /dev/shm) are writable
            # unless remounted read-only; character devices like /dev/null stay usable.
            "--remount-ro", "/",
            "--remount-ro", "/dev",
        ])
        # Neither bwrap nor what it starts can write a file above the folder's limit.
        return cls([*few_cpus(settings), prlimit, f"--fsize={_limit_bytes(settings)}", bwrap], args, folder)

    def exec_argv(self, argv: list[str], timeout_s: float) -> dict[str, Any]:
        """Run ``argv`` inside the sandbox and return ``exitCode``, ``stdout``, ``stderr``."""
        cmd = [*self._bwrap, *self._prefix_args, "--", *argv]
        proc = subprocess.Popen(
            cmd,
            cwd="/",  # the model can close its own folder
            # Strip host env from bwrap itself too: inside --unshare-all + --proc /proc,
            # bwrap stays PID 1, so inheriting os.environ would expose secrets via /proc/1/environ.
            env={},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        deadline = time.monotonic() + max(timeout_s, 0.1)
        stdout, stderr = _Output(proc.stdout), _Output(proc.stderr)
        try:
            for output in (stdout, stderr):
                output.join(max(deadline - time.monotonic(), 0))
            try:
                proc.wait(max(deadline - time.monotonic(), 0.1))
                finished = not (stdout.is_alive() or stderr.is_alive())
            except subprocess.TimeoutExpired:
                finished = False
            if finished:
                return {"exitCode": proc.returncode, "stdout": stdout.text(), "stderr": stderr.text()}
            _kill_group(proc)
            proc.wait()
            for output in (stdout, stderr):
                output.join()
            note = f"Command timed out after {timeout_s:.1f} s."
            return {"exitCode": -1, "stdout": stdout.text(), "stderr": f"{stderr.text()}\n{note}".lstrip()}
        except BaseException:
            if proc.poll() is None:
                _kill_group(proc)
                proc.wait()
            for output in (stdout, stderr):
                output.join(timeout=1.0)
            raise

    def run_command(self, command: str, timeout_s: float) -> dict[str, Any]:
        """Execute a ``/bin/sh -c`` command inside the sandbox. One that cannot start is the model's mistake."""
        try:
            self._folder.chmod(0o700)  # an earlier command can have closed it
            return self.exec_argv(["/bin/sh", "-c", command], timeout_s)
        except (OSError, ValueError) as error:  # such as a command that is too long
            return {"exitCode": -1, "stdout": "", "stderr": f"The command could not be started: {error}"}


class _Output(threading.Thread):
    """Reads ``stream`` to its end and keeps its beginning and end, so that no output fills the memory."""

    def __init__(self, stream: IO[bytes]) -> None:
        super().__init__(daemon=True)
        self._stream, self._size, self._first, self._last = stream, 0, b"", b""
        self.start()

    def run(self) -> None:
        half = MAX_OUTPUT_BYTES // 2
        with self._stream:
            while chunk := self._stream.read1(65536):
                self._size += len(chunk)
                room = half - len(self._first)
                self._first += chunk[:room]
                self._last = (self._last + chunk[room:])[-half:]

    def text(self) -> str:
        """What was kept. Bytes that are no text, such as those of a picture, are replaced."""
        left_out = self._size - len(self._first) - len(self._last)
        note = f"\n...[{left_out} bytes left out]...\n".encode() if left_out else b""
        return (self._first + note + self._last).decode("utf-8", errors="replace")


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
                 "variables": variables, "file_bytes": _limit_bytes(settings), "cpus": settings.shell_cpus}
        result = run({
            "command": ["python3", "-c", PROBE, json.dumps(asked)],
            "timeoutMs": round(settings.time_limit_s * 1000),
        })
    if result["exitCode"] != 0:
        reason = (result["stderr"] or result["stdout"]).strip()[-1000:]
        if reason.startswith("bwrap: "):
            raise RuntimeError("The shell needs user namespaces, which containers and Ubuntu 24.04 often forbid "
                               f"by default. {reason}")
        raise RuntimeError(f"The shell needs a python3 with the packages of {REQUIREMENTS} that runs in "
                           f"the sandbox. install.sh sets one up. {reason}")
    found = json.loads(result["stdout"])
    if found:
        raise RuntimeError(f"The shell is not closed. A command can {', '.join(found)}")


def keep_observation(folder: Path, images: dict[str, bytes], seen: dict[str, Any], history: bool) -> None:
    """Put what the model received at the control step ``seen["step"]`` into the image folder of ``folder``.

    ``cam_head.jpg`` is always the last image of its camera and ``state.json`` the last ``seen``, which holds
    the step, its time, the step of each camera's last image and the robot state. With ``history`` both also
    stay under their step, such as ``step0120_cam_head.jpg`` and ``step0120_state.json``. The model's commands
    can read but not change them.
    """
    folder.chmod(0o700)  # the model can take this right away
    files = {f"{camera}.jpg": image for camera, image in images.items()}
    files["state.json"] = json.dumps(seen).encode()
    for name, content in files.items():
        for kept in (name, *([f"step{seen['step']:04d}_{name}"] if history else [])):
            new = folder.with_name("next")  # moved into place, so no command reads half a file
            new.write_bytes(content)
            new.replace(folder / IMAGES / kept)


def read_inside(folder: Path, path: str) -> bytes:
    """The file ``path`` in ``folder``. A link on the way is refused, because it can lead out of the sandbox."""
    parts = (Path(path).relative_to(HOME) if Path(path).is_absolute() else Path(path)).parts
    if not parts or ".." in parts:
        raise ValueError("the path must stay inside the folder")
    here = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for number, part in enumerate(parts, 1):
            kind = os.O_DIRECTORY if number < len(parts) else os.O_NONBLOCK
            below = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | kind, dir_fd=here)
            os.close(here)
            here = below
        if not stat.S_ISREG(os.fstat(here).st_mode):
            raise ValueError("it is not a plain file")
        with os.fdopen(os.dup(here), "rb") as stream:
            return stream.read()
    finally:
        os.close(here)


def own_files(folder: Path) -> dict[Path, int]:
    """The plain files that the model keeps in ``folder``, with their bytes, without the camera images."""
    sizes = {}
    for here, folders, names in os.walk(folder):
        if here == str(folder):
            folders[:] = [name for name in folders if name != IMAGES]
        for file in (Path(here, name) for name in names):
            with contextlib.suppress(OSError):  # a command can delete it meanwhile, or close its folder
                facts = file.lstat()
                if stat.S_ISREG(facts.st_mode):
                    sizes[file] = facts.st_size
    return sizes


def excess(folder: Path, settings: Settings) -> str | None:
    """What the model is told when it keeps more in ``folder`` than it may."""
    kept = sum(own_files(folder).values())
    if kept <= _limit_bytes(settings):
        return None
    return (f"Your folder holds {kept / 1e6:.0f} MB, and it may hold {settings.shell_folder_mb:g} MB. "
            "Delete files there, then call this tool again.")


def archive(folder: Path, target: Path, settings: Settings) -> None:
    """Copy the plain files of the model in ``folder`` to ``target``, the smallest first, up to the limit."""
    target.mkdir()
    left = _limit_bytes(settings)
    for file, size in sorted(own_files(folder).items(), key=lambda item: item[1]):
        if not os.access(file, os.R_OK):  # the model can take this right away too
            continue
        left -= size
        if left < 0:
            break
        copy = target / file.relative_to(folder)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, copy)


def few_cpus(settings: Settings) -> list[str]:
    """The start of a command that then runs on ``shell_cpus`` of this process's processors only.

    They are chosen at random, so that evaluations side by side seldom get the same. What the command starts
    runs on them too, but a program can ask the system for others, which nothing here forbids.
    """
    taskset = shutil.which("taskset")
    if taskset is None:
        raise RuntimeError("The shell needs `taskset`, a part of util-linux, which was not found.")
    cpus = sorted(os.sched_getaffinity(0))
    chosen = random.sample(cpus, min(settings.shell_cpus, len(cpus)))
    return [taskset, "-c", ",".join(map(str, sorted(chosen)))]


def packages() -> dict[str, str]:
    """The packages that the shell's Python must have, with their versions."""
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    return dict(line.split("==") for line in lines if line and not line.startswith("#"))


def _limit_bytes(settings: Settings) -> int:
    return round(settings.shell_folder_mb * 1e6)


def _other_names(python: str, prefix: str) -> list[str]:
    """Paths of the folder ``prefix`` with a link in them, through which ``python`` leads to its program.

    A Python of uv, for example, is found in ``cpython-3.12``, a link to ``cpython-3.12.14``. It cannot start in
    the sandbox while the first is missing there.
    """
    names, path = [], python
    while os.path.islink(path):
        path = os.path.abspath(os.path.join(os.path.dirname(path), os.readlink(path)))
        names += [str(folder) for folder in Path(path).parents
                  if str(folder) != prefix and os.path.realpath(folder) == os.path.realpath(prefix)]
    return names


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


def _kill_group(proc: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
