"""The shell in which the model may calculate, closed off by Codex's own sandbox.

With ``shell`` in ``deploy.yml`` the model can run commands, such as a few lines of Python. A
command starts in a folder of the model's own, the only place where it can write. What it leaves
there stays until the episode ends. The subfolder ``images`` holds the camera images and robot
states that the model received, which it can only read. A command can run the system's programs
and ``shell_python``, and read the folders these need, but no other file. It can reach neither the
network nor other processes. On Linux Codex enforces this with bubblewrap, which needs user
namespaces.
``check`` tries it out before the model is asked anything, because not every machine allows them.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import shutil
import socket
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .settings import Settings

PROFILE = "calculator"
"""The name under which Codex knows the permissions of the shell."""

ETC = ("alternatives", "bash.bashrc", "ld.so.cache")
"""What programs need of /etc. The rest stays closed, because it can hold the machine's secrets."""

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
    attempt("read " + path, lambda: open(path, "rb").close())
for folder in ("images", "/", "/tmp", "/var/tmp", "/dev/shm"):
    attempt("write to " + folder, lambda: tempfile.TemporaryFile(dir=folder).close())
if resource.getrlimit(resource.RLIMIT_FSIZE) != (asked["file_bytes"],) * 2:
    found.append("write files of any size")
if len(os.sched_getaffinity(0)) > asked["cpus"]:
    found.append("use more processors")
attempt("reach the network", lambda: socket.create_connection(("127.0.0.1", asked["port"]), 1).close())
name = asked["variable"].encode() + b"="
for process in filter(str.isdigit, os.listdir("/proc")):
    attempt("read the API key", lambda: name in open(f"/proc/{process}/environ", "rb").read())
print(json.dumps(sorted(set(found))))
"""


def switches(command: list[str], env: dict[str, str], folder: Path, settings: Settings) -> list[str]:
    """The ``key=value`` settings with which ``command``, a Codex, offers the closed shell in ``folder``."""
    python = settings.shell_python
    if not os.access(python, os.X_OK):
        raise RuntimeError(f"The shell has no Python at {python}. install.sh sets one up.")
    where = "import json, sys; print(json.dumps([sys.prefix, sys.base_prefix]))"
    prefixes = json.loads(_output([python, "-I", "-c", where], env, folder, settings))
    prefixes += _other_names(python, prefixes[1])
    # Codex starts each command through a link in its home that leads to its own program.
    links = Path(env["CODEX_HOME"]) / "tmp"
    script = f"readlink -f '{links}'/*/*/codex-linux-sandbox"
    program = _output([*command, "sandbox", "-P", ":read-only", "--", "/bin/sh", "-c", script], env, folder, settings)
    # ":minimal" is Codex's name for the folders of the system: /usr, /bin, /sbin, /lib, /lib64 and /etc.
    files = dict.fromkeys([":minimal", *prefixes, str(links), program.splitlines()[-1]], "read")
    files.update({str(folder): "write", str(folder / IMAGES): "read"})
    # A link in /etc leads to a folder with permissions of its own.
    files.update({str(item): "deny" for item in sorted(Path("/etc").iterdir())
                  if item.name not in ETC and not item.is_symlink()})
    path = os.pathsep.join(dict.fromkeys([os.path.dirname(python), "/usr/bin", "/bin"]))
    # Codex's own sandbox program reads them too, outside the sandbox. So TMPDIR must not name the folder:
    # Codex would keep a list of files to delete where the model can write.
    variables = {"PATH": path, "HOME": str(folder), **VARIABLES}
    return [
        "features.shell_tool=true",
        "features.unified_exec=true",
        # It would hold Codex's own variables, such as the API key.
        "features.shell_snapshot=false",
        "allow_login_shell=false",
        f'default_permissions="{PROFILE}"',
        f"permissions.{PROFILE}.filesystem={_table(files)}",
        f"permissions.{PROFILE}.network.enabled=false",
        'shell_environment_policy.inherit="none"',
        f"shell_environment_policy.set={_table(variables)}",
    ]


def limited(command: list[str], settings: Settings) -> list[str]:
    """``command`` such that it and what it starts run on few processors and write no file above the folder's limit."""
    prlimit = shutil.which("prlimit")
    if prlimit is None:
        raise RuntimeError("The shell needs `prlimit`, a part of util-linux, which was not found.")
    return [*few_cpus(settings), prlimit, f"--fsize={_limit_bytes(settings)}", *command]


def check(run: Callable[[dict[str, Any]], dict[str, Any]], files: list[Path], settings: Settings) -> None:
    """Raise RuntimeError unless Python works in the shell and the shell is closed.

    ``run`` gives the parameters of a ``command/exec`` request to the Codex of the episode and
    returns its result. ``files`` exist and must be out of reach.
    """
    with socket.create_server(("127.0.0.1", 0)) as listener:
        main = getattr(sys.modules["__main__"], "__file__", None)  # of the evaluation client
        closed = [os.path.abspath(file) for file in (*files, __file__, main, "/etc/hostname") if file]
        asked = {"files": closed, "port": listener.getsockname()[1], "packages": packages(), "modules": MODULES,
                 "variable": settings.api_key_env, "file_bytes": _limit_bytes(settings), "cpus": settings.shell_cpus}
        result = run({
            "command": ["python3", "-c", PROBE, json.dumps(asked)],
            "timeoutMs": round(settings.time_limit_s * 1000),
        })
    if result["exitCode"] != 0:
        reason = (result["stderr"] or result["stdout"]).strip()[-1000:]
        raise RuntimeError(f"The shell needs a python3 with the packages of {REQUIREMENTS} that runs in "
                           f"Codex's sandbox. install.sh sets one up. {reason}")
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
    parts = (Path(path).relative_to(folder) if Path(path).is_absolute() else Path(path)).parts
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


def _output(command: list[str], env: dict[str, str], cwd: Path, settings: Settings) -> str:
    """What ``command`` prints."""
    try:
        done = subprocess.run(command, env=env, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=settings.time_limit_s)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"The shell cannot be set up: {error}") from error
    if done.returncode != 0 or not done.stdout.strip():
        raise RuntimeError(f"The shell cannot be set up, {command[0]} exited with {done.returncode}: "
                           f"{done.stderr.strip()[-1000:]}")
    return done.stdout.strip()


def _table(values: dict[str, str]) -> str:
    """``values`` as an inline table of TOML."""
    return "{" + ", ".join(f"{json.dumps(key, ensure_ascii=False)} = {json.dumps(value, ensure_ascii=False)}"
                           for key, value in values.items()) + "}"
