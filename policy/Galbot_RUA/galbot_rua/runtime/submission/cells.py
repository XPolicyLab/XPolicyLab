"""Launch the per-episode Python worker with only the public RGB robot gateway."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import os
import shutil
import site
import socket
import stat
import subprocess
import sys
import sysconfig
import threading

import galbot_rua.runtime as galbot_runtime
from .robot_gateway import _recv, _send, serve

TOOLS = frozenset({"view_env_state", "move_pose", "move_both_pose", "preview_pose", "grip", "home", "locate", "back_project", "segment"})
ARTIFACTS = frozenset(name + ".png" for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"))
RUNTIME_FILES = (
    "__init__", "_backend", "_robot", "arms", "robodojo", "robodojo_xpl_rgb",
    "robots", "runner", "sandbox",
)


def _resolve_bwrap(bwrap: Path | None = None) -> Path:
    if bwrap is not None and bwrap.is_file():
        return bwrap
    env_bwrap = os.environ.get("GALBOT_BWRAP_BIN")
    if env_bwrap and Path(env_bwrap).is_file():
        return Path(env_bwrap)
    found = shutil.which("bwrap")
    if found:
        return Path(found)
    raise FileNotFoundError("bubblewrap (bwrap) binary not found; install bubblewrap or set GALBOT_BWRAP_BIN")


def _detect_site_packages() -> Path | None:
    env_site = os.environ.get("GALBOT_WORKER_SITE_PACKAGES")
    if env_site and Path(env_site).is_dir():
        return Path(env_site).resolve()
    candidates: list[Path] = []
    purelib = sysconfig.get_path("purelib")
    if purelib:
        candidates.append(Path(purelib))
    try:
        for p in site.getsitepackages():
            candidates.append(Path(p))
    except Exception:
        pass
    for cand in candidates:
        if cand.is_dir() and (cand / "numpy").exists():
            return cand.resolve()
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    return None


def sandbox_command(bwrap: Path | None, root: Path) -> list[str]:
    bwrap_bin = _resolve_bwrap(bwrap)
    root_resolved = root.resolve()
    if root.is_symlink() or root_resolved != root:
        raise ValueError("Python runtime directory must not be a symlink")
    mode = root.stat()
    if mode.st_uid != os.geteuid() or stat.S_IMODE(mode.st_mode) != 0o700:
        raise ValueError("Python runtime directory must be private (mode 0700)")
    for name in ("workspace", "runtime", "scratch"):
        (root / name).mkdir(mode=0o700, exist_ok=True)
    pkg_top = root / "runtime" / "galbot_rua"
    pkg_top.mkdir(mode=0o700, exist_ok=True)
    (pkg_top / "__init__.py").write_text("", encoding="utf-8")
    capsule = pkg_top / "runtime"
    capsule.mkdir(mode=0o700, exist_ok=True)
    pristine = Path(galbot_runtime.__file__).parent
    for name in RUNTIME_FILES:
        src = pristine / (name + ".py")
        if src.exists():
            shutil.copyfile(src, capsule / (name + ".py"))
    for name in ("cell_worker.py", "robot_gateway.py"):
        shutil.copyfile(Path(__file__).with_name(name), root / "runtime" / name)

    # Read-only mount host scientific site-packages (numpy, PIL, cv2, scipy) when present.
    site_binds: list[str] = []
    pythonpath_parts = ["/opt/worker-runtime"]
    site_dir = _detect_site_packages()
    if site_dir is not None:
        site_binds = ["--ro-bind", str(site_dir), "/opt/worker-site"]
        pythonpath_parts.append("/opt/worker-site")

    python_bin = str(Path(os.environ.get("GALBOT_WORKER_PYTHON") or sys.executable).resolve())
    py_prefix = Path(python_bin).parent.parent
    extra_binds: list[str] = []
    if not str(py_prefix).startswith("/usr"):
        extra_binds = ["--ro-bind", str(py_prefix), str(py_prefix)]

    ld_parts = ["/usr/local/lib"]
    if (py_prefix / "lib").is_dir():
        ld_parts.insert(0, str(py_prefix / "lib"))

    lib_binds: list[str] = [
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib",
    ]
    if Path("/usr/lib64").exists():
        lib_binds.extend(["--symlink", "usr/lib64", "/lib64"])
    elif Path("/lib64").is_dir():
        lib_binds.extend(["--ro-bind", "/lib64", "/lib64"])

    return [
        str(bwrap_bin), "--unshare-user", "--unshare-pid", "--unshare-net", "--unshare-ipc",
        "--unshare-uts", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
        *lib_binds,
        "--dir", "/proc", "--dev", "/dev", "--dir", "/opt", "--dir", "/workspace",
        "--bind", str(root / "workspace"), "/workspace",
        "--bind", str(root / "scratch"), "/tmp",
        "--ro-bind", str(root / "runtime"), "/opt/worker-runtime",
        *extra_binds,
        *site_binds,
        "--chdir", "/workspace", "--clearenv",
        "--setenv", "HOME", "/workspace", "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PATH", f"{py_prefix / 'bin'}:/usr/bin:/bin",
        "--setenv", "PYTHONPATH", ":".join(pythonpath_parts),
        "--setenv", "LD_LIBRARY_PATH", ":".join(ld_parts),
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "PYTHONNOUSERSITE", "1",
        *(["--setenv", "GALBOT_CELL_TIMEOUT_S", os.environ["GALBOT_CELL_TIMEOUT_S"]]
          if "GALBOT_CELL_TIMEOUT_S" in os.environ else []),
        "--", str(python_bin), "/opt/worker-runtime/cell_worker.py",
    ]


class Cells:
    def __init__(self, connection):
        self.connection = connection

    def call(self, name, arguments):
        _send(self.connection, {"name": name, "arguments": arguments})
        return _recv(self.connection)


@contextmanager
def launch_cells(root: Path, backend, stderr: Path, bwrap: Path | None = None):
    cmd = sandbox_command(bwrap, root)
    control, child_control = socket.socketpair()
    rpc, child_rpc = socket.socketpair()
    with control, child_control, rpc, child_rpc, stderr.open("xb") as log:
        fds = (child_control.fileno(), child_rpc.fileno())
        process = subprocess.Popen(
            cmd + list(map(str, fds)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log,
            pass_fds=fds,
        )

        def gateway():
            with rpc:
                serve(rpc, backend, tools=TOOLS, artifacts=ARTIFACTS)

        thread = threading.Thread(target=gateway, name="galbot-rgb-gateway", daemon=True)
        child_control.close()
        child_rpc.close()
        thread.start()
        try:
            yield Cells(control)
        finally:
            control.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            thread.join(timeout=5)
