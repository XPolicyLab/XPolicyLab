# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/harness/sandbox.py.
# Changes: Docker and bubblewrap are unavailable on our hosts (no Docker daemon; AppArmor forbids mounts), so the
# kernel is a persistent subprocess: no network (a user + network namespace via `unshare -rn` when the kernel
# allows it), resource limits (address space, file size, open files, CPU threads), a private work directory as
# its cwd, an environment without proxy variables or credentials, and a Python audit hook that refuses files
# outside the workspace and the interpreter, subprocesses and sockets. OpenCV opens files without Python's open,
# so its image functions are given the same file rule and its file parsers and video classes are taken away (the
# workspace calculates on arrays). This keeps the model's code to its own folder in ordinary use; it is not a
# mount namespace, and every line the model runs is recorded. Paths shown to the planner are relative to
# the work directory. Execution, recovery and rendering are Q0's. A call's time limit grows by `allowance_s`, the
# time the planner process spent serving the call's robot requests (motion executed from code is not calculation).
"""Persistent offline Python workspace for the planner's run_python tool."""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

MAX_VIEW_IMAGE_EDGE_PX = 1000
EXECUTION_LIMIT_S = 45.0

KERNEL = r'''import contextlib, ctypes, io, json, os, sys, traceback, resource, importlib.metadata
memory_limit = int(os.environ.get("INNERLOOP_PYTHON_MEMORY_MIB", "8192"))*1024**2
resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
resource.setrlimit(resource.RLIMIT_FSIZE, (64*1024**2, 64*1024**2))
resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
import numpy, scipy, scipy.optimize, scipy.spatial.transform
from PIL import Image
try:
    import cv2
    cv2.setNumThreads(1)
except Exception:
    cv2 = None
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot
except Exception:
    matplotlib = None
runtime = {"python": sys.version.split()[0], "memory_limit_mib": memory_limit//1024**2,
           "network": os.environ.get("INNERLOOP_SANDBOX_NETWORK", "unknown")}
for package in ("numpy", "scipy", "Pillow", "matplotlib", "opencv-python", "opencv-python-headless"):
    try: runtime[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError: runtime[package] = None
WORK = os.path.realpath(os.getcwd())
ALLOWED = [WORK] + sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}) + [
    "/usr", "/lib", "/lib64", "/etc", "/dev/null", "/dev/urandom", "/proc/self", "/proc/%d" % os.getpid(),
    "/proc/cpuinfo", "/sys/devices/system/cpu", "/sys/fs/cgroup"]
MODIFYING = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.symlink", "os.link",
             "os.truncate", "os.utime", "shutil.rmtree", "shutil.copyfile", "shutil.copytree", "shutil.move")
BLOCKED_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
                  "pty.spawn", "socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo", "ctypes.dlopen",
                  "urllib.Request", "os.kill", "os.chdir")
def _inside(path, roots):
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)
def _audit(event, args):
    if event == "open":
        path = args[0]
        if isinstance(path, int) or path is None:
            return
        real = os.path.realpath(os.fsdecode(path))
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = any(c in mode for c in "wax+") or (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND))
        if writing and not _inside(real, [WORK]):
            raise PermissionError("workspace: writes stay inside the work directory: " + real)
        if not _inside(real, ALLOWED):
            raise PermissionError("workspace: only the work directory and the interpreter are readable: " + real)
    elif event in ("os.listdir", "os.scandir"):
        path = args[0] if args else "."
        if isinstance(path, int):
            return
        real = os.path.realpath(os.fsdecode(path if path is not None else "."))
        if not _inside(real, ALLOWED):
            raise PermissionError("workspace: only the work directory is listable: " + real)
    elif event in MODIFYING:
        for value in args:
            if isinstance(value, (str, bytes, os.PathLike)):
                real = os.path.realpath(os.fsdecode(value))
                if not _inside(real, [WORK]):
                    raise PermissionError("workspace: changes stay inside the work directory: " + real)
    elif event.startswith(BLOCKED_EVENTS):
        raise PermissionError("workspace: " + event + " is not available (offline calculation only)")
def _guard_cv2():
    # OpenCV reads and writes files in C, which Python's audit hook never sees: its image functions get the same
    # rule as open(), and what parses or streams files by name is refused.
    def _checked(path, writing):
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        real = os.path.realpath(os.fsdecode(path))
        if writing and not _inside(real, [WORK]):
            raise PermissionError("workspace: writes stay inside the work directory: " + real)
        if not _inside(real, ALLOWED):
            raise PermissionError("workspace: only the work directory and the interpreter are readable: " + real)
    def _wrap(name, writing):
        original = getattr(cv2, name, None)
        if original is None:
            return
        def guarded(filename, *args, **kwargs):
            _checked(filename, writing)
            return original(filename, *args, **kwargs)
        guarded.__name__ = name
        guarded.__doc__ = getattr(original, "__doc__", None)
        setattr(cv2, name, guarded)
    def _refuse(name):
        if not hasattr(cv2, name):
            return
        def refused(*args, **kwargs):
            raise PermissionError("workspace: cv2." + name + " is not available (it opens files by name)")
        refused.__name__ = name
        setattr(cv2, name, refused)
    for name in ("imread", "imreadmulti", "imreadanimation", "imcount", "haveImageReader"):
        _wrap(name, False)
    for name in ("imwrite", "imwritemulti", "imwriteanimation", "haveImageWriter"):
        _wrap(name, True)
    for name in ("FileStorage", "VideoCapture", "VideoWriter", "CascadeClassifier"):
        _refuse(name)
if cv2 is not None:
    _guard_cv2()
# Leave room to report an allocation failure without losing the control reply.
emergency_reserve = bytearray(256*1024)
ns = {"__name__": "__main__"}
control_in = os.fdopen(os.dup(0), "r")
control_out = os.fdopen(os.dup(1), "w", buffering=1)
diagnostic_fd = os.dup(2)
null = open(os.devnull, "r+")
os.dup2(null.fileno(), 0)
os.dup2(diagnostic_fd, 1)
flush_native = ctypes.CDLL(None).fflush
flush_native.argtypes = [ctypes.c_void_p]
flush_native.restype = ctypes.c_int
def memory_status():
    try:
        with open("/proc/self/status") as f:
            return {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f) if k in ("VmSize", "VmRSS", "VmPeak")}
    except (OSError, ValueError): return {}
sys.addaudithook(_audit)
control_out.write(json.dumps({"kernel_ready": True, "runtime": runtime})+"\n")
control_out.flush()
for line in control_in:
    request = json.loads(line)
    rc = 0
    error = {}
    before = memory_status()
    with open(request["output"], "w", buffering=1) as out:
        os.dup2(out.fileno(), 1)
        os.dup2(out.fileno(), 2)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            sys.stdin = io.StringIO("")
            try:
                exec(compile(open(request["script"]).read(), request["script"], "exec"), ns)
            except BaseException as exc:
                if isinstance(exc, MemoryError): emergency_reserve = None
                error = {"error_type": type(exc).__name__, "error": str(exc)[:500], "memory_error": isinstance(exc, MemoryError)}
                traceback.print_exc(); rc = 1
            finally:
                flush_native(None)
                out.flush()
                sys.stdin = io.StringIO("")
                os.dup2(diagnostic_fd, 1)
                os.dup2(diagnostic_fd, 2)
    control_out.write(json.dumps({"request_id": request["request_id"], "returncode": rc, "memory_before_kib": before,
                                  "memory_after_kib": memory_status(), "runtime": runtime, **error})+"\n")
    control_out.flush()
'''


def network_isolation_available() -> bool:
    """True when this host lets an unprivileged process enter a fresh user + network namespace."""
    if not shutil.which("unshare"):
        return False
    try:
        return subprocess.run(["unshare", "--user", "--map-root-user", "--net", "true"], capture_output=True,
                              timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class Sandbox:
    def __init__(self, work, python, memory_limit_mib=8192, isolate_network=None):
        self.work = Path(work).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.observations = self.work / "observations"
        self.observations.mkdir(exist_ok=True)
        self.python = str(python or sys.executable)
        if type(memory_limit_mib) is not int or not 512 <= memory_limit_mib <= 65536:
            raise ValueError("Python memory_limit_mib must be an integer between 512 and 65536")
        self.memory_limit_mib = memory_limit_mib
        self.isolate_network = network_isolation_available() if isolate_network is None else bool(isolate_network)
        self.child = None
        self.index = 0
        self._control_buffer = b""
        self.generation = 0
        self.bootstrap_code = None
        self.observation_id = None
        self.workspace_ready = False
        self.last_result = {}
        self.runtime = {}
        self.stderr = None
        #: Seconds added to the running call's time limit (see the header); reset at every call.
        self.allowance_s = 0.0

    def start(self, deadline=None):
        (self.work / "_kernel.py").write_text(KERNEL)
        env = {"PYTHONPATH": str(self.work), "PATH": "/usr/bin:/bin", "HOME": str(self.work),
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
               "OPENCV_FOR_THREADS_NUM": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
               "MPLCONFIGDIR": str(self.work / ".matplotlib"), "MPLBACKEND": "Agg", "LANG": "C.UTF-8",
               "INNERLOOP_PYTHON_MEMORY_MIB": str(self.memory_limit_mib),
               "INNERLOOP_SANDBOX_NETWORK": "none (user+net namespace)" if self.isolate_network else "host"}
        # The script's directory (the work directory) is sys.path[0]: obs and geom import from there.
        command = [self.python, "-u", "-s", str(self.work / "_kernel.py")]
        if self.isolate_network:
            command = ["unshare", "--user", "--map-root-user", "--net", "--"] + command
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("Observation deadline before Python workspace startup")
        self.stderr = (self.work / "_kernel.stderr").open("a")
        self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                                      bufsize=0, env=env, cwd=str(self.work), start_new_session=True)
        self._control_buffer = b""
        self.generation += 1
        self.workspace_ready = False
        started = time.monotonic()
        timeout = min(120.0, max(0.0, deadline - time.time())) if deadline is not None else 120.0
        try:
            ready = self._receive(timeout)
            if not isinstance(ready, dict) or ready.get("kernel_ready") is not True:
                raise ValueError("Invalid Python kernel startup handshake")
            self.runtime = ready["runtime"]
            (self.work / "startup.json").write_text(json.dumps({"generation": self.generation,
                                                                 "seconds": time.monotonic() - started,
                                                                 "execution_limit_seconds": EXECUTION_LIMIT_S,
                                                                 "runtime": self.runtime}, indent=2))
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.child:
            try:
                os.killpg(self.child.pid, 9)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            for stream in (self.child.stdin, self.child.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
            if self.stderr:
                self.stderr.close()
            self.child = None
        self._control_buffer = b""
        self.workspace_ready = False

    def _exchange(self, request, timeout, hard_deadline=None):
        self.child.stdin.write((json.dumps(request) + "\n").encode())
        self.child.stdin.flush()
        result = self._receive(timeout, hard_deadline)
        if (not isinstance(result, dict) or result.get("request_id") != request["request_id"]
                or type(result.get("returncode")) is not int or result["returncode"] not in (0, 1)):
            raise ValueError("invalid or mismatched Python control response")
        return result

    def _receive(self, timeout, hard_deadline=None):
        """The kernel's next control line. With ``hard_deadline`` (wall clock) the limit is ``timeout`` plus the
        call's allowance, re-read while waiting, and never beyond that deadline."""
        started = time.monotonic()
        while b"\n" not in self._control_buffer:
            limit = started + timeout + (self.allowance_s if hard_deadline is not None else 0.0)
            remaining = limit - time.monotonic()
            if hard_deadline is not None:
                remaining = min(remaining, hard_deadline - time.time())
            if remaining <= 0:
                raise TimeoutError("Python calculation exceeded its time limit")
            if not select.select([self.child.stdout], [], [], min(remaining, 0.25 if hard_deadline is not None else remaining))[0]:
                continue
            chunk = os.read(self.child.stdout.fileno(), 4096)
            if not chunk:
                raise RuntimeError("Python kernel exited before returning a result")
            self._control_buffer += chunk
            if len(self._control_buffer) > 16384:
                raise ValueError("oversized Python control response")
        line, self._control_buffer = self._control_buffer.split(b"\n", 1)
        return json.loads(line)

    def _execute_once(self, code, log, deadline):
        if not isinstance(code, str) or len(code) > 100000:
            raise ValueError("Python code too long")
        if time.time() >= deadline:
            raise TimeoutError("observation deadline")
        if self.child is None or self.child.poll() is not None:
            self.close()
            self.start(deadline)
        self.index += 1
        name = f"_python_{self.index:05d}"
        script, output = self.work / (name + ".py"), self.work / (name + ".out")
        script.write_text(code)
        timeout = min(EXECUTION_LIMIT_S, max(0, deadline - time.time()))
        request = {"request_id": uuid.uuid4().hex, "script": str(script), "output": str(output)}
        started = time.monotonic()
        self.allowance_s = 0.0
        try:
            result = self._exchange(request, timeout, hard_deadline=deadline)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            self.close()
            result = {"returncode": 124 if isinstance(exc, TimeoutError) else 1, "kernel_reset": True, "error": str(exc),
                      "request_id": request["request_id"]}
        result["seconds"] = round(time.monotonic() - started, 3)
        if result.get("memory_error"):
            self.close()
            result["kernel_reset"] = True
        text = output.read_text(errors="replace") if output.exists() else ""
        log = Path(log)
        log.mkdir(parents=True, exist_ok=True)
        (log / "code.py").write_text(code)
        (log / "output.txt").write_text(text)
        self.runtime = result.pop("runtime", None) or self.runtime
        result.update(kernel_generation=self.generation, observation_id=self.observation_id, output_path=output.name,
                      code_executed=True)
        self.last_result = result
        (log / "meta.json").write_text(json.dumps(result))
        if self.runtime:
            (self.work / "python_environment.json").write_text(json.dumps(self.runtime, indent=2))
        return self._render(result, text, code, output.name)

    def _render(self, result, text, code, output_name):
        limit = 6000
        excerpt = text if len(text) <= limit else text[:1500] + "\n[output truncated; full text: " + output_name + "]\n" + text[-4500:]
        if "SyntaxError" in text and "\\n" in code:
            excerpt += "\nUse actual newlines in the code string. Resend corrected Python, not escaped source."
        if result.get("kernel_reset") or result.get("variables_lost"):
            excerpt += "\nPython kernel reset. Previous calculated variables were lost; saved files remain."
            if result.get("observation_restored"):
                excerpt += " obs and geom are already configured for the current observation. Recompute missing variables; the failed code was not rerun."
            elif self.bootstrap_code:
                excerpt += " Workspace recovery did not complete; inspect the reported recovery error before using observations."
        visible = {k: v for k, v in result.items() if k not in ("memory_before_kib", "memory_after_kib", "request_id")}
        return json.dumps(visible) + "\n" + excerpt

    def configure(self, code, log, deadline, observation_id):
        """Restore trusted bookkeeping once after a failed kernel; never replay user code."""
        self.bootstrap_code = code
        self.observation_id = observation_id
        before = self.generation
        result = self._execute_once(code, log, deadline)
        failed = dict(self.last_result)
        if failed.get("returncode") != 0 and (failed.get("kernel_reset") or failed.get("memory_error")):
            self.close()
            result = self._execute_once(code, Path(log) / "recovery", deadline)
        self.workspace_ready = self.last_result.get("returncode") == 0
        self.last_result["variables_lost"] = before > 0 and self.generation != before
        self.last_result["observation_restored"] = self.workspace_ready
        return result

    def _restore_workspace(self, log, deadline):
        result = self._execute_once(self.bootstrap_code, log, deadline)
        self.workspace_ready = self.last_result.get("returncode") == 0
        return self.workspace_ready, result

    def execute(self, code, log, deadline):
        if not isinstance(code, str) or len(code) > 100000:
            raise ValueError("Python code too long")
        before = self.generation
        if self.bootstrap_code and (self.child is None or self.child.poll() is not None or not self.workspace_ready):
            ok, restored = self._restore_workspace(Path(log) / "restore_before", deadline)
            if not ok:
                self.last_result.update(code_executed=False, observation_restored=False)
                Path(log).mkdir(parents=True, exist_ok=True)
                (Path(log) / "code.py").write_text(code)
                (Path(log) / "output.txt").write_text("Requested code was not executed: observation restoration failed.\n" + restored)
                (Path(log) / "meta.json").write_text(json.dumps(self.last_result))
                return json.dumps(self.last_result) + "\nRequested code was not executed: observation restoration failed.\n" + restored
        self._execute_once(code, log, deadline)
        original = dict(self.last_result)
        if original.get("kernel_reset") and self.bootstrap_code and time.time() < deadline:
            try:
                ok, _ = self._restore_workspace(Path(log) / "restore_after", deadline)
                original["observation_restored"] = ok
                if not ok:
                    original["recovery_error"] = self.last_result.get("error", "observation restoration failed")
            except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
                original.update(observation_restored=False, recovery_error=str(exc))
        original.update(kernel_generation=self.generation, variables_lost=before > 0 and self.generation != before,
                        namespace_preserved=not original.get("kernel_reset") and self.generation == before)
        if self.workspace_ready:
            original["observation_restored"] = True
        self.last_result = original
        (Path(log) / "meta.json").write_text(json.dumps(original))
        text = (Path(log) / "output.txt").read_text()
        return self._render(original, text, code, Path(original["output_path"]).name)

    def resolve(self, value) -> Path:
        """A path the planner names (relative to the work directory, or absolute inside it)."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("path must be a non-empty string")
        text = value.strip()
        if text.startswith("/work/"):
            text = text[len("/work/"):]
        p = (self.work / text).resolve() if not os.path.isabs(text) else Path(text).resolve()
        if not p.is_relative_to(self.work):
            raise ValueError("path outside the workspace")
        return p

    def image_path(self, value) -> Path:
        p = self.resolve(value)
        if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            raise ValueError(f"no PNG/JPEG image at {value}")
        if p.stat().st_size > 8_000_000:
            raise ValueError("image exceeds 8 MB")
        from PIL import Image

        with Image.open(p) as image:
            width, height = image.size
        if max(width, height) > MAX_VIEW_IMAGE_EDGE_PX:
            raise ValueError(f"image is {width}x{height} px; tool images allow a longest edge of {MAX_VIEW_IMAGE_EDGE_PX} px. "
                             "Save a smaller crop with run_python, then view it.")
        return p
