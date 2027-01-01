"""The SAM3 service the policy uses: started and kept by the policy package itself, or one already running.

The mode follows ``sam3_url``:

* ``""`` (managed): PolicyHost starts ``services/sam3_server.py`` on a free port of 127.0.0.1 when the policy server starts and
  waits until /health answers; a failed start raises, so the policy server never comes up.  Each episode's ``ensure()`` restarts
  it once when it has died or stopped answering.
* a URL (external): that service is used as it is, never started or stopped; ``ensure()`` waits for its /health.
* ``"none"``: no perception (offline tests).

With EVAL_ENV_TYPE=debug nothing is started.

The child gets a scrubbed environment (no API key, token, secret or proxy variable: it starts before the episode reads and removes
the key), its own session, PR_SET_PDEATHSIG and ``--watch-pid`` (it ends when the policy process is gone, also through wrappers that
do not exec) and an atexit stop.  PR_SET_PDEATHSIG fires when the *thread* that forked exits, so every start, also a restart from an
episode thread, runs on one long-lived keeper thread.
"""

from __future__ import annotations

import atexit
import ctypes
import functools
import json
import os
import queue
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable

PORT_TRIES = 4  #: the first start and at most three more on other ports (exit code 3: cannot listen)
STOP_GRACE_S = 20.0  #: SIGTERM to the service's process group, SIGKILL after this
HEALTH_TIMEOUT_S = 5.0
LOG_TAIL = 20
CANNOT_LISTEN, NO_CHECKPOINT = 3, 2  #: sam3_server.py's exit codes
_PROXIES = ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "no_proxy")
_PR_SET_PDEATHSIG = 1

_current: "Sam3Service | None" = None


def current() -> "Sam3Service | None":
    """The SAM3 service registered by PolicyHost through install(), or None."""
    return _current


def install(service: "Sam3Service | None") -> None:
    global _current
    _current = service


class Sam3Error(RuntimeError):
    """The service could not be started or reached."""


def mode_of(url: str, debug: bool = False) -> str:
    url = (url or "").strip()
    if debug:
        return "off"
    if not url:
        return "managed"
    if url.lower() == "none":
        return "none"
    return "external"


def child_environment(base: dict[str, str], key_env: str = "", gpu: str = "") -> dict[str, str]:
    """``base`` without the API key, any *_API_KEY, *TOKEN* or *SECRET* variable and the proxies; offline Hugging Face."""
    secret = {key_env.upper()} if key_env else set()
    env = {}
    for name, value in base.items():
        upper = name.upper()
        if upper in secret or upper.endswith("API_KEY") or "TOKEN" in upper or "SECRET" in upper or name.lower() in _PROXIES:
            continue
        env[name] = value
    env.update(HF_HUB_OFFLINE="1", MALLOC_ARENA_MAX="4", PYTHONUNBUFFERED="1")
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def health(url: str, timeout_s: float = HEALTH_TIMEOUT_S) -> dict | None:
    """The service's /health answer when it is ok, else None (never through a proxy)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url.rstrip("/") + "/health", timeout=timeout_s) as response:
            answer = json.loads(response.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 - not answering, refused, 503, bad body: not healthy
        return None
    return answer if isinstance(answer, dict) and answer.get("ok") else None


def _tail(path: Path, lines: int = LOG_TAIL) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return "".join(deque(handle, lines)).rstrip()
    except OSError as exc:
        return f"(no log: {exc})"


class _Keeper:
    """One long-lived thread that does every spawn (PR_SET_PDEATHSIG is tied to the forking thread)."""

    def __init__(self):
        thread = threading.Thread(target=self._serve, name="raasc-sam3-keeper", daemon=True)
        self._jobs, self.thread = queue.Queue(), thread
        thread.start()

    def _serve(self) -> None:
        while True:
            job, done = self._jobs.get()
            try:
                done.set_result(job())
            except BaseException as exc:  # noqa: BLE001 - handed to the caller
                done.set_exception(exc)

    def run(self, job: Callable[[], Any]) -> Any:
        if threading.current_thread() is self.thread:
            return job()
        done: Future = Future()
        self._jobs.put((job, done))
        return done.result()


_keeper: _Keeper | None = None
_keeper_lock = threading.Lock()


def keeper() -> _Keeper:
    global _keeper
    with _keeper_lock:
        if _keeper is None:
            _keeper = _Keeper()
        return _keeper


def _libc_prctl():
    try:
        return ctypes.CDLL(None, use_errno=True).prctl  # looked up here: no dlopen after fork
    except (OSError, AttributeError):
        return None


def _locked(method):
    """The method, run holding the service's lock (re-entrant: ensure() holds it already when it restarts the service)."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return run


class Sam3Service:
    def __init__(self, url: str, log_dir: Path, *, debug: bool = False, python: str = "", server: Path | None = None,
                 checkpoint: str = "", gpu: str = "", start_s: float = 600.0, args: str = "", key_env: str = "OPENAI_API_KEY",
                 say: Callable[[str], None] | None = None):
        self.mode = mode_of(url, debug)
        self.external_url = (url or "").strip().rstrip("/") if self.mode == "external" else ""
        self.log_dir = Path(log_dir)
        self.python = python or sys.executable
        self.server = Path(server) if server else Path(__file__).resolve().parents[2] / "services" / "sam3_server.py"
        self.checkpoint, self.gpu, self.start_s = checkpoint, str(gpu or ""), float(start_s)
        self.args, self.key_env = shlex.split(args or ""), key_env
        self.say = say or (lambda text: print(f"[GigaBrain-Harness] {text}", flush=True))
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.log_path: Path | None = None
        self.starts = 0
        self.start_seconds: float | None = None
        self._lock = threading.RLock()
        self._exit_hook = False

    @classmethod
    def from_settings(cls, settings, log_dir: Path, *, debug: bool = False, policy_dir: Path | None = None,
                      say: Callable[[str], None] | None = None) -> "Sam3Service":
        policy_dir = Path(policy_dir) if policy_dir else Path(__file__).resolve().parents[2]
        checkpoint = settings.sam3_checkpoint or str(policy_dir / "checkpoints" / "sam3.pt")
        return cls(settings.sam3_url, log_dir, debug=debug, python=settings.sam3_python, server=policy_dir / "services" / "sam3_server.py",
                   checkpoint=checkpoint, gpu=settings.sam3_gpu, start_s=settings.sam3_start_s, args=settings.sam3_args,
                   key_env=settings.api_key_env, say=say)

    # -- what the episode uses -----------------------------------------------------------------------
    @property
    def url(self) -> str | None:
        if self.mode == "external":
            return self.external_url
        if self.mode == "managed" and self.port:
            return f"http://127.0.0.1:{self.port}"
        return None

    @property
    def pid(self) -> int | None:
        proc = self.proc
        return None if proc is None else proc.pid

    def alive(self) -> bool:
        proc = self.proc
        return False if proc is None else proc.poll() is None

    def event(self) -> dict[str, Any]:
        facts = dict(kind="sam3_service", mode=self.mode, url=self.url, pid=self.pid, port=self.port)
        facts.update(gpu=self.gpu or os.environ.get("CUDA_VISIBLE_DEVICES"), starts=self.starts, start_seconds=self.start_seconds,
                     log=str(self.log_path) if self.log_path else None)
        return facts

    # -- start, check, stop -------------------------------------------------------------------------
    def start(self) -> None:
        """Managed: start the service and block until /health answers (raises Sam3Error otherwise).  Other modes: nothing."""
        if self.mode == "managed":
            self._start()  # under the lock

    def ensure(self) -> dict[str, Any]:
        """Before an episode: the service answers, or Sam3Error.  Managed and dead or not answering: one restart."""
        with self._lock:
            if self.mode == "external":
                began = time.monotonic()
                if not self._wait_external():
                    raise Sam3Error(f"no healthy /health answer from the SAM3 service at {self.external_url} in {self.start_s:g}s")
                self.start_seconds = round(time.monotonic() - began, 1)
            elif self.mode == "managed" and not (self.alive() and self._answers()):
                why = "not running" if not self.alive() else "not answering /health"
                self.say(f"SAM3 service {why} (pid {self.pid}, port {self.port}): restarting it")
                self.stop()
                self._start()
            return self.event()

    def stop(self) -> None:
        """TERM the service's process group, KILL after STOP_GRACE_S; managed only."""
        with self._lock:
            proc, self.proc = self.proc, None
            if proc is None:
                return
            _stop_group(proc, STOP_GRACE_S)

    # -- inside --------------------------------------------------------------------------------------
    def _answers(self, tries: int = 3) -> bool:
        for attempt in range(tries):
            if health(self.url, HEALTH_TIMEOUT_S) is not None:
                return True
            if not self.alive():
                return False
            if attempt + 1 < tries:
                time.sleep(2.0)
        return False

    def _wait_external(self) -> bool:
        deadline = time.monotonic() + self.start_s
        while True:
            if health(self.external_url) is not None:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(1.0)

    @_locked
    def _start(self) -> None:
        if not Path(self.server).is_file():
            raise Sam3Error(f"no SAM3 server file at {self.server}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if not self._exit_hook:
            atexit.register(self.stop)
            self._exit_hook = True
        began = time.monotonic()
        deadline = began + self.start_s
        for attempt in range(PORT_TRIES):
            port = free_port()
            proc, log_path = keeper().run(lambda: self._spawn(port))
            self.proc, self.port, self.log_path = proc, port, log_path
            self.say(f"SAM3 service starting: pid {proc.pid}, port {port}, log {log_path}")
            code = self._wait_healthy(proc, deadline)
            if code is None:
                self.starts += 1
                self.start_seconds = round(time.monotonic() - began, 1)
                self.say(f"SAM3 service ready after {self.start_seconds:g}s: pid {proc.pid}, {self.url}")
                return
            self.proc = None
            if code == CANNOT_LISTEN and attempt + 1 < PORT_TRIES:
                self.say(f"SAM3 service could not listen on port {port}: trying another")
                continue
            if code == "timeout":
                _stop_group(proc, STOP_GRACE_S)
                raise Sam3Error(f"no healthy /health answer from the SAM3 service in {self.start_s:g}s (pid {proc.pid}, port {port}); "
                                f"last lines of {log_path}:\n{_tail(log_path)}")
            _stop_group(proc, 2.0)  # what the server left in its group
            what = {NO_CHECKPOINT: f"checkpoint missing ({self.checkpoint})", CANNOT_LISTEN: f"could not listen ({PORT_TRIES} ports tried)"}
            raise Sam3Error(f"the SAM3 service exited with code {code}: {what.get(code, 'it failed')}; last lines of {log_path}:\n"
                            f"{_tail(log_path)}")

    def _command(self, port: int) -> list[str]:
        command = [self.python, str(self.server), "--port", str(port), "--pid-file", str(self.log_dir / "sam3.pid"),
                   "--watch-pid", str(os.getpid())]
        if self.checkpoint:
            command += ["--checkpoint", str(self.checkpoint)]
        return command + list(self.args)

    def _spawn(self, port: int) -> tuple[subprocess.Popen, Path]:
        """On the keeper thread."""
        log_path = self.log_dir / f"sam3-{port}.log"
        parent, prctl = os.getpid(), _libc_prctl()

        def child() -> None:
            if prctl is not None:
                prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
            if os.getppid() != parent:  # the parent died before the line above
                os._exit(1)

        with open(log_path, "ab") as log:
            proc = subprocess.Popen(self._command(port), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    env=child_environment(dict(os.environ), self.key_env, self.gpu), cwd=str(self.log_dir),
                                    start_new_session=True, preexec_fn=child, close_fds=True)
        return proc, log_path

    def _wait_healthy(self, proc: subprocess.Popen, deadline: float):
        """None when healthy, the exit code when it ended, "timeout" past the deadline."""
        url = f"http://127.0.0.1:{self.port}"
        while True:
            code = proc.poll()
            if code is not None:
                return code
            if health(url, min(HEALTH_TIMEOUT_S, max(0.5, deadline - time.monotonic()))) is not None:
                return None
            if time.monotonic() >= deadline:
                code = proc.poll()
                return code if code is not None else "timeout"
            time.sleep(1.0)


def _stop_group(proc: subprocess.Popen, grace_s: float) -> None:
    """SIGTERM to the process group (the child leads its own session), SIGKILL after grace_s; reaps the child."""
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        ended = time.monotonic() + wait_s
        while time.monotonic() < ended:
            if proc.poll() is not None and not _group_alive(proc.pid):
                return
            time.sleep(0.1)
    try:
        proc.wait(1.0)
    except subprocess.TimeoutExpired:
        pass


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
