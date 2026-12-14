# SPDX-License-Identifier: Apache-2.0
"""Direct Riemann-RUA sandboxed Python runtime kernel.

Supervision, restricted RPC, watchdogs and cell semantics retain their source
attribution; there is one Kernel implementation and no external engine or subclass layer.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import io
import linecache
import os
import resource
import signal
import sys
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

from riemann_rua.core.runtime import wire
from riemann_rua.core.runtime.sandbox import cell_builtins, landlock, seccomp_lockdown

OUTPUT_CAP = 200_000
#: Address space of the worker (numpy arrays included).
MEMORY_CAP = 24 << 30


class CellTimeout(BaseException):
    """CPU time of one cell exhausted."""


class EpisodeStopped(BaseException):
    """The host ended the cell (the episode is over)."""


class _Capture(io.TextIOBase):
    def __init__(self):
        self.parts: list[str] = []
        self.size = 0
        self.dropped = 0

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        if self.size < OUTPUT_CAP:
            self.parts.append(s[: OUTPUT_CAP - self.size])
            self.dropped += max(0, len(s) - (OUTPUT_CAP - self.size))
        else:
            self.dropped += len(s)
        self.size += len(s)
        return len(s)

    def text(self) -> str:
        out = "".join(self.parts)
        if self.dropped:
            out += f"\n[... {self.dropped} more characters of output dropped]"
        return out


def _help(obj=None):
    if obj is None:
        print("help(obj): signature and description of a function or object, e.g. help(robot.goto)")
        return
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = None
    if sig is None and not isinstance(obj, type):
        # an object: its public methods, one line each
        print(f"{type(obj).__name__}:")
        for name in dir(type(obj)):
            if name.startswith("_"):
                continue
            member = getattr(type(obj), name)
            doc = (inspect.getdoc(member) or "").split("\n")[0]
            try:
                msig = str(inspect.signature(member)).replace("(self, ", "(").replace("(self)", "()")
            except (TypeError, ValueError):
                msig = ""
            print(f"  .{name}{msig}  {doc}")
        return
    name = getattr(obj, "__name__", type(obj).__name__)
    print(f"{name}{sig or ''}")
    doc = inspect.getdoc(obj)
    if doc:
        print(doc)


# Public evidence queries over the runtime's existing restricted RPC channel.
class Memory:
    def __init__(self, call): self._call = call
    def current(self):
        """Current evidence-linked decisions, actual arms and unresolved questions."""
        return self._call("memory.current", (), {})
    def remember(self, key, value, *, kind, status="hypothesis", evidence_refs=(), depends_on=(), spatial=False, objects=()):
        """Record a plan or evidence-supported interpretation, never an official grade.

        kind: goal, identity, assignment, relation, effect, question.
        status: planned, hypothesis, supported, unresolved. Supported needs
        observation/perception event IDs; objects binds affected object keys.
        Geometry is spatial regardless of spatial=False; unrelated objects survive motion.
        """
        return self._call("memory.remember", (key, value), dict(kind=kind, status=status,
            evidence_refs=evidence_refs, depends_on=depends_on, spatial=spatial, objects=objects))
    def intend(self, method, *, arm=None, requires=(), matches=(), relative=False):
        """Check the next motion against facts and equal-value assignment pairs.

        Every actual motion consumes the intent, even when rejected. Observation
        and dry_run do not consume it. relative=True requires goto(None, by=...).
        """
        return self._call("memory.intend", (method,), dict(arm=arm, requires=requires,
            matches=matches, relative=relative))
    def question(self, text):
        """State the specific uncertainty that the next observation should resolve."""
        return self._call("memory.question", (text,), {})
    def recent(self, limit=8):
        """Read recent acknowledged public evidence."""
        return self._call("memory.recent", (limit,), {})
    def world(self):
        """Read public geometry estimates with freshness and source references."""
        return self._call("memory.world", (), {})
    def entity(self, entity_id):
        """Read one observed entity; old poses may be stale."""
        return self._call("memory.entity", (entity_id,), {})
    def read_cell(self, cell_id):
        """Read the full archived code and result of one cell."""
        return self._call("memory.read_cell", (cell_id,), {})
    def read_observation(self, snapshot_id):
        """Read an archived public observation and its source metadata."""
        return self._call("memory.read_observation", (snapshot_id,), {})
    def look(self, snapshot_id, camera_id=None):
        """Redisplay historical images without moving the robot."""
        return self._call("memory.look", (snapshot_id,), {"camera_id":camera_id})
    def note(self, text, evidence_refs=None, conditions=None):
        """Record a hypothesis with evidence references and applicability conditions."""
        return self._call("memory.note", (text,), {"evidence_refs":evidence_refs,"conditions":conditions})
    def notes(self, context=None, limit=20):
        """Read hypotheses applicable to the supplied context."""
        return self._call("memory.notes", (), {"context":context,"limit":limit})
    def events(self, *args, **kwargs):
        """Query acknowledged evidence events."""
        return self._call("memory.events", args, kwargs)
    def tried(self, *args, **kwargs):
        """Read earlier attempts before deciding whether to retry."""
        return self._call("memory.tried", args, kwargs)


class Worker:
    def __init__(self, conn: Connection, workspace: Path, cpu_s: float, note: str = "",
                 proxy: str = "riemann_rua.adapters.robodojo.clean.proxy"):
        self.conn = conn
        self.note = note
        self.workspace = workspace
        self.cpu_s = cpu_s
        self.cell_index = 0
        self.call_id = 0
        import math

        import numpy as np

        from riemann_rua.robot.results import NotFound

        self.proxy = proxy
        from riemann_rua.adapters.robodojo.clean.proxy import Blocked, Dropped, NotExecuted, Robot, RobotError
        robot = Robot(self._rpc) if proxy == "riemann_rua.adapters.robodojo.clean.proxy" else importlib.import_module(proxy).Robot(self._rpc)
        self._exc_classes = {
            "RobotError": RobotError,
            "NotExecuted": NotExecuted,
            "Blocked": Blocked,
            "Dropped": Dropped,
            "NotFound": NotFound,
        }
        self.ns = {"__name__": "__cell__", "__builtins__": cell_builtins(workspace)}
        self.ns["__builtins__"]["help"] = _help
        self.ns.update(
            robot=robot,
            np=np,
            math=math,
            RobotError=RobotError,
            NotExecuted=NotExecuted,
            Blocked=Blocked,
            Dropped=Dropped,
            NotFound=NotFound,
        )

    # -- robot calls -----------------------------------------------------------------------------
    def _rpc(self, name, args, kwargs):
        RobotError = self._exc_classes["RobotError"]
        NotExecuted = self._exc_classes["NotExecuted"]
        Blocked = self._exc_classes["Blocked"]
        Dropped = self._exc_classes["Dropped"]
        NotFound = self._exc_classes["NotFound"]

        # robot calls do not count against the cell's computing time, and a timer signal must not
        # fall between a request and its answer
        remaining, _ = signal.setitimer(signal.ITIMER_PROF, 0)
        self.call_id += 1
        call_id = self.call_id
        try:
            wire.send(self.conn, ("call", call_id, name, args, kwargs))
            while True:
                msg = wire.recv_trusted(self.conn)
                kind = msg[0]
                if kind == "stop":
                    raise EpisodeStopped(msg[1])
                if kind not in ("result", "error") or msg[1] != call_id:
                    continue  # an answer to a call that was interrupted earlier
                if kind == "result":
                    return msg[2]
                _, _, etype, text = msg
                if etype == "NotFound":
                    raise NotFound(text)
                if etype == "NotExecuted":
                    raise NotExecuted(text)
                if etype == "Blocked":
                    raise Blocked(text)
                if etype == "Dropped":
                    raise Dropped(text)
                if etype == "ValueError":
                    raise ValueError(text)
                if etype == "TypeError":
                    raise TypeError(text)
                raise RobotError(text)
        finally:
            if remaining > 0:
                signal.setitimer(signal.ITIMER_PROF, remaining)

    # -- cells -----------------------------------------------------------------------------------
    def run_cell(self, code: str) -> tuple[str, str | None, bool]:
        """(output, error text or None, stopped)"""
        self.cell_index += 1
        filename = f"<cell {self.cell_index}>"
        linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
        capture = _Capture()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = capture
        error = None
        stopped = False

        def on_cpu_limit(signum, frame):
            raise CellTimeout()

        signal.signal(signal.SIGPROF, on_cpu_limit)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.setitimer(signal.ITIMER_PROF, self.cpu_s)
        try:
            tree = ast.parse(code, filename, "exec")
            tail = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                tail = ast.Expression(tree.body.pop().value)
            exec(compile(tree, filename, "exec"), self.ns)
            if tail is not None:
                value = eval(compile(tail, filename, "eval"), self.ns)
                if value is not None:
                    print(repr(value))
        except CellTimeout:
            error = (f"CellTimeout: the cell used more than {self.cpu_s:.0f} s of computing time and was "
                     "stopped (robot calls do not count). Variables defined so far are kept.")
        except EpisodeStopped as exc:
            error = f"EpisodeOver: {exc}"
            stopped = True
        except KeyboardInterrupt:
            error = "Interrupted: the cell was idle too long (sleeping or waiting) and was stopped."
        except SyntaxError as exc:
            error = "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
        except BaseException as exc:  # noqa: BLE001 - everything the cell raises is reported
            error = _cell_traceback(exc, filename)
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            sys.stdout, sys.stderr = old_out, old_err
        out = capture.text()
        return out, error, stopped

    def serve(self) -> None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # the host interrupts cells, never the loop
        wire.send(self.conn, ("ready", os.getpid(), self.note))
        while True:
            try:
                msg = wire.recv_trusted(self.conn)
            except (EOFError, OSError):
                return
            if msg[0] == "exec":
                t0 = time.time()
                out, err, stopped = self.run_cell(msg[1])
                wire.send(self.conn, ("done", out, err, stopped, time.time() - t0))
            elif msg[0] == "quit":
                return


def _cell_traceback(exc: BaseException, filename: str) -> str:
    """The exception with only the cell's own frames (the worker's internals are noise)."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename.startswith("<cell")]
    lines = []
    if frames:
        lines.append("Traceback (cell lines):")
        for f in frames[-6:]:
            src = f"  {f.line.strip()}" if f.line else ""
            lines.append(f"  line {f.lineno}:{src}")
    text = str(exc)
    lines.append(f"{type(exc).__name__}: {text}" if text else type(exc).__name__)
    # Only public SDK result contracts. Never inspect arbitrary runtime objects.
    if isinstance(exc, AttributeError):
        obj = getattr(exc, 'obj', None)
        from riemann_rua.robot import results
        from dataclasses import fields, is_dataclass
        if type(obj).__module__ == results.__name__ and is_dataclass(obj):
            names = [f.name for f in fields(obj) if not f.name.startswith('_')]
            names += [name for name, value in vars(type(obj)).items() if isinstance(value, property) and not name.startswith('_')]
            lines.append('Public '+type(obj).__name__+' fields: '+', '.join(names)+'. Read the returned value; do not replay earlier motion.')
    if isinstance(exc, TypeError) and 'slice' in str(exc) and any('read_cell' in (f.line or '') for f in frames):
        lines.append('memory.read_cell(cell_id) returns a dict: print it or read its keys, rather than slicing it. This does not require rerunning the cell.')
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    fd, workspace = int(argv[0]), Path(argv[1])
    cpu_s = float(argv[3]) if len(argv) > 3 else 120.0
    proxy = argv[4] if len(argv) > 4 else "riemann_rua.adapters.robodojo.clean.proxy"
    conn = Connection(fd)
    workspace.mkdir(parents=True, exist_ok=True)
    os.chdir(workspace)
    # Load every public helper dependency before filesystem/network confinement.
    import json  # noqa: F401
    import math  # noqa: F401
    import random  # noqa: F401
    import statistics  # noqa: F401
    import numpy  # noqa: F401
    try:
        import cv2  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    from riemann_rua.adapters.robodojo.clean import proxy as _proxy  # noqa: F401
    from riemann_rua.robot import results  # noqa: F401
    importlib.import_module(proxy)

    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_CAP, MEMORY_CAP))
    resource.setrlimit(resource.RLIMIT_NPROC, (resource.getrlimit(resource.RLIMIT_NPROC)[0],) * 2)
    from riemann_rua.resources import PACKAGE_ROOT
    package = PACKAGE_ROOT
    # Public implementation trees only. Do not admit the package root: sibling
    # memory/store.py, evaluators and model keys remain unreadable.
    if proxy == "riemann_rua.adapters.robodojo.clean.proxy":
        # Strict Landlock confinement for RoboDojo: expose only clean/ plus pure leaf types,
        # keeping host/control internals outside the worker's readable set.
        public = [
            package / "core/runtime",
            package / "adapters/robodojo/clean",
            package / "robot/__init__.py",
            package / "robot/errors.py",
            package / "robot/results.py",
            package / "robot/geometry.py",
            package / "robot/perception/__init__.py",
            package / "robot/perception/cameras.py",
        ]
    else:
        public = [
            package / "core/runtime",
            package / "adapters/robodojo/clean",
            package / "robot",
        ]
    read_only = sorted({sys.prefix, sys.base_prefix, sys.exec_prefix,
                        "/usr", "/lib", "/lib64", "/etc", "/dev/null", "/dev/urandom",
                        *(str(path) for path in public if path.exists())})
    note = landlock(read_only, [str(workspace)]) + "; " + seccomp_lockdown()
    Worker(conn, workspace, cpu_s, note, proxy).serve()


if __name__ == "__main__":
    main(sys.argv[1:])
