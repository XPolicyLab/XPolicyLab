"""Runs the model's Python cells in the policy process.

One namespace lasts from cell to cell, output is captured, and every native ``robot`` call goes straight to the call gate.
Values cross as copies, so a cell that changes a result does not change the robot software's own objects.  Watchdogs: computing
time of a cell (robot calls do not count), time without finishing or calling the robot, time in all; a cell that overruns gets an
exception at its next Python instruction.  Code stuck inside a C call cannot be stopped (this process cannot be killed for it).
See :mod:`.guard` for what cells may reach.
"""

from __future__ import annotations

import ast
import ctypes
import linecache
import math
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..calls import natives
from ..calls.assembly import Robot
from ..calls.faults import MoveBlocked, MoveRefused, RobotFault
from ..calls.sight_reports import ObjectNotFound
from ..calls.call_gate import CallError, EpisodeDone
from . import copies
from .display import CellOutput, ThreadStream, arguments_text, cell_help, error_text
from .guard import CellRefused, builtins_for, check_cell, compiled

#: seconds a cell gets to stop after an interrupt before its variables are given up
GRACE_S = 10.0
_IN_CELLS = (RobotFault, MoveRefused, MoveBlocked, ObjectNotFound)  #: the errors a cell knows by name
_RAISED = {cls.__name__: cls for cls in (*_IN_CELLS, ValueError, TypeError)}
_KEPT = "No variable was lost; all of them are still defined."

RunNative = Callable[[Any, tuple, dict], Any]  #: CallGate.run(call, args, kwargs): call is an entry of calls.natives


@dataclass
class _Printed:
    """What a cell left behind: its printed text and error, and whether the episode or the session ended under it."""
    output: str
    error: str | None
    stopped: bool = False  #: the episode ended during the cell
    restarted: bool = False  #: the session was replaced: its variables are gone


@dataclass
class CellResult(_Printed):
    """A finished cell: the fields of ``_Printed`` first, then its time and its robot calls."""
    elapsed: float = 0.0
    calls: list[dict] = field(default_factory=list)  #: one record per robot call


class CellTimeout(BaseException):
    """Raised in a cell whose own computing, robot calls not counted, has gone past the limit set for one cell."""


class CellInterrupted(BaseException):
    """The cell was idle too long, or ran too long in all."""


class EpisodeStopped(BaseException):
    """Raised in a cell by the robot call during which the episode ended, or by any later one, so that the cell stops there."""


class NotAccepted(BaseException):
    """The cell passed a robot call something the robot software does not accept."""


def _accepted(args, kwargs) -> tuple[tuple, dict]:
    """The host's copies of a call's arguments.  Made in the cell's thread before the call begins, while the watchdogs still
    count: pickling runs whatever the cell defined for it (``__getstate__``, a list subclass's ``__iter__`` ...)."""
    try:
        return copies.from_cell((tuple(args), dict(kwargs)))
    except Exception as exc:  # noqa: BLE001
        raise NotAccepted(str(exc)) from None


class _Cell:
    """One running cell."""

    def __init__(self, number: int, code: str):
        self.name, self.code = f"<cell {number}>", code
        self.thread = threading.get_ident()
        self.began = self.last_sign = time.monotonic()
        self.cpu_began, self.cpu_in_calls = time.thread_time(), 0.0
        self.calls: list[dict] = []
        self.end_reason: str | None = None  #: set when the episode ended
        self.interrupted: float | None = None
        self.why = ""
        self.done = threading.Event()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.began

    def raise_in(self, exc) -> None:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self.thread), exc and ctypes.py_object(exc))


class CellRunner:
    def __init__(self, workspace: Path, run_native: RunNative, *, cpu_s: float = 120.0, idle_s: float = 150.0, total_s: float = 1800.0,
                 log: Callable[[dict], None] | None = None):
        self.workspace, self.run_native = Path(workspace).resolve(), run_native
        self.cpu_s, self.idle_s, self.total_s = cpu_s, idle_s, total_s
        self.log = log or (lambda event: None)
        self.ns: dict | None = None
        self.starts = self.cell_index = 0
        self.stopped = False
        self._lock = threading.Lock()  # held by the watchdog while it decides to interrupt; a call starts under it
        self._in_call = False
        self._cell: _Cell | None = None

    # -- session -----------------------------------------------------------------------------------
    def start(self) -> None:
        self.workspace.mkdir(parents=True, exist_ok=True)
        for name in ("stdout", "stderr"):
            ThreadStream.installed(name)
        # one closure per native call: the robot holds neither the software nor any call object, and a cell can pass arguments
        # only; the guard keeps a cell from opening the closures (guard.ATTRIBUTE_ROUTES, and no dunder name at run time).
        robot = Robot(natives.bound(self._call))
        inside = {**builtins_for(self.workspace), "help": cell_help}
        self.ns = {"__name__": "__cell__", "__builtins__": inside, "robot": robot, "np": np, "math": math,
                   **{cls.__name__: cls for cls in _IN_CELLS}}
        self.starts += 1
        self.log({"kind": "session_start", "start": self.starts, "sandbox": "in process: language-level guards only"})

    def close(self) -> None:
        self.ns = None

    # -- robot calls -------------------------------------------------------------------------------
    def _call(self, call, args, kwargs):
        cell = self._cell
        if cell is None:
            raise RobotFault("robot calls work only while a cell runs")
        if cell.end_reason is None:  # before the call begins: pickling may run code the cell defined, and it must run watched
            args, kwargs = _accepted(args, kwargs)
        with self._lock:
            self._in_call = True
        cpu = time.thread_time()
        try:
            value, error = self._answer(cell, call, args, kwargs)
        finally:
            cell.cpu_in_calls += time.thread_time() - cpu
            cell.last_sign = time.monotonic()
            with self._lock:
                self._in_call = False
        if cell.end_reason is not None:
            raise EpisodeStopped(cell.end_reason)
        if error is not None:
            raise _RAISED.get(error.kind, RobotFault)(error.text)
        return value

    def _answer(self, cell: _Cell, call, args, kwargs):
        """(value, None) or (None, error); notes the call, and the end of the episode, in the cell.  ``args`` and ``kwargs`` are
        the host's copies already (see _accepted)."""
        if cell.end_reason is not None:
            raise EpisodeStopped(cell.end_reason)
        began = time.monotonic()
        name = call.label
        record = {"name": name, "t": round(began - cell.began, 3), "args": arguments_text(args, kwargs)}
        value = error = None
        try:
            value = copies.to_cell(self.run_native(call, args, kwargs))
        except EpisodeDone as exc:
            record["stop"] = cell.end_reason = str(exc) or "the episode is over"
            self.stopped = True
        except CallError as exc:
            error = exc
            record["error"] = f"{exc.kind}: {exc.text}"[:300]
        except Exception as exc:  # noqa: BLE001 - a bug on our side must not end the episode
            error = CallError("RobotFault", f"an internal error in the robot software broke robot.{name}: {type(exc).__name__}: {exc}")
            record["error"] = error.text[:300]
            record["traceback"] = traceback.format_exc()[-4000:]
        record["s"] = round(time.monotonic() - began, 3)
        cell.calls.append(record)
        return value, error

    # -- cells -------------------------------------------------------------------------------------
    def run(self, code: str) -> CellResult:
        fresh = self.ns is None and self.starts > 0
        if self.ns is None:
            self.start()
        self.cell_index += 1
        cell = self._cell = _Cell(self.cell_index, code)
        clock = time.pthread_getcpuclockid(cell.thread)
        watchdog = threading.Thread(target=self._watch, args=(cell, clock), name="raasc-cell-watchdog", daemon=True)
        watchdog.start()
        output = CellOutput()
        try:
            error, gone = self._run_captured(cell, output)
        finally:
            self._cell = None
        watchdog.join(2.0)
        over = cell.end_reason is not None
        if gone:  # the variables with it
            self.close()
            return CellResult("", error, stopped=over, restarted=True, elapsed=cell.elapsed, calls=cell.calls)
        return CellResult(output.text(), error, stopped=over, restarted=fresh, elapsed=cell.elapsed, calls=cell.calls)

    def _run_captured(self, cell: _Cell, output: CellOutput) -> tuple[str | None, bool]:
        """(error, whether the session must be replaced)."""
        streams = [ThreadStream.installed(name) for name in ("stdout", "stderr")]
        linecache.cache[cell.name] = len(cell.code), None, cell.code.splitlines(True), cell.name
        for stream in streams:
            stream.targets[cell.thread] = output
        try:
            error, gone = self._outcome(cell)
            if cell.interrupted is not None and time.monotonic() - cell.interrupted > GRACE_S:
                error, gone = f"Interrupted: {cell.why.split('. ')[0]}. The cell went on running for more than {GRACE_S:.0f} s after it " \
                    "was told to stop, so the session was started afresh and none of its variables were kept.", True
            return error, gone
        finally:
            cell.done.set()
            for stream in streams:
                stream.targets.pop(cell.thread, None)

    def _outcome(self, cell: _Cell) -> tuple[str | None, bool]:
        try:
            try:
                self._execute(cell)
            finally:  # from here no interrupt may be raised into this thread
                with self._lock:
                    cell.done.set()
                cell.raise_in(None)
        except CellTimeout:
            return (f"CellTimeout: {self.cpu_s:.0f} s is the limit for a cell's own computing, and this cell hit it, so it was halted (robot "
                    f"calls are not timed). {_KEPT}"), False
        except EpisodeStopped as exc:
            return f"EpisodeOver: {exc}", False
        except CellInterrupted:
            return f"Interrupted: {cell.why}", False
        except CellRefused as exc:
            return str(exc), False
        except NotAccepted as exc:
            return (f"CellGuardError: the host does not accept what the cell sent ({exc}); the session was started afresh and none of "
                    "its variables were kept."), True
        except SyntaxError as exc:
            return "".join(traceback.format_exception_only(type(exc), exc)).rstrip(), False
        except BaseException as exc:  # noqa: BLE001 - everything the cell raises is reported
            return error_text(exc), False
        return None, False

    def _execute(self, cell: _Cell) -> None:
        tree = ast.parse(cell.code, cell.name, "exec")
        check_cell(tree)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compiled(tree, cell.name, "exec"), self.ns)  # noqa: S102
        if last is not None:
            value = eval(compiled(last, cell.name, "eval"), self.ns)  # noqa: S307
            if value is not None:
                print(repr(value))

    # -- watchdog ------------------------------------------------------------------------------------
    def _watch(self, cell: _Cell, clock) -> None:
        timed_out = False
        while not cell.done.wait(0.1):
            with self._lock:
                if cell.done.is_set() or self._in_call:
                    continue
                if cell.interrupted is not None:
                    if time.monotonic() - cell.interrupted > 1.0:  # the cell swallowed the first one
                        cell.raise_in(CellInterrupted)
                elif self._too_long(cell):
                    cell.interrupted = time.monotonic()
                    self.log({"kind": "cell_interrupt", "why": cell.why})
                    cell.raise_in(CellInterrupted)
                elif not timed_out and time.clock_gettime(clock) - cell.cpu_began - cell.cpu_in_calls > self.cpu_s:
                    timed_out = True
                    cell.raise_in(CellTimeout)

    def _too_long(self, cell: _Cell) -> bool:
        now = time.monotonic()
        if now - cell.last_sign > self.idle_s:
            cell.why = (f"the cell made no robot call and did not finish within {self.idle_s:.0f} s, so it was stopped (was it sleeping or waiting?). "
                        + _KEPT)
        elif now - cell.began > self.total_s:
            cell.why = f"the cell ran {self.total_s / 60:.0f} minutes in total and was stopped. {_KEPT}"
        else:
            return False
        return True
