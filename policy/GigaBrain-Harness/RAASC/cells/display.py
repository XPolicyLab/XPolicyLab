"""Standard output of cells, help(), and how a cell's error and its calls are written down."""

from __future__ import annotations

import contextlib
import inspect
import io
import sys
import threading
import traceback

from ..calls import field_notes

#: most characters of one cell's printed output kept (a memory bound of the kernel)
OUTPUT_CAP = 200_000


class CellOutput(io.TextIOBase):
    """What a cell printed, up to a cap."""

    _held = _seen = 0  #: characters kept / written so far (instance values from the first write on)

    def __init__(self):
        self._kept, self._cap = [], OUTPUT_CAP  # the cap as it was when the cell began

    def write(self, text):
        piece = text if isinstance(text, str) else str(text)
        free = self._cap - self._seen
        self._seen += len(piece)
        if free > 0:
            piece_kept = piece[:free]
            self._kept.append(piece_kept)
            self._held += len(piece_kept)
        return len(piece)

    def text(self) -> str:
        lost = self._seen - self._held
        note = f"\n[... output cut here: {lost} further characters not shown]" if lost else ""
        return "".join(self._kept) + note


class ThreadStream(io.TextIOBase):
    """Stands in for sys.stdout or sys.stderr: a thread that has a target writes there, every other one to the original."""

    def __init__(self, original):
        self.original = original
        self.targets: dict[int, object] = {}

    @classmethod
    def installed(cls, name: str) -> "ThreadStream":
        stream = getattr(sys, name)
        if not isinstance(stream, cls):
            stream = cls(stream)
            setattr(sys, name, stream)
        return stream

    def _target(self):
        own = self.targets.get(threading.get_ident())  # only CellOutput objects are stored, never None
        return self.original if own is None else own

    def write(self, text):
        return self._target().write(text)

    def flush(self):
        flush = getattr(self._target(), "flush", None)
        if flush is not None:
            flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.original.fileno()


def _signature(obj) -> str | None:
    with contextlib.suppress(TypeError, ValueError):
        return str(inspect.signature(obj))
    return None


def cell_help(obj=None):
    if obj is None:
        print("for any function or object, help(obj) shows its signature and docs - for example help(robot.move)")
        return
    signature, kind = _signature(obj), type(obj)
    if signature is not None or isinstance(obj, type):
        print(getattr(obj, "__name__", kind.__name__) + (signature or ""))
        doc = inspect.getdoc(obj)
        if doc:
            print(doc)
        return
    print(f"{kind.__name__}:")  # an object: its public members, one line each
    notes = field_notes.of(kind)  # a result's fields, also those without a class attribute (no default)
    head = getattr(kind, "_help_head", None)  # a type that says what it is in one line lists its own fields only
    if head:
        print(f"  {head}")
    for name in sorted(n for n in {*([] if head else dir(kind)), *notes} if not n.startswith("_")):
        if name in notes:
            print(f"  .{name}  {notes[name]}")
            continue
        member = getattr(kind, name)
        takes = (_signature(member) or "").replace("(self, ", "(").replace("(self)", "()")
        print(f"  .{name}{takes}  " + (inspect.getdoc(member) or "").partition("\n")[0])


def error_text(exc: BaseException) -> str:
    """Formats an exception for the model, keeping just the frames of the cell's own code."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename.startswith("<cell")][-6:]
    lines = ["Traceback (cell lines):"] if frames else []
    lines += [f"  line {f.lineno}:" + (f"  {f.line.strip()}" if f.line else "") for f in frames]
    name, text = type(exc).__name__, str(exc)
    return "\n".join([*lines, f"{name}: {text}" if text else name])


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[:width - 3] + "..."


def _array_text(value, depth: int) -> str:
    return f"<array {tuple(value.shape)} {value.dtype}>"


def _number_text(value, depth: int) -> str:
    return format(value, ".4g")


def _sequence_text(value, depth: int) -> str:
    shown = [_short(v, depth + 1) for v in list(value)[:8]]
    if len(value) > 8:
        shown.append("...")
    left, right = "[]" if isinstance(value, list) else "()"
    return left + ", ".join(shown) + right


def _mapping_text(value, depth: int) -> str:
    return "{%s}" % ", ".join(f"{key}: {_short(item, depth + 1)}" for key, item in list(value.items())[:8])


def _repr_text(value, depth: int) -> str:
    text = repr(value)
    return _clip(text, 80)


def _form(value, depth: int):
    """The writer of a logged value's short form."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return _array_text
    if isinstance(value, float):
        return _number_text
    if depth >= 2:
        return _repr_text
    return _sequence_text if isinstance(value, (list, tuple)) else _mapping_text if isinstance(value, dict) else _repr_text


def _short(value, depth=0) -> str:
    return _form(value, depth)(value, depth)


def arguments_text(args, kwargs, limit: int = 300) -> str:
    """Logged form of a call's parameters: arrays appear as shape and dtype, and long text is cut at ``limit``."""
    try:
        text = ", ".join([_short(a) for a in args] + [f"{k}={_short(v)}" for k, v in kwargs.items() if v is not None])
    except Exception:  # noqa: BLE001 - only for the record
        return "?"
    return _clip(text, limit)
