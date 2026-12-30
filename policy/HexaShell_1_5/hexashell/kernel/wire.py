"""Messages between the host and the sandboxed worker, over a Unix socket pair.

The host sends pickled objects (:func:`send`, :func:`recv_trusted`).  What the worker sends is data only (:func:`pack`,
:func:`recv_untrusted`), because a cell can write to its end of the pair itself: one line of JSON, then the numbers of
the arrays that the line describes.  Whatever it says, the host makes nothing from it but plain values, arrays of
numbers and the results of robot calls.

This module loads numpy, so the worker imports it only after its locks are on.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pickle
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from ..robot import results as _results

#: Bytes the host reads in one message (the outlines of many objects in every camera fit), and in its JSON line.
LONGEST, LONGEST_LINE = 1 << 30, 32 << 20
#: What an array that crosses as one holds; an array of anything else (text, objects) crosses as a list.
_NUMBERS = {name: np.dtype(name).type for name in (
    "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64")}
#: The containers, and the results: a cell hands them on to the next call (a point, outlines, an earlier dry run).
_KINDS = {"tuple": tuple, "list": list, "set": set, "frozenset": frozenset, "dict": dict}
_KINDS |= {f"{_results.__name__}.{name}": found for name, found in vars(_results).items()
           if isinstance(found, type) and found.__module__ == _results.__name__ and not issubclass(found, Exception)}
_NAMES = {cls: kind for kind, cls in _KINDS.items()}
#: The worker's messages: the first word, and the types of the rest.
_MESSAGES = {"more": (), "ready": (int, str), "call": (int, str, tuple, dict), "done": (str, str | None, bool, float)}


# -- host to worker ----------------------------------------------------------------------------------
def send(conn: Connection, message: Any) -> None:
    conn.send_bytes(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))


def recv_trusted(conn: Connection) -> Any:
    """Worker side: messages from the host."""
    return pickle.loads(conn.recv_bytes())


# -- worker to host ----------------------------------------------------------------------------------
def recv_untrusted(conn: Connection) -> tuple:
    """Host side: the worker's next message, ("ready", pid, note), ("more",), ("call", id, name, args, kwargs) or ("done", output,
    error or None, stopped, seconds).  Any error but EOFError and OSError: what came is none of these."""
    kind, *rest = unpack(conn.recv_bytes(LONGEST))
    if not all(isinstance(value, cls) for value, cls in zip(rest, _MESSAGES[kind], strict=True)):
        raise ValueError(f"not a {kind!r} message")
    return kind, *rest


def pack(message: Any) -> bytes:
    """``message`` as the worker sends it.  TypeError for what no robot call takes, ValueError when it is too long."""
    arrays: list[np.ndarray] = []
    line = json.dumps([_to_json(message, arrays), [[a.dtype.name, a.shape] for a in arrays]]).encode()
    if len(line) >= LONGEST_LINE or len(line) + sum(a.nbytes for a in arrays) >= LONGEST:
        raise ValueError("too much data for one robot call")
    return b"".join([line, b"\n", *(a.tobytes() for a in arrays)])


def unpack(data: bytes) -> Any:
    """What :func:`pack` was given.  ``data`` may be anything: an error then."""
    at = data.index(b"\n", 0, LONGEST_LINE) + 1
    message, described = json.loads(data[:at])
    arrays = []
    for name, shape in described:
        dtype, count = np.dtype(_NUMBERS[name]), math.prod(shape)
        if not 0 <= count * dtype.itemsize <= len(data) - at:
            raise ValueError("an array is longer than its message")
        arrays.append(np.frombuffer(data, dtype, count, at).reshape(shape).copy())
        at += arrays[-1].nbytes
    return _from_json(message, arrays)


def _to_json(value: Any, arrays: list[np.ndarray]) -> Any:
    """``value`` in JSON: a plain one as it is, any other as {its kind: what it holds}.  Arrays go to ``arrays``."""
    if isinstance(value, np.generic) and value.dtype.name in _NUMBERS:  # np.float64 is a float too: before those
        return {"number": [value.dtype.name, value.item()]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.name not in _NUMBERS:
            return _to_json(value.tolist(), arrays)
        arrays.append(np.asarray(value, value.dtype.name))  # in this machine's byte order
        return {"array": len(arrays) - 1}
    cls = next((c for c in type(value).__mro__ if c in _NAMES), None)  # a subclass crosses as what it is made from
    if cls is None:
        raise TypeError("a robot call takes numbers, text, tuples, lists, sets, dicts, arrays and results such as a "
                        f"Mask, a Thing or a Spot, not a {type(value).__name__}")
    if dataclasses.is_dataclass(cls):
        held: Any = {f.name: _to_json(getattr(value, f.name), arrays) for f in dataclasses.fields(cls)}
    elif issubclass(cls, dict):
        held = [[_to_json(k, arrays), _to_json(v, arrays)] for k, v in value.items()]
    else:
        held = [_to_json(v, arrays) for v in value]
    return {_NAMES[cls]: held}


def _from_json(value: Any, arrays: list[np.ndarray]) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    (kind, held), = value.items()
    if kind == "number":
        name, number = held
        return _NUMBERS[name](number)
    if kind == "array":
        return arrays[held]
    cls = _KINDS[kind]
    if dataclasses.is_dataclass(cls):  # its fields as they are sent: nothing of its own runs here
        result = cls.__new__(cls)
        for f in dataclasses.fields(cls):
            setattr(result, f.name, _from_json(held[f.name], arrays))
        return result
    if issubclass(cls, dict):
        return cls((_from_json(k, arrays), _from_json(v, arrays)) for k, v in held)
    return cls(_from_json(v, arrays) for v in held)
