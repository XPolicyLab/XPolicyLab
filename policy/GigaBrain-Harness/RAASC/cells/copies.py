"""Copies of the values that pass between a cell and the robot software (a cell never holds the software's own objects)."""

from __future__ import annotations

import io
import pickle
from types import ModuleType
from typing import Any

from ..calls import motion_reports, sight_reports, state_reports

_REPORTS: dict[str, ModuleType] = {m.__name__: m for m in (motion_reports, sight_reports, state_reports)}
_PLAIN = {
    "builtins": {"set", "frozenset", "complex", "slice", "range", "bytearray"},
    "collections": {"OrderedDict"},
    "numpy": {"ndarray", "dtype"},
    **{f"numpy.{core}.multiarray": {"_reconstruct", "scalar"} for core in ("core", "_core")},
    **{f"numpy.{core}.numeric": {"_frombuffer"} for core in ("core", "_core")},
}


def _may_pass(module: str, name: str) -> bool:
    if module in _REPORTS:
        return name[:1].isupper()
    return name in _PLAIN.get(module, ()) or (module == "numpy.dtypes" and name.endswith("DType"))


class _FromCell(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if not _may_pass(module, name):
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed to come from the worker")
        return super().find_class(module, name)


def _pickled(value) -> bytes:
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def from_cell(value: Any) -> Any:
    """Arguments of a call: plain data and the native calls' results only."""
    return _FromCell(io.BytesIO(_pickled(value))).load()


def to_cell(value: Any) -> Any:
    """A result, as a fresh copy."""
    copy = pickle.loads(_pickled(value))
    for module in _REPORTS.values():  # pickling notes its slot names on a class; dir() of a result must not show them
        for cls in vars(module).values():
            if isinstance(cls, type) and cls.__module__ == module.__name__ and "__slotnames__" in vars(cls):
                del cls.__slotnames__
    return copy
