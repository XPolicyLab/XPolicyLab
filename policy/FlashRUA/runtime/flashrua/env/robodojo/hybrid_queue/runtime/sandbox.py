"""AST-Restricted Episode-Local Persistent Python Sandbox for StreamRUA Hybrid Mode.

Strictly compliant with RoboDojo Rules:
- Episode-local only: namespace is created fresh at episode start and wiped at episode end
  (zero cross-episode memory or file persistence).
- Never exposes simulator internals (``TASK_ENV``) or OS/filesystem/network primitives.
- Allows pure scientific computing (numpy, cv2, PIL, math, scipy, json, collections, itertools)
  plus the typed non-privileged ``robot`` SDK.
"""

from __future__ import annotations

import ast
import builtins
import collections
import contextlib
import io
import itertools
import json
import math
import statistics
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..envs.robodojo_cv_primitives import (
    crop_zoom,
    diff_frames,
    find_circles,
    find_color_blobs,
    overlay_points_on_image,
    stack_grid,
)

_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "numpy",
        "np",
        "json",
        "collections",
        "itertools",
        "statistics",
        "functools",
        "operator",
        "copy",
        "re",
        "cv2",
        "PIL",
        "PIL.Image",
        "PIL.ImageDraw",
        "scipy",
        "scipy.spatial",
        "scipy.spatial.transform",
        "scipy.ndimage",
        "contextlib",
        "io",
    }
)

_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "__class__",
        "__bases__",
        "__subclasses__",
        "__mro__",
        "__globals__",
        "__code__",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__dict__",
        "__closure__",
        "__func__",
        "__self__",
        "_env",
        "env",
        "TASK_ENV",
        "_executor",
    }
)

_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "locals", "vars", "getattr", "setattr", "delattr"}
)


class SandboxSecurityError(ValueError):
    """Raised when agent code violates AST sandbox rules."""


def _validate_ast(code: str) -> ast.Module:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if alias.name not in _ALLOWED_IMPORTS and root not in _ALLOWED_IMPORTS:
                    raise SandboxSecurityError(f"Import of {alias.name!r} is not permitted in robotics sandbox")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if mod not in _ALLOWED_IMPORTS and root not in _ALLOWED_IMPORTS:
                raise SandboxSecurityError(f"Import from {mod!r} is not permitted in robotics sandbox")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS or (
                node.attr.startswith("__")
                and node.attr.endswith("__")
                and node.attr not in ("__len__", "__iter__", "__doc__", "__name__")
            ):
                raise SandboxSecurityError(f"Access to attribute {node.attr!r} is not permitted in robotics sandbox")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_ATTRS or node.id in _FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Use of {node.id!r} is not permitted in robotics sandbox")
    return tree


class _SafeContextLib:
    """Minimal safe subset of contextlib (no chdir/OS primitives)."""

    suppress = staticmethod(contextlib.suppress)
    nullcontext = staticmethod(contextlib.nullcontext)
    redirect_stdout = staticmethod(contextlib.redirect_stdout)


class _SafeIO:
    """In-memory-only io shim (StringIO/BytesIO, zero filesystem access)."""

    StringIO = io.StringIO
    BytesIO = io.BytesIO


def _safe_import(name: str, globals_dict: Any = None, locals_dict: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if name not in _ALLOWED_IMPORTS and root not in _ALLOWED_IMPORTS:
        raise SandboxSecurityError(f"Import of {name!r} is not permitted in robotics sandbox")
    if name == "contextlib":
        return _SafeContextLib
    if name == "io":
        return _SafeIO
    return builtins.__import__(name, globals_dict, locals_dict, fromlist, level)


def _safe_builtins() -> dict[str, Any]:
    allowed = [
        "abs", "all", "any", "bool", "bytes", "bytearray", "callable", "chr", "dict", "dir", "divmod",
        "enumerate", "filter", "float", "format", "frozenset", "hasattr", "hash", "hex", "int",
        "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next", "object",
        "ord", "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
        "str", "sum", "tuple", "type", "zip",
        "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "NameError", "AttributeError",
        "RuntimeError", "ZeroDivisionError", "AssertionError", "StopIteration", "LookupError",
        "ArithmeticError", "NotImplementedError", "OverflowError",
    ]
    out = {k: getattr(builtins, k) for k in allowed if hasattr(builtins, k)}
    out["__import__"] = _safe_import
    return out


@dataclass
class SandboxExecResult:
    ok: bool
    stdout: str = ""
    error: str | None = None
    receipts: list[str] = field(default_factory=list)
    displayed_images: list[tuple[str, bytes]] = field(default_factory=list)
    steps_executed: int = 0


class EpisodeSandbox:
    """Persistent episode-local Python execution environment."""

    def __init__(self, robot_sdk: Any) -> None:
        self._robot = robot_sdk
        self._ns: dict[str, Any] = {
            "__builtins__": _safe_builtins(),
            "robot": robot_sdk,
            "np": np,
            "math": math,
            "json": json,
            "collections": collections,
            "itertools": itertools,
            "statistics": statistics,
            "Image": Image,
            "ImageDraw": ImageDraw,
            "observe": robot_sdk.observe,
            "replay": robot_sdk.replay,
            "display": robot_sdk.display,
            "crop_zoom": crop_zoom,
            "stack_grid": stack_grid,
            "find_color_blobs": find_color_blobs,
            "find_circles": find_circles,
            "diff_frames": diff_frames,
            "overlay_points": overlay_points_on_image,
        }
        self._ns["globals"] = self._safe_globals
        try:
            import cv2  # type: ignore

            self._ns["cv2"] = cv2
        except Exception:
            pass

    def _safe_globals(self) -> dict[str, Any]:
        return {k: v for k, v in self._ns.items() if not k.startswith("_") and k != "__builtins__"}

    def execute(self, code: str, *, max_stdout_chars: int = 6000) -> SandboxExecResult:
        self._robot.begin_turn_capture()
        buf = io.StringIO()
        try:
            tree = _validate_ast(code)
            compiled = compile(tree, "<episode_sandbox>", "exec")
            with contextlib.redirect_stdout(buf):
                exec(compiled, self._ns, self._ns)
            out = buf.getvalue()
            if len(out) > max_stdout_chars:
                out = out[: max_stdout_chars - 60] + "\n... [stdout truncated]"
            receipts, imgs, steps = self._robot.end_turn_capture()
            return SandboxExecResult(
                ok=True,
                stdout=out,
                receipts=receipts,
                displayed_images=imgs,
                steps_executed=steps,
            )
        except Exception as exc:
            out = buf.getvalue()
            if len(out) > max_stdout_chars:
                out = out[: max_stdout_chars - 60] + "\n... [stdout truncated]"
            receipts, imgs, steps = self._robot.end_turn_capture()
            tb = traceback.format_exc(limit=4)
            return SandboxExecResult(
                ok=False,
                stdout=out,
                error=f"{type(exc).__name__}: {exc}\n{tb[-1200:]}",
                receipts=receipts,
                displayed_images=imgs,
                steps_executed=steps,
            )

    def clear(self) -> None:
        self._ns.clear()
