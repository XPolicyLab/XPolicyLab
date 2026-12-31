"""Restricted Python execution sandbox for host-side robot control programs."""

from __future__ import annotations

import ast
import collections
import functools
import io
import itertools
import json
import math
import statistics
import string
import traceback
import types
from typing import Any, Callable, Mapping

import numpy as np

from knowin_agent.core.recorder import json_safe
from knowin_agent.runtime.budget import CheckpointFailed
from knowin_agent.runtime.executor import EpisodeEnded

MAX_STDOUT_CHARS = 16_000

# Public (non-underscore) attributes that still expose interpreter frames, closures, or file IO.
BLOCKED_ATTRS = {
    "gi_frame", "gi_code", "gi_yieldfrom",
    "cr_frame", "cr_code", "cr_await",
    "ag_frame", "ag_code", "ag_await",
    "f_back", "f_globals", "f_locals", "f_builtins", "f_code", "f_trace",
    "tb_frame", "tb_next",
    "cell_contents",
    "format_map",
    "tofile", "dump", "ctypes",
}
NUMPY_DENIED = {
    "load", "loadtxt", "genfromtxt", "fromfile", "fromregex",
    "save", "savez", "savez_compressed", "savetxt",
    "memmap", "DataSource", "ctypeslib",
}


def _check_attr_name(name: Any) -> str:
    attr = str(name)
    if attr.startswith("_") or attr in BLOCKED_ATTRS or attr == "format":
        raise AttributeError(f"access to attribute {attr!r} is forbidden in the sandbox")
    return attr


class ModuleProxy:
    """Read-only module view: no private names, no denied names, only allowlisted submodules."""

    __slots__ = ("_mod", "_deny", "_children", "_cache")

    def __init__(self, mod: types.ModuleType, *, deny: frozenset[str] = frozenset(), children: Mapping[str, "ModuleProxy"] | None = None) -> None:
        object.__setattr__(self, "_mod", mod)
        object.__setattr__(self, "_deny", frozenset(deny))
        object.__setattr__(self, "_children", dict(children or {}))
        object.__setattr__(self, "_cache", {})

    def __getattr__(self, name: str) -> Any:
        mod = object.__getattribute__(self, "_mod")
        cache = object.__getattribute__(self, "_cache")
        if name in cache:
            return cache[name]
        if name.startswith("_") or name in object.__getattribute__(self, "_deny"):
            raise AttributeError(f"{mod.__name__}.{name} is not available in the sandbox")
        val = getattr(mod, name)
        if isinstance(val, types.ModuleType):
            child = object.__getattribute__(self, "_children").get(name)
            if child is None:
                raise AttributeError(f"submodule {mod.__name__}.{name} is not available in the sandbox")
            val = child
        cache[name] = val
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("sandbox modules are read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("sandbox modules are read-only")

    def __dir__(self) -> list[str]:
        mod = object.__getattribute__(self, "_mod")
        deny = object.__getattribute__(self, "_deny")
        children = object.__getattribute__(self, "_children")
        return sorted(
            k for k, v in vars(mod).items()
            if not k.startswith("_") and k not in deny and (not isinstance(v, types.ModuleType) or k in children)
        )

    def __repr__(self) -> str:
        return f"<sandbox module {object.__getattribute__(self, '_mod').__name__}>"


SAFE_NP = ModuleProxy(
    np,
    deny=frozenset(NUMPY_DENIED),
    children={
        "linalg": ModuleProxy(np.linalg),
        "random": ModuleProxy(np.random),
        "fft": ModuleProxy(np.fft),
        "polynomial": ModuleProxy(np.polynomial),
        "emath": ModuleProxy(np.emath),
    },
)
SAFE_MATH = ModuleProxy(math)
SAFE_JSON = ModuleProxy(json)
ALLOWED_IMPORTS = {
    "math": SAFE_MATH,
    "numpy": SAFE_NP,
    "np": SAFE_NP,
    "json": SAFE_JSON,
    "statistics": ModuleProxy(statistics),
    "itertools": ModuleProxy(itertools),
    "functools": ModuleProxy(functools),
    "collections": ModuleProxy(collections),
}


def _safe_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level: int = 0) -> Any:
    if level != 0:
        raise ImportError("relative imports are disabled in the program sandbox")
    root = str(name).split(".", 1)[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"module {name!r} is not available in the sandbox (allowed: {sorted(ALLOWED_IMPORTS)})")
    return ALLOWED_IMPORTS[root]


class _SafeTypeTag:
    """Zero-reflection read-only type tag (exposes name/str only; no MRO, bases, or subclasses)."""

    __slots__ = ("name",)

    def __init__(self, type_name: str) -> None:
        object.__setattr__(self, "name", str(type_name))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("type tag is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("type tag is read-only")

    def __repr__(self) -> str:
        return f"<class '{object.__getattribute__(self, 'name')}'>"

    def __str__(self) -> str:
        return self.__repr__()


def _ka_type_tag(obj: Any) -> _SafeTypeTag:
    return _SafeTypeTag(type(obj).__name__)


def _ka_type_name(obj: Any) -> str:
    if isinstance(obj, _SafeTypeTag):
        return obj.name
    return type(obj).__name__


def _ka_obj_name(obj: Any) -> str:
    if isinstance(obj, _SafeTypeTag):
        return obj.name
    if isinstance(obj, type) or callable(obj):
        nm = getattr(obj, "__name__", None)
        if isinstance(nm, str):
            return nm
    return type(obj).__name__


def _ka_obj_doc(obj: Any) -> str:
    if callable(obj) or isinstance(obj, (type, ModuleProxy)):
        doc = getattr(obj, "__doc__", None)
        return str(doc) if isinstance(doc, str) else ""
    return ""


class _SafeIntrospectionRewriter(ast.NodeTransformer):
    """Rewrite benign read-only ``.__class__``, ``.__name__``, ``.__doc__`` loads into zero-reflection helpers."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Load):
            if (
                node.attr == "__name__"
                and isinstance(node.value, ast.Attribute)
                and isinstance(node.value.ctx, ast.Load)
                and node.value.attr == "__class__"
            ):
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_ka_type_name", ctx=ast.Load()),
                        args=[node.value.value],
                        keywords=[],
                    ),
                    node,
                )
            if node.attr == "__class__":
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_ka_type_tag", ctx=ast.Load()),
                        args=[node.value],
                        keywords=[],
                    ),
                    node,
                )
            if node.attr == "__name__":
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_ka_obj_name", ctx=ast.Load()),
                        args=[node.value],
                        keywords=[],
                    ),
                    node,
                )
            if node.attr == "__doc__":
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_ka_obj_doc", ctx=ast.Load()),
                        args=[node.value],
                        keywords=[],
                    ),
                    node,
                )
        return node


def _safe_builtins() -> dict[str, Any]:
    allowed = [
        "abs", "all", "any", "bin", "bool", "callable", "chr", "dict", "divmod",
        "enumerate", "filter", "float", "frozenset", "getattr", "hasattr", "hash",
        "hex", "int", "isinstance", "issubclass", "iter", "len", "list", "map",
        "max", "min", "next", "oct", "ord", "pow", "range", "repr", "reversed",
        "round", "set", "slice", "sorted", "str", "sum", "tuple", "type", "zip",
        "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError", "AssertionError",
    ]
    import builtins as py_builtins

    out = {k: getattr(py_builtins, k) for k in allowed}

    def guarded_getattr(obj: Any, name: Any, *default: Any) -> Any:
        return getattr(obj, _check_attr_name(name), *default)

    def guarded_hasattr(obj: Any, name: Any) -> bool:
        return hasattr(obj, _check_attr_name(name))

    def guarded_dir(obj: Any = None) -> list[str]:
        if obj is None:
            return []
        return sorted(
            a
            for a in py_builtins.dir(obj)
            if not a.startswith("_") and a not in BLOCKED_ATTRS and a != "format"
        )

    out["getattr"] = guarded_getattr
    out["hasattr"] = guarded_hasattr
    out["dir"] = guarded_dir
    out["__import__"] = _safe_import
    out["_ka_type_tag"] = _ka_type_tag
    out["_ka_type_name"] = _ka_type_name
    out["_ka_obj_name"] = _ka_obj_name
    out["_ka_obj_doc"] = _ka_obj_doc
    return out


class BoundedWriter:
    """Truncates excessive program print output before it can overflow agent context."""

    def __init__(self, limit: int = MAX_STDOUT_CHARS) -> None:
        self.limit = int(limit)
        self._buf = io.StringIO()
        self._written = 0
        self.truncated = False

    def write(self, text: str) -> int:
        s = str(text)
        if self._written >= self.limit:
            self.truncated = True
            return len(s)
        rem = self.limit - self._written
        if len(s) > rem:
            self._buf.write(s[:rem])
            self._written = self.limit
            self.truncated = True
        else:
            self._buf.write(s)
            self._written += len(s)
        return len(s)

    def flush(self) -> None:
        return None

    def getvalue(self) -> str:
        val = self._buf.getvalue()
        if self.truncated:
            return val + "\n... [stdout truncated]"
        return val


def _format_fields_safe(template: str) -> bool:
    """True when a ``str.format`` template only uses positional/keyword fields without attribute traversal."""
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError:
        return False
    for _literal, field, spec, _conv in parsed:
        if field is not None and "." in field:
            return False
        if spec and "{" in spec and not _format_fields_safe(spec):
            return False
    return True


def validate_sandbox_ast(code: str, filename: str = "<program>") -> ast.Module:
    tree = ast.parse(code, filename=filename, mode="exec")
    tree = _SafeIntrospectionRewriter().visit(tree)
    ast.fix_missing_locations(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_") or attr in BLOCKED_ATTRS:
                raise ValueError(f"access to {attr!r} is forbidden in the sandbox")
            if attr == "format":
                recv = node.value
                if not (isinstance(recv, ast.Constant) and isinstance(recv.value, str) and _format_fields_safe(recv.value)):
                    raise ValueError("str.format is only allowed on literal templates without attribute fields; use f-strings")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"name {node.id!r} is forbidden in the sandbox")
    return tree


class Sandbox:
    """Persistent episode-local Python execution environment with bounded output."""

    def __init__(self, namespace: Mapping[str, Any]) -> None:
        self.globals: dict[str, Any] = {
            "__builtins__": _safe_builtins(),
            "math": SAFE_MATH,
            "np": SAFE_NP,
            "numpy": SAFE_NP,
            "json": SAFE_JSON,
        }
        self._protected_keys: set[str] = set(self.globals.keys()) | set(namespace.keys())
        self.globals.update(namespace)

    def is_protected(self, name: str) -> bool:
        return name in self._protected_keys

    def bind_function(self, name: str, fn: Callable[..., Any]) -> None:
        self.globals[name] = fn

    def unbind_names(self, names: set[str]) -> None:
        for name in names:
            if name not in self._protected_keys:
                self.globals.pop(name, None)

    def reset_user_state(self) -> None:
        for k in list(self.globals.keys()):
            if k not in self._protected_keys:
                del self.globals[k]

    def execute(self, code: str, *, filename: str = "<program>") -> dict[str, Any]:
        writer = BoundedWriter()

        def safe_print(*args: Any, sep: str = " ", end: str = "\n") -> None:
            writer.write(sep.join(str(a) for a in args) + end)

        prev_print = self.globals.get("print")
        self.globals["print"] = safe_print
        try:
            tree = validate_sandbox_ast(code, filename=filename)
            compiled = compile(tree, filename=filename, mode="exec")
            exec(compiled, self.globals, self.globals)
            return {
                "ok": True,
                "stop_reason": "completed",
                "stdout": writer.getvalue(),
                "error": None,
            }
        except EpisodeEnded as exc:
            return {
                "ok": False,
                "stop_reason": "episode_over",
                "stdout": writer.getvalue(),
                "error": {"type": "EpisodeEnded", "message": str(exc)},
            }
        except CheckpointFailed as exc:
            return {
                "ok": False,
                "stop_reason": "checkpoint_failed",
                "stdout": writer.getvalue(),
                "error": {"type": "CheckpointFailed", "message": str(exc)},
            }
        except Exception as exc:  # noqa: BLE001
            tb_lines = traceback.format_exception_only(type(exc), exc)
            return {
                "ok": False,
                "stop_reason": "exception",
                "stdout": writer.getvalue(),
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "summary": "".join(tb_lines).strip(),
                },
            }
        finally:
            if prev_print is not None:
                self.globals["print"] = prev_print
            else:
                self.globals.pop("print", None)


def safe_json_dumps(obj: Any) -> str:
    return json.dumps(json_safe(obj), ensure_ascii=False)
