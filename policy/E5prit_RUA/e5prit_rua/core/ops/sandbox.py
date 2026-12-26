"""Isolated Python execution sandbox and episode-scoped macro validation utilities."""

from __future__ import annotations

import ast as _ast
import builtins as _builtins
import collections as _collections
from dataclasses import dataclass, field
import functools as _functools
import hashlib as _hashlib
import inspect as _inspect
import io as _io
import itertools as _itertools
import json as _json
import math as _math
import re as _re
import statistics as _statistics
import string as _string
import traceback as _tb
import types as _types
from typing import Any, Callable, Mapping, Optional

import numpy as _np

from e5prit_rua.core.link.artifacts import TelemetryLogger, to_json_value

try:
    import cv2 as _raw_cv2  # type: ignore
except ImportError:
    _raw_cv2 = None

STDOUT_CHAR_CAP = 16_000
_MACRO_IDENT_RE = _re.compile(r"^[a-z][a-z0-9_]{1,48}$")

# Literal sets stay ast.literal_eval-compatible for static introspection.
MOTION_CALLS: set[str] = {
    "aim_wrist_camera", "compute_rod_threading_path", "strike_dynamic", "move_to",
    "drive_dual_arms", "grasp_and_lift", "lower_and_release", "mate_with_force_check",
    "home_arms", "pinch_vessel_rim", "position_overhead_view", "pour_around_spout",
    "probe_until_contact", "pull_back_tool", "ratchet_twist_axis", "safe_contact_release",
    "seat_with_wiggle", "sweep_on_surface", "transfer_bimanual", "turn_flat_bimanual",
    "wam_act",
}
DIRECTION_KEYWORDS: set[str] = {
    "axis", "dir_vec", "direction", "drive_dir", "line_dir_vec", "normal", "plane_nrm",
    "rot_axis", "spin_axis", "strike_dir", "tilt_axis_world",
}
POSITION_KEYWORDS: set[str] = {
    "anchor_m", "bowl_m", "center_m", "dst_pos_m", "entry_m", "focus_m", "focus_xyz",
    "from_m", "grip_m", "hole_m", "impact_m", "line_origin_m", "meet_m", "origin_m",
    "pivot_m", "plane_origin_m", "plane_ref_m", "pos_m", "rod_base_m", "rod_tip_m",
    "spout_m", "src_pos_m", "tcp_pos_m", "to_m", "x_ref_m", "xyz",
}
UNIT_AXIS_KEYWORDS = frozenset(DIRECTION_KEYWORDS)
COORD_KEYWORDS = frozenset(POSITION_KEYWORDS)

DENIED_ATTRS = frozenset({
    "ag_await", "ag_code", "ag_frame", "cell_contents", "cr_await", "cr_code", "cr_frame",
    "ctypes", "dump", "f_back", "f_builtins", "f_code", "f_globals", "f_locals", "f_trace",
    "format_map", "gi_code", "gi_frame", "gi_yieldfrom", "tb_frame", "tb_next", "tofile",
})
DENIED_NUMPY_NAMES = frozenset({
    "DataSource", "ctypeslib", "fromfile", "fromregex", "genfromtxt", "load", "loadtxt",
    "memmap", "save", "savez", "savez_compressed", "savetxt",
})
DENIED_CV2_NAMES = frozenset({
    "FileNode", "FileStorage", "VideoCapture", "VideoWriter", "createTrackbar", "data",
    "destroyAllWindows", "destroyWindow", "dnn", "getTrackbarPos", "haveImageReader",
    "haveImageWriter", "importlib", "imread", "imreadmulti", "imshow", "imwrite",
    "imwritemulti", "misc", "namedWindow", "os", "redirectError", "samples",
    "setMouseCallback", "startWindowThread", "sys", "utils", "waitKey", "waitKeyEx",
})
_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
    "frozenset", "hash", "int", "isinstance", "issubclass", "iter", "len", "list",
    "map", "max", "min", "next", "pow", "range", "repr", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "type", "zip",
    "AssertionError", "Exception", "IndexError", "KeyError", "RuntimeError", "TypeError", "ValueError",
)
_BLOCKING_STATUSES = frozenset({"blocked", "failed", "path_blocked", "support_unverified", "uncertain"})


def dump_safe_json(payload: Any) -> str:
    """Encode ``payload`` as UTF-8 JSON after normalizing NumPy and Path objects."""
    return _json.dumps(to_json_value(payload), ensure_ascii=False)


class MacroValidationError(ValueError):
    """Raised when an episode-scoped macro fails AST policy, naming, or compile validation."""


@dataclass
class EpisodeMacro:
    """Compiled episode-local callable along with provenance metadata and call statistics."""

    name: str
    version: int
    summary: str
    phases: list[str]
    invariants: list[str]
    verification_gates: list[str]
    code: str
    code_sha256: str
    fn: Callable[..., Any]
    helper_names: set[str] = field(default_factory=set)
    call_count: int = 0


def _check_attr_symbol(raw_name: Any) -> str:
    sym = str(raw_name)
    if sym.startswith("_") or sym in DENIED_ATTRS or sym == "format":
        raise AttributeError(f"sandbox blocks attribute {sym!r}")
    return sym


def _format_literal_is_safe(fmt_text: str) -> bool:
    try:
        entries = list(_string.Formatter().parse(fmt_text))
    except ValueError:
        return False
    for _, field_expr, sub_spec, _ in entries:
        if field_expr is not None and "." in field_expr:
            return False
        if sub_spec and "{" in sub_spec and not _format_literal_is_safe(sub_spec):
            return False
    return True


def check_sandbox_ast(source: str, filename: str = "<program>") -> _ast.Module:
    """Validate Python source AST against private attributes, dunders, and dynamic format()."""
    parsed = _ast.parse(source, filename=filename, mode="exec")
    for elem in _ast.walk(parsed):
        if isinstance(elem, _ast.Name) and elem.id.startswith("__"):
            raise ValueError(f"sandbox forbids identifier {elem.id!r}")
        if not isinstance(elem, _ast.Attribute):
            continue
        member = elem.attr
        if member.startswith("_") or member in DENIED_ATTRS:
            raise ValueError(f"sandbox forbids attribute access {member!r}")
        if member == "format":
            const_ok = isinstance(elem.value, _ast.Constant) and isinstance(elem.value.value, str)
            if not (const_ok and _format_literal_is_safe(elem.value.value)):
                raise ValueError("str.format requires a string literal without dotted field access")
    return parsed


class CappedStream:
    """String buffer capping retained output size and appending a truncation banner."""

    def __init__(self, limit: int = STDOUT_CHAR_CAP) -> None:
        self.limit = int(limit)
        self._sink = _io.StringIO()
        self._written = 0
        self.truncated = False

    def write(self, chunk: str) -> int:
        data = str(chunk)
        room = self.limit - self._written
        if room <= 0:
            self.truncated = True
            return len(data)
        clipped = data[:room]
        self._sink.write(clipped)
        self._written += len(clipped)
        if len(data) > room:
            self.truncated = True
        return len(data)

    def flush(self) -> None:
        pass

    def getvalue(self) -> str:
        body = self._sink.getvalue()
        return f"{body}\n... [stdout truncated]" if self.truncated else body


class ReadOnlyModule:
    """Attribute-filtering immutable view over an allowlisted Python module."""

    __slots__ = ("_mod", "_deny", "_submods", "_memo")

    def __init__(
        self,
        module: _types.ModuleType,
        *,
        blocked: frozenset[str] = frozenset(),
        children: Mapping[str, "ReadOnlyModule"] | None = None,
    ) -> None:
        object.__setattr__(self, "_mod", module)
        object.__setattr__(self, "_deny", frozenset(blocked))
        object.__setattr__(self, "_submods", dict(children or {}))
        object.__setattr__(self, "_memo", {})

    def __getattr__(self, key: str) -> Any:
        memo = object.__getattribute__(self, "_memo")
        if key in memo:
            return memo[key]
        mod = object.__getattribute__(self, "_mod")
        if key.startswith("_") or key in object.__getattribute__(self, "_deny"):
            raise AttributeError(f"{mod.__name__}.{key} is restricted in sandbox")
        val = getattr(mod, key)
        if isinstance(val, _types.ModuleType):
            proxy = object.__getattribute__(self, "_submods").get(key)
            if proxy is None:
                raise AttributeError(f"submodule {mod.__name__}.{key} is not exposed")
            val = proxy
        memo[key] = val
        return val

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError("immutable sandbox module proxy")

    def __delattr__(self, key: str) -> None:
        raise AttributeError("immutable sandbox module proxy")

    def __dir__(self) -> list[str]:
        mod = object.__getattribute__(self, "_mod")
        deny = object.__getattribute__(self, "_deny")
        submods = object.__getattribute__(self, "_submods")
        return sorted(
            sym for sym, obj in vars(mod).items()
            if not sym.startswith("_") and sym not in deny and (not isinstance(obj, _types.ModuleType) or sym in submods)
        )

    def __repr__(self) -> str:
        return f"<sandbox-ro {object.__getattribute__(self, '_mod').__name__}>"


_NP_VIEW = ReadOnlyModule(
    _np,
    blocked=DENIED_NUMPY_NAMES,
    children={
        sub: ReadOnlyModule(getattr(_np, sub))
        for sub in ("linalg", "random", "fft", "polynomial", "emath")
    },
)
_MATH_VIEW = ReadOnlyModule(_math)
_JSON_VIEW = ReadOnlyModule(_json)
_CV2_VIEW = ReadOnlyModule(_raw_cv2, blocked=DENIED_CV2_NAMES) if _raw_cv2 is not None else None

APPROVED_MODULES: dict[str, ReadOnlyModule] = {
    "collections": ReadOnlyModule(_collections),
    "functools": ReadOnlyModule(_functools),
    "itertools": ReadOnlyModule(_itertools),
    "json": _JSON_VIEW,
    "math": _MATH_VIEW,
    "np": _NP_VIEW,
    "numpy": _NP_VIEW,
    "statistics": ReadOnlyModule(_statistics),
}
if _CV2_VIEW is not None:
    APPROVED_MODULES["cv2"] = _CV2_VIEW


def _safe_importer(mod_name: str, g: Any = None, l: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    del g, l, fromlist
    if level != 0:
        raise ImportError("relative imports are disabled")
    root_pkg = str(mod_name).split(".", 1)[0]
    if root_pkg not in APPROVED_MODULES:
        raise ImportError(f"disallowed import {mod_name!r}; allowed={sorted(APPROVED_MODULES)}")
    return APPROVED_MODULES[root_pkg]


def _make_builtins() -> dict[str, Any]:
    env = {sym: getattr(_builtins, sym) for sym in _SAFE_BUILTIN_NAMES}

    def safe_get(target: Any, attr: Any, *fallback: Any) -> Any:
        return getattr(target, _check_attr_symbol(attr), *fallback)

    def safe_has(target: Any, attr: Any) -> bool:
        return hasattr(target, _check_attr_symbol(attr))

    env.update({"getattr": safe_get, "hasattr": safe_has, "__import__": _safe_importer})
    return env


class Sandbox:
    """Persistent single-episode namespace exposing read-only libraries and capped stdout."""

    def __init__(self, namespace: Mapping[str, Any]) -> None:
        base: dict[str, Any] = {
            "__builtins__": _make_builtins(),
            "math": _MATH_VIEW, "np": _NP_VIEW, "numpy": _NP_VIEW, "json": _JSON_VIEW,
        }
        if _CV2_VIEW is not None:
            base["cv2"] = _CV2_VIEW
        self._reserved: set[str] = set(base) | set(namespace)
        base.update(namespace)
        self.globals: dict[str, Any] = base

    def is_protected(self, name: str) -> bool:
        return name in self._reserved

    def bind_function(self, name: str, fn: Callable[..., Any]) -> None:
        self.globals[name] = fn

    def unbind_names(self, names: set[str]) -> None:
        for sym in names:
            if sym not in self._reserved:
                self.globals.pop(sym, None)

    def reset_user_state(self) -> None:
        for sym in [k for k in self.globals if k not in self._reserved]:
            self.globals.pop(sym, None)

    def execute(self, code: str, *, filename: str = "<program>") -> dict[str, Any]:
        """Parse, compile, and run ``code`` within the episode's sandboxed global scope."""
        # Deferred imports prevent cycles with engine.bootstrap loading ops.registry.
        from e5prit_rua.core.engine.motion_exec import SessionTerminated
        from e5prit_rua.core.engine.world_state import MilestoneError

        sink = CappedStream()

        def sink_print(*items: Any, sep: str = " ", end: str = "\n") -> None:
            sink.write(sep.join(str(x) for x in items) + end)

        saved_print = self.globals.get("print")
        self.globals["print"] = sink_print
        try:
            parsed = check_sandbox_ast(code, filename=filename)
            exec(compile(parsed, filename=filename, mode="exec"), self.globals, self.globals)
            return {"ok": True, "stop_reason": "completed", "stdout": sink.getvalue(), "error": None}
        except (SessionTerminated, MilestoneError) as stop_exc:
            tag = "episode_over" if isinstance(stop_exc, SessionTerminated) else "checkpoint_failed"
            return {
                "ok": False, "stop_reason": tag, "stdout": sink.getvalue(),
                "error": {"type": type(stop_exc).__name__, "message": str(stop_exc)},
            }
        except Exception as exc:  # noqa: BLE001
            line = "".join(_tb.format_exception_only(type(exc), exc)).strip()
            return {
                "ok": False, "stop_reason": "exception", "stdout": sink.getvalue(),
                "error": {"type": type(exc).__name__, "message": str(exc), "summary": line},
            }
        finally:
            if saved_print is None:
                self.globals.pop("print", None)
            else:
                self.globals["print"] = saved_print


def _parse_numeric_triplet(node: _ast.AST) -> Optional[tuple[float, float, float]]:
    if not isinstance(node, (_ast.List, _ast.Tuple)) or len(node.elts) != 3:
        return None
    nums: list[float] = []
    for elt in node.elts:
        if isinstance(elt, _ast.Constant) and isinstance(elt.value, (int, float)) and not isinstance(elt.value, bool):
            nums.append(float(elt.value))
        elif (
            isinstance(elt, _ast.UnaryOp) and isinstance(elt.op, (_ast.UAdd, _ast.USub))
            and isinstance(elt.operand, _ast.Constant) and isinstance(elt.operand.value, (int, float))
            and not isinstance(elt.operand.value, bool)
        ):
            mag = float(elt.operand.value)
            nums.append(-mag if isinstance(elt.op, _ast.USub) else mag)
        else:
            return None
    return (nums[0], nums[1], nums[2])


def _looks_unit_axis(vec: tuple[float, float, float]) -> bool:
    norm = _math.hypot(vec[0], vec[1], vec[2])
    return abs(norm - 1.0) <= 0.05 and all(abs(c) <= 1.01 for c in vec)


_STATIC_MOTION_PARAMS: dict[str, tuple[str, ...]] = {
    "aim_wrist_camera": ("side", "focus_m"),
    "compute_rod_threading_path": ("grip_m", "hole_m", "rod_tip_m", "rod_base_m"),
    "strike_dynamic": ("side", "impact_m"),
    "move_to": ("side", "pos_m"),
    "drive_dual_arms": ("left_cmd", "right_cmd"),
    "grasp_and_lift": ("side", "pos_m"),
    "lower_and_release": ("side", "pos_m"),
    "mate_with_force_check": ("side", "entry_m"),
    "pinch_vessel_rim": ("side", "center_m", "rim_radius_m"),
    "position_overhead_view": ("side", "focus_m"),
    "pour_around_spout": ("side", "spout_m", "bowl_m"),
    "probe_until_contact": ("side", "dir_vec", "max_travel_m"),
    "ratchet_twist_axis": ("side", "pivot_m"),
    "seat_with_wiggle": ("side", "drive_dir", "travel_m"),
    "sweep_on_surface": ("side", "from_m", "to_m"),
    "transfer_bimanual": ("src_side", "dst_side", "meet_m"),
    "turn_flat_bimanual": ("center_m", "delta_deg"),
    "wam_act": ("task_hint",),
}


class _MacroGlobals(dict):
    """Private macro globals holding validated imports/constants and falling back to sandbox globals."""

    def __init__(self, base: dict[str, Any], private: Mapping[str, Any]) -> None:
        super().__init__(private)
        self._base = base

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key) or key in self._base

    def __getitem__(self, key: str) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        return self._base[key]

    def get(self, key: str, default: Any = None) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        return self._base.get(key, default)


def _is_inert_ast(node: _ast.AST) -> bool:
    if isinstance(node, _ast.Constant):
        return True
    if isinstance(node, _ast.UnaryOp) and isinstance(node.op, (_ast.UAdd, _ast.USub)):
        return isinstance(node.operand, _ast.Constant) and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool)
    if isinstance(node, (_ast.List, _ast.Tuple, _ast.Set)):
        return all(_is_inert_ast(elt) for elt in node.elts)
    if isinstance(node, _ast.Dict):
        return all(k is not None and _is_inert_ast(k) and _is_inert_ast(v) for k, v in zip(node.keys, node.values))
    return False


def _inspect_spec_expr(node: _ast.AST, call_name: str, arg_label: str) -> None:
    if isinstance(node, _ast.Dict):
        for k_node, v_node in zip(node.keys, node.values):
            if isinstance(k_node, _ast.Constant) and isinstance(k_node.value, str) and k_node.value in COORD_KEYWORDS:
                triplet = _parse_numeric_triplet(v_node)
                if triplet is not None:
                    raise MacroValidationError(
                        f"literal 3D coordinate {triplet} in {call_name}({arg_label}[{k_node.value!r}]); pass measured values"
                    )
            elif isinstance(v_node, (_ast.Dict, _ast.Call)):
                _inspect_spec_expr(v_node, call_name, arg_label)
    elif isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id == "dict":
        for kw in node.keywords:
            if kw.arg in COORD_KEYWORDS:
                triplet = _parse_numeric_triplet(kw.value)
                if triplet is not None:
                    raise MacroValidationError(
                        f"literal 3D coordinate {triplet} in {call_name}({arg_label}=dict({kw.arg}=...)); pass measured values"
                    )
            elif isinstance(kw.value, (_ast.Dict, _ast.Call)):
                _inspect_spec_expr(kw.value, call_name, arg_label)


def _param_name_for_index(call_name: str, idx: int, signatures: Mapping[str, _inspect.Signature]) -> Optional[str]:
    sig = signatures.get(call_name)
    if sig is not None:
        pos_params = [
            p.name for p in sig.parameters.values()
            if p.kind in (_inspect.Parameter.POSITIONAL_ONLY, _inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if idx < len(pos_params):
            return pos_params[idx]
    fallback = _STATIC_MOTION_PARAMS.get(call_name, ())
    return fallback[idx] if idx < len(fallback) else None


def _check_macro_calls(tree: _ast.Module, signatures: Mapping[str, _inspect.Signature] | None = None) -> None:
    sig_map = signatures or {}
    for node in _ast.walk(tree):
        if not isinstance(node, _ast.Call):
            continue
        target = node.func.id if isinstance(node.func, _ast.Name) else (node.func.attr if isinstance(node.func, _ast.Attribute) else "")
        if target not in MOTION_CALLS:
            continue
        for kw in node.keywords:
            arg_name = kw.arg
            if arg_name in ("left_cmd", "right_cmd"):
                _inspect_spec_expr(kw.value, target, arg_name)
                continue
            if arg_name in UNIT_AXIS_KEYWORDS:
                continue
            triplet = _parse_numeric_triplet(kw.value)
            if triplet is not None and (arg_name in COORD_KEYWORDS or not _looks_unit_axis(triplet)):
                raise MacroValidationError(f"literal 3D coordinate {triplet} in {target}({arg_name}=...); pass measured values")
        for idx, pos_arg in enumerate(node.args):
            param_name = _param_name_for_index(target, idx, sig_map)
            if param_name in ("left_cmd", "right_cmd"):
                _inspect_spec_expr(pos_arg, target, param_name)
                continue
            if param_name in UNIT_AXIS_KEYWORDS:
                continue
            triplet = _parse_numeric_triplet(pos_arg)
            if triplet is not None and (param_name in COORD_KEYWORDS or not _looks_unit_axis(triplet)):
                raise MacroValidationError(f"literal 3D coordinate {triplet} in {target}() arg {idx}; pass measured values")


def _check_func_header_inert(stmt: _ast.FunctionDef) -> None:
    if stmt.decorator_list:
        raise MacroValidationError(f"decorators are disallowed on episode macro function {stmt.name!r}")
    for d_node in stmt.args.defaults:
        if not _is_inert_ast(d_node):
            raise MacroValidationError(f"non-literal default expression in macro function {stmt.name!r}")
    for kd_node in stmt.args.kw_defaults:
        if kd_node is not None and not _is_inert_ast(kd_node):
            raise MacroValidationError(f"non-literal keyword default in macro function {stmt.name!r}")
    all_args = [*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs]
    if stmt.args.vararg is not None:
        all_args.append(stmt.args.vararg)
    if stmt.args.kwarg is not None:
        all_args.append(stmt.args.kwarg)
    for arg in all_args:
        if arg.annotation is not None and not _is_inert_ast(arg.annotation):
            raise MacroValidationError(f"non-literal annotation in macro function {stmt.name!r}")
    if stmt.returns is not None and not _is_inert_ast(stmt.returns):
        raise MacroValidationError(f"non-literal return annotation in macro function {stmt.name!r}")


def _validate_macro_tree(
    tree: _ast.Module,
    entry: str,
    *,
    is_protected: Callable[[str], bool] | None = None,
    signatures: Mapping[str, _inspect.Signature] | None = None,
) -> None:
    protected = is_protected or (lambda _s: False)
    funcs: dict[str, _ast.FunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, _ast.FunctionDef):
            _check_func_header_inert(stmt)
            funcs[stmt.name] = stmt
        elif isinstance(stmt, (_ast.Import, _ast.ImportFrom)):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if protected(bound):
                    raise MacroValidationError(f"macro import would shadow protected name {bound!r}")
        elif isinstance(stmt, _ast.Expr) and isinstance(stmt.value, _ast.Constant) and isinstance(stmt.value.value, str):
            continue
        elif isinstance(stmt, _ast.Assign):
            if not all(isinstance(t, _ast.Name) for t in stmt.targets):
                raise MacroValidationError("macros may only assign simple top-level names")
            for t in stmt.targets:
                if isinstance(t, _ast.Name) and protected(t.id):
                    raise MacroValidationError(f"macro constant would shadow protected name {t.id!r}")
            if not _is_inert_ast(stmt.value):
                raise MacroValidationError("macro top-level assignments must be inert literals")
            triplet = _parse_numeric_triplet(stmt.value)
            if triplet is not None and not _looks_unit_axis(triplet):
                raise MacroValidationError("macros may not define literal 3D world-position constants")
        else:
            raise MacroValidationError(f"disallowed top-level statement {type(stmt).__name__} in episode macro")

    if entry not in funcs:
        raise MacroValidationError(f"missing entry function {entry!r} in macro source")
    sig = funcs[entry].args
    if (len(sig.args) + len(sig.kwonlyargs) + int(sig.vararg is not None)) < 1:
        raise MacroValidationError(f"entry function {entry!r} requires at least one parameter")
    _check_macro_calls(tree, signatures=signatures)


class MacroValidator:
    """Checks, compiles, registers, audits, and purges episode-scoped Python helper macros."""

    def __init__(self, sandbox: Sandbox, recorder: Optional[TelemetryLogger] = None) -> None:
        self.sandbox = sandbox
        self.recorder = recorder
        self._registry: dict[str, EpisodeMacro] = {}
        self._bound: set[str] = set()

    def get(self, name: str) -> Optional[EpisodeMacro]:
        return self._registry.get(str(name).strip())

    def names(self) -> list[str]:
        return sorted(self._registry)

    def clear(self) -> None:
        self.sandbox.unbind_names(self._bound)
        self._bound.clear()
        self._registry.clear()

    def _collect_signatures(self) -> dict[str, _inspect.Signature]:
        sigs: dict[str, _inspect.Signature] = {}
        for name in MOTION_CALLS:
            fn = self.sandbox.globals.get(name)
            if callable(fn):
                try:
                    sigs[name] = _inspect.signature(fn)
                except (TypeError, ValueError):
                    pass
        return sigs

    def _rebind_functions(
        self, tree: _ast.Module, scope: dict[str, Any], seed_keys: set[str],
    ) -> dict[str, _types.FunctionType]:
        private_bindings = {
            k: v for k, v in scope.items() if k != "__builtins__" and (k not in seed_keys)
        }
        macro_globals = _MacroGlobals(self.sandbox.globals, private_bindings)
        out: dict[str, _types.FunctionType] = {}
        for stmt in tree.body:
            if not isinstance(stmt, _ast.FunctionDef):
                continue
            raw_fn = scope.get(stmt.name)
            if not isinstance(raw_fn, _types.FunctionType):
                raise MacroValidationError(f"{stmt.name!r} failed to compile as a function")
            clone = _types.FunctionType(
                raw_fn.__code__, macro_globals,
                name=raw_fn.__name__, argdefs=raw_fn.__defaults__, closure=raw_fn.__closure__,
            )
            clone.__kwdefaults__ = raw_fn.__kwdefaults__
            clone.__doc__ = raw_fn.__doc__
            out[stmt.name] = clone
            macro_globals[stmt.name] = clone
        return out

    def register(
        self,
        *,
        name: str,
        summary: str,
        phases: list[str],
        invariants: list[str],
        verification_gates: list[str],
        code: str,
    ) -> dict[str, Any]:
        """Validate AST safety and bind a reusable parameterized macro for the current episode."""
        key = str(name).strip()
        if not _MACRO_IDENT_RE.fullmatch(key):
            raise MacroValidationError("macro name must match ^[a-z][a-z0-9_]{1,48}$")
        if not str(summary).strip() or not phases or not invariants or not verification_gates:
            raise MacroValidationError("summary, phases, invariants, and verification_gates must all be non-empty")

        tag = f"<episode_macro:{key}>"
        parsed = check_sandbox_ast(code, filename=tag)
        _validate_macro_tree(
            parsed, key,
            is_protected=self.sandbox.is_protected,
            signatures=self._collect_signatures(),
        )
        shadowed = sorted(s.name for s in parsed.body if isinstance(s, _ast.FunctionDef) and self.sandbox.is_protected(s.name))
        if shadowed:
            raise MacroValidationError(f"macro would shadow protected SDK callables: {shadowed}")

        stage: dict[str, Any] = {"__builtins__": _make_builtins()}
        for mod_name in ("math", "np", "numpy", "json", "cv2"):
            mod_obj = APPROVED_MODULES.get(mod_name)
            if mod_obj is not None:
                stage[mod_name] = mod_obj
        seed_keys = set(stage)
        try:
            exec(compile(parsed, filename=tag, mode="exec"), stage, stage)
        except Exception as err:
            raise MacroValidationError(f"failed compiling macro {key!r}: {err}") from err

        bound_map = self._rebind_functions(parsed, stage, seed_keys)
        prev = self._registry.get(key)
        rev = 1 if prev is None else prev.version + 1
        sha = _hashlib.sha256(code.encode("utf-8")).hexdigest()
        target_fn = bound_map[key]

        def metered(*args: Any, **kwargs: Any) -> Any:
            rec = self._registry.get(key)
            if rec is not None:
                rec.call_count += 1
            reply = target_fn(*args, **kwargs)
            if self.recorder is not None:
                st = reply.get("status") if isinstance(reply, dict) else None
                passed = (st not in _BLOCKING_STATUSES) if isinstance(reply, dict) else True
                self.recorder.record_episode_skill({
                    "event": "skill_call", "name": key, "version": rev,
                    "code_sha256": sha, "status": st, "ok": bool(passed),
                })
            return reply

        metered.__name__ = key
        metered.__doc__ = target_fn.__doc__

        for sym, fn_obj in bound_map.items():
            self.sandbox.bind_function(sym, metered if sym == key else fn_obj)
            self._bound.add(sym)

        helpers = set(bound_map) - {key}
        entry = EpisodeMacro(
            name=key, version=rev, summary=str(summary).strip(),
            phases=[str(p) for p in phases], invariants=[str(i) for i in invariants],
            verification_gates=[str(g) for g in verification_gates],
            code=code, code_sha256=sha, fn=metered, helper_names=helpers,
        )
        self._registry[key] = entry
        if self.recorder is not None:
            self.recorder.record_episode_skill({
                "event": "skill_registered", "name": key, "version": rev, "summary": entry.summary,
                "phases": entry.phases, "invariants": entry.invariants,
                "verification_gates": entry.verification_gates, "code_sha256": sha, "code": code,
            })
        return {"status": "registered", "name": key, "version": rev, "code_sha256": sha, "helpers": sorted(helpers)}
