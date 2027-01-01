"""What a cell may reach.  Cells run inside the policy process: these are language-level guards only.

Python in the same process cannot be sealed.  The guards take away the convenient ways out of the ``robot`` object (imports,
files, introspection, library functions that read files) and refuse a cell that names them; they are NOT an operating-system
boundary.  Run the policy server under an account or container that cannot read what the model must not see.

Names are closed twice: in the cell's text (an attribute, an import, a bare name or a string, see ``check_cell``) and when the
cell's getattr, hasattr, setattr, delattr and vars meet them at run time, so a name the cell puts together from pieces is refused
too.  At run time every dunder name outside a short list of plain values and protocol methods is refused.  What reads an attribute without the builtin getattr is closed by name
(ATTRIBUTE_ROUTES); str.format reads the attributes its fields name, so it is open on a string literal only, whose fields are checked.

Writes are checked as the cell runs: every attribute store and delete in a cell's code (``a.b = v``, ``a.b += v``, ``del a.b``,
also in for and with targets), every ``__setattr__`` and ``__delattr__`` it reaches, and setattr and delattr go through _Writes,
which refuses a module, a class or function not defined in a cell, any other callable of a class not defined in a cell, the robot,
and a few library objects that the library shares (see _store_refused).  A store, delete or mutating method call whose target is
reached through an attribute of such an owner (``json.decoder.BACKSLASH[k] = v``) is refused too, and so is a module's private
attribute.  The checks are bound into the compiled code (``compiled``), not looked up by name, so a cell cannot replace them.

exec, eval and compile check whatever source they are given (also a bytearray or a syntax tree), run a namespace without builtins
with the cell's, and compile() answers with a handle (_Compiled), never a code object a cell could rebuild with replace().
"""

from __future__ import annotations

import _string
import ast
import builtins
import dataclasses
import enum
import functools
import os
import secrets
import sys
import time
import types
import weakref
from pathlib import Path

import numpy as np

IMPORTABLE = frozenset("""abc bisect cmath collections colorsys contextlib copy cv2 dataclasses datetime decimal enum fractions
functools heapq itertools json math numbers numpy operator pprint random re statistics string textwrap time typing""".split())

#: never readable: as an attribute, as a bare name, or inside a string
INSIDE_PYTHON = frozenset("""__globals__ __code__ __closure__ __func__ __self__ __subclasses__ __builtins__ __loader__ __spec__
__import__ __wrapped__ __reduce__ __reduce_ex__ __mro__ __bases__ __base__ __traceback__ __context__ __cause__ tb_frame tb_next
f_back f_globals f_locals f_builtins f_code gi_frame gi_code cr_frame ag_frame""".split())
#: never readable as an attribute: what reads (or writes) an attribute without the builtin getattr, and what a function keeps
ATTRIBUTE_ROUTES = frozenset("""__getattribute__ __getattr__ __get__ __set__ __delete__ __objclass__ __getstate__ __setstate__
__defaults__ __kwdefaults__ __annotations__ cell_contents""".split())
#: never readable as an attribute
OUTSIDE = frozenset("""os _os sys _sys subprocess builtins _builtins importlib ctypes ctypeslib socket threading _thread posix
shutil pathlib inspect gc pickle tempfile linecache tokenize runpy imread imwrite imreadmulti imwritemulti VideoCapture VideoWriter
FileStorage fromfile tofile memmap loadtxt genfromtxt savetxt savez savez_compressed DataSource fromregex attrgetter
methodcaller Formatter get_type_hints ForwardRef _evaluate _eval_type singledispatch singledispatchmethod
_convert_ global_enum f2py distutils bltns io codecs copyreg warnings platform CodeType cr_code ag_code dispatch_table
set_string_function set_numeric_ops""".split())  # bltns: enum's name for the builtins module; io, codecs: open(); CodeType,
# cr_code, ag_code: code objects; copyreg, dispatch_table: pickle's reducers; set_string_function, set_numeric_ops: numpy calls
# what they are given with every array it prints or adds
CLOSED = INSIDE_PYTHON | ATTRIBUTE_ROUTES | OUTSIDE
_FORMATTING = ("format", "format_map")  #: of str: they read the attributes their fields name
#: functools' own, which read any attribute they are told to: a cell gets _update_wrapper and _wraps in their place (_Writes.swap)
_SWAPPED = ("wraps", "update_wrapper")
#: builtins that a class pattern with one positional sub-pattern matches as a whole (int(x) is int() as x)
_MATCH_SELF = frozenset("bool bytearray bytes dict float frozenset int list set str tuple".split())
#: the dunder names getattr, hasattr, setattr and delattr still take in a cell: plain values and protocol methods
HARMLESS_DUNDERS = frozenset(
    "__name__ __qualname__ __doc__ __module__ __slots__"  # plain strings or names
    " __class__"  # what type(x) gives
    " __len__ __iter__ __next__ __getitem__ __setitem__ __contains__ __call__"  # container and call protocol
    " __enter__ __exit__"  # with-statement protocol
    " __eq__ __ne__ __lt__ __le__ __gt__ __ge__ __hash__ __bool__"  # comparison and truth
    " __add__ __sub__ __mul__ __truediv__ __neg__ __abs__"  # arithmetic
    " __array__ __array_interface__"  # numpy's array protocol
    " __float__ __int__ __index__"  # number conversion
    " __repr__ __str__ __format__".split())  # text forms
_FILE_CALLS = ("load", "save")  #: of numpy; the words are common otherwise
_REMOVED = ("exit", "quit", "help", "breakpoint", "input", "copyright", "credits", "license", "__loader__", "__spec__")
_CELL = "__cell__"  #: the __name__ of a cell's namespace, so the __module__ of what a cell defines
_LIBRARY = "cells may not change the robot software or a library"
#: methods that change a list, dict or set in place: refused on one reached through an attribute of a module or class (_Writes.held)
_MUTATORS = frozenset("append extend insert remove pop popitem clear update setdefault add discard sort reverse __setitem__ "
                      "__delitem__".split())


class CellGuardError(ImportError):
    pass


class CellRefused(Exception):
    """A cell names something that cells may not reach; it does not run."""


def _closed(name: str) -> bool:
    """Whether a cell may not fetch the attribute ``name`` by a name it computes: every dunder name and every closed name."""
    return (name.startswith("__") and name.endswith("__")) or name in CLOSED or name in _FORMATTING


def _refused_at_run_time(name: str) -> bool:
    """What the cell's getattr, hasattr, setattr and delattr refuse: the closed names, format and format_map, and every dunder
    name outside HARMLESS_DUNDERS (the name they see is whole, however the cell put it together)."""
    return name in CLOSED or name in _FORMATTING or (name.startswith("__") and name.endswith("__") and name not in HARMLESS_DUNDERS)


def _format_reads(text: str):
    """The attribute names the fields of a format string read ({0.name}, {key[0].name}, also inside a field's format spec)."""
    try:
        for _, field, spec, _ in _string.formatter_parser(text):
            if field is not None:
                yield from (key for is_attribute, key in _string.formatter_field_name_split(field)[1] if is_attribute)
            if spec:
                yield from _format_reads(spec)
    except ValueError:  # not a format string; format() refuses it too
        return


def _names_in(node: ast.AST):
    """The closed names a syntax node uses."""
    if isinstance(node, ast.Attribute):
        owner = node.value.id if isinstance(node.value, ast.Name) else None
        if node.attr in CLOSED:
            yield node.attr
        elif node.attr in _FORMATTING:  # open on a string literal only, and then only for fields that read open names
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                yield from (name for name in _format_reads(node.value.value) if _closed(name))
            else:
                yield node.attr
        elif owner == "robot" and node.attr.startswith("_"):
            yield "robot." + node.attr
        elif owner in ("np", "numpy") and node.attr in _FILE_CALLS:
            yield f"{owner}.{node.attr}"
    elif isinstance(node, ast.Name):
        if node.id in INSIDE_PYTHON:
            yield node.id
    elif isinstance(node, ast.ImportFrom):
        from_numpy = (node.module or "").split(".")[0] == "numpy"
        yield from (part for part in (node.module or "").split(".") if part.startswith("_") and node.module != "__future__")
        for alias in node.names:
            if alias.name in CLOSED or (alias.name.startswith("_") and node.module != "__future__"):  # a module's private state
                yield alias.name
            elif from_numpy and alias.name in _FILE_CALLS:
                yield "numpy." + alias.name
    elif isinstance(node, ast.Import):  # a private module is closed in the text only: numpy's own C code imports them with __import__
        for alias in node.names:
            yield from (part for part in alias.name.split(".") if part in OUTSIDE or part.startswith("_"))
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield from (name for name in INSIDE_PYTHON if name in node.value)


def _self_match(node: ast.MatchClass) -> bool:
    """C(x) or C(_) of a builtin that matches itself: the rewrite makes it C() as x, which reads no attribute."""
    sub = node.patterns
    return (isinstance(node.cls, ast.Name) and node.cls.id in _MATCH_SELF and len(sub) == 1 and isinstance(sub[0], ast.MatchAs)
            and sub[0].pattern is None)


def _pattern_reads(node: ast.AST):
    """The names a match pattern reads with Python's own getattr, which no run-time check sees: a class pattern's keywords and
    the attributes of its class and of value patterns (``case C(name=p)``, ``case mod.C()``, ``case x.y``).  They are held to the
    run-time rule of getattr, and may not be private either (whose they are is not known here).  A positional sub-pattern reads
    the names the class's __match_args__ gives when the subject is an instance, and a cell can make both anything (a class of its
    own, an ABC that registers a host type, a metaclass whose __instancecheck__ says yes, int rebound): refused, but for
    _self_match."""
    def refused(name):
        return _refused_at_run_time(name) or name.startswith("_") or name in _SWAPPED
    if isinstance(node, ast.MatchClass):
        yield from (name for name in node.kwd_attrs if refused(name))
        if node.patterns and not _self_match(node):
            yield f"positional sub-patterns of {ast.unparse(node.cls)}(...)"
        expressions = [node.cls]
    elif isinstance(node, ast.MatchValue):
        expressions = [node.value]
    elif isinstance(node, ast.MatchMapping):
        expressions = node.keys
    else:
        return
    for expression in expressions:
        yield from (part.attr for part in ast.walk(expression) if isinstance(part, ast.Attribute) and refused(part.attr))


def closed_names(tree: ast.AST) -> list[str]:
    return list(dict.fromkeys(name for node in ast.walk(tree) for name in (*_names_in(node), *_pattern_reads(node))))


def check_cell(tree: ast.AST) -> None:
    names = closed_names(tree)
    if names:
        raise CellRefused("CellGuardError: these are off limits in a cell: " + ", ".join(names))


# -- the builtins of a cell ------------------------------------------------------------------------------
def _sleep(seconds):
    """time.sleep in short pieces, so that the watchdog can stop a cell that sleeps."""
    if seconds < 0:
        raise ValueError("sleep length must be non-negative")
    end = time.monotonic() + float(seconds)
    while (left := end - time.monotonic()) > 0:
        time.sleep(min(left, 0.2))


cell_time = types.ModuleType("time")
cell_time.__dict__.update({name: value for name, value in vars(time).items() if not name.startswith("__")}, sleep=_sleep)


def _cell_code(obj) -> bool:
    """Whether ``obj`` is a cell's own: a function it defined, a class it defined, or an instance of one."""
    if isinstance(obj, types.FunctionType):
        return obj.__module__ == _CELL
    return _cell_made(obj) if isinstance(obj, type) else _cell_made(type(obj))


_TEXTS = ("__module__", "__name__", "__qualname__", "__doc__")  #: what a wrapper takes from what is not a cell's own


def _wrapper_names(assigned, updated):
    """functools' own names only (WRAPPER_ASSIGNMENTS, WRAPPER_UPDATES): any other could be a closed attribute."""
    assigned, updated = tuple(_plain(name) for name in assigned), tuple(_plain(name) for name in updated)
    for name in (*assigned, *updated):
        if name not in (*functools.WRAPPER_ASSIGNMENTS, *functools.WRAPPER_UPDATES):
            raise AttributeError(f"{name!r} is off limits in a cell")
    return assigned, updated


def _update_wrapper(wrapper, wrapped, assigned=functools.WRAPPER_ASSIGNMENTS, updated=functools.WRAPPER_UPDATES):
    assigned, updated = _wrapper_names(assigned, updated)
    if not _cell_code(wrapper):
        raise AttributeError(_LIBRARY)
    own = _cell_code(wrapped)  # of anything else only its names and docstring, as plain text
    for name in assigned:
        if own or name in _TEXTS:
            try:
                value = getattr(wrapped, name)
            except AttributeError:
                continue
            if own or value is None or type(value) is str:
                setattr(wrapper, name, value)
    if own:
        for name in updated:
            getattr(wrapper, name).update(getattr(wrapped, name, {}))
    wrapper.__wrapped__ = wrapped  # a cell cannot read __wrapped__ (INSIDE_PYTHON)
    return wrapper


def _wraps(wrapped, assigned=functools.WRAPPER_ASSIGNMENTS, updated=functools.WRAPPER_UPDATES):
    assigned, updated = _wrapper_names(assigned, updated)

    def decorating(wrapper):
        return _update_wrapper(wrapper, wrapped, assigned, updated)
    return decorating


for _safe, _real in ((_update_wrapper, functools.update_wrapper), (_wraps, functools.wraps)):
    _safe.__name__, _safe.__qualname__, _safe.__doc__, _safe.__module__ = _real.__name__, _real.__qualname__, _real.__doc__, "functools"
#: id -> (functools' own, the cell's): what a cell is given in place of functools.wraps and update_wrapper, however it reaches them
_SAFE = {id(real): (real, safe) for real, safe in ((functools.update_wrapper, _update_wrapper), (functools.wraps, _wraps))}


def _safe(value):
    swap = _SAFE.get(id(value))
    return swap[1] if swap is not None and swap[0] is value else value


#: what ``import functools`` gives a cell: functools with _wraps and _update_wrapper (the module itself, reached through another
#: module, gives them too: _Writes.swap, getattr and vars)
cell_functools = types.ModuleType("functools")
cell_functools.__dict__.update({name: _safe(value) for name, value in vars(functools).items() if not name.startswith("__")})


def _plain(name):
    """A str as a plain str: a subclass of str could answer the checks one way and the lookup another."""
    return str.__getitem__(name, slice(None)) if isinstance(name, str) else name


def _cell_import(name, globals=None, locals=None, fromlist=(), level=0):
    name, fromlist = _plain(name), tuple(_plain(part) for part in fromlist or ())
    package = name.partition(".")[0]
    if level or package not in IMPORTABLE or any(part in OUTSIDE for part in (*name.split("."), *fromlist)):
        raise CellGuardError(f"cells cannot import '{name}'; the importable modules are: {', '.join(sorted(IMPORTABLE))}")
    if name == "functools":
        return cell_functools
    return cell_time if package == "time" else builtins.__import__(name, globals, locals, fromlist, level)


def _workspace_path(root: Path, file) -> Path:
    """The resolved path of ``file`` below ``root``; PermissionError for a descriptor or a path that leads out."""
    if isinstance(file, int):
        raise PermissionError("open() in a cell takes a bare file name from the workspace, nothing more")
    path = (root / os.fspath(file)).resolve()
    if path.is_relative_to(root):
        return path
    raise PermissionError(f"that path leaves the workspace ({root}); a cell can open files only there")


def _open_in(workspace: Path):
    root = workspace.resolve()

    def cell_open(file, mode="r", *args, **kwargs):  # the name and signature are what help(open) shows in a cell
        return builtins.open(_workspace_path(root, file), mode, *args, **kwargs)

    return cell_open


def _check_name(owner, name):
    """``name`` as a plain str; AttributeError if a cell may not reach it: also a private name of the robot or of a module."""
    name = _plain(name)
    if name == "__dict__" and not isinstance(owner, type) and _cell_made(type(owner)):  # of an instance of a cell's class
        return name
    if isinstance(name, str) and (_refused_at_run_time(name) or (name.startswith("_") and (
            type(owner).__name__ == "Robot" or isinstance(owner, types.ModuleType)))):
        raise AttributeError(f"{name!r} is off limits in a cell")
    return name


# -- writes ------------------------------------------------------------------------------------------------
_class_dict = type.__dict__["__dict__"].__get__  # a class's own dict, whatever its metaclass says


#: id -> weak reference, of the classes found to be a cell's; an entry goes when its class does, before another can take the id
_CELL_CLASSES: dict[int, weakref.ref] = {}


def _known(cls) -> bool:
    found = _CELL_CLASSES.get(id(cls))
    return found is not None and found() is cls


def _cell_made(cls) -> bool:
    """Whether the class ``cls`` was defined in a cell: the __module__ in its own dict.  A class takes the __name__ of the code
    that defines it, and a cell cannot change the dict of a class it did not define, so no other class can carry the cell's."""
    if _known(cls):
        return True
    if _class_dict(cls).get("__module__") == _CELL:
        key = id(cls)
        _CELL_CLASSES[key] = weakref.ref(cls, lambda _, key=key: _CELL_CLASSES.pop(key, None))
        return True
    return False


def _is_robot(obj) -> bool:
    package = __package__.rpartition(".")[0]
    return type(obj).__name__ == "Robot" and type(obj).__module__.startswith(package + ".")


#: library objects the library hands out to everyone, the host too (np.finfo caches one per type; the index tricks, a library
#: enum's members and a dataclass's fields are one object each), so a cell may not change them
_SHARED = (np.finfo, np.iinfo, enum.Enum, dataclasses.Field, *{type(trick) for trick in (np.r_, np.c_, np.s_, np.index_exp, np.mgrid,
                                                                                         np.ogrid)})


def _store_refused(obj, name: str) -> bool:
    """Whether a cell may not store or delete the attribute ``name`` of ``obj``, nor change what it holds (name ""): a module,
    a class or function not defined in a cell, any other callable not of a cell's class (a library or host function), the robot,
    a shared library object (_SHARED), and the class of anything not of a cell's class.  Instances, the cell's own and the
    library's (an array, its flags, a SimpleNamespace), are open otherwise."""
    cls = type(obj)
    if _cell_made(cls):
        return False
    if isinstance(obj, types.ModuleType) or _is_robot(obj):
        return True
    if isinstance(obj, type):
        return not _cell_made(obj)
    if isinstance(obj, types.FunctionType):
        return obj.__module__ != _CELL
    return callable(obj) or name == "__class__" or isinstance(obj, _SHARED)


class _Writes:
    """The checks a cell's code calls (see ``compiled``): each returns what it is given, or raises."""
    __slots__ = ()

    @staticmethod
    def store(obj, name):
        """``obj`` of ``obj.name = v``, ``obj.name += v`` and ``del obj.name``."""
        cls = type(obj)
        found = _CELL_CLASSES.get(id(cls))  # _known, inline: an instance of a cell's class is the usual case
        if found is not None and found() is cls:
            return obj
        if _store_refused(obj, name):
            raise AttributeError(_LIBRARY)
        return obj

    @staticmethod
    def owner(obj, name):
        """``obj`` of an attribute read on the way to a store or delete (``obj.name[k] = v``, ``obj.name.x = v``)."""
        cls = type(obj)
        found = _CELL_CLASSES.get(id(cls))
        if found is not None and found() is cls:
            return obj
        if _store_refused(obj, ""):
            raise AttributeError(_LIBRARY)
        return obj

    @staticmethod
    def held(obj, name):
        """``obj.name`` before a method that changes it in place (``obj.name.update(...)``): refused when a module, a library
        class or function, or the robot holds it and it is a value (a dict, a list ...), not a module, class or function."""
        value = getattr(obj, name)
        if not _known(type(obj)) and _store_refused(obj, "") and not (isinstance(value, (types.ModuleType, type)) or callable(value)):
            raise AttributeError(_LIBRARY)
        return value

    @staticmethod
    def instance_dict(obj, name):
        """``obj.__dict__``: the dict of an instance of a cell's class; of anything else (a class, a module, a function, a library
        or host object) refused, as getattr refuses it."""
        if isinstance(obj, type) or not _cell_made(type(obj)):
            raise AttributeError("'__dict__' is off limits in a cell")
        return obj.__dict__

    @staticmethod
    def swap(obj, name):
        """``obj.wraps`` and ``obj.update_wrapper``: functools' own come as the cell's (_SAFE)."""
        return _safe(getattr(obj, name))

    @staticmethod
    def private(obj, name):
        """``obj`` of ``obj._name``: refused on a module, whose private attributes hold the library's own state."""
        if isinstance(obj, types.ModuleType):
            raise AttributeError(f"{name!r} is off limits in a cell")
        return obj

    @staticmethod
    def route(obj, name):
        """``obj.__setattr__`` and ``obj.__delattr__``: the method, checked as a store when it is called."""
        method = getattr(obj, name)
        bound = getattr(method, "__self__", None) if not isinstance(method, types.FunctionType) else None

        def checked(*args, **kwargs):
            target, rest = (bound, args) if bound is not None else (args[0] if args else None, args[1:])
            if rest:
                _check_name(target, rest[0])
                if _store_refused(target, _plain(rest[0])):
                    raise AttributeError(_LIBRARY)
            return method(*args, **kwargs)

        checked.__name__, checked.__qualname__ = name, getattr(method, "__qualname__", name)
        checked.__doc__ = method.__doc__
        return checked


_WRITES = _Writes()
_TOKEN = f"\x00cell-writes-{secrets.token_hex(16)}"  #: stands in the compiled code for _WRITES until _bind puts it there


class _Rewrite(ast.NodeTransformer):
    """Attribute stores and deletes, the attributes read on their way, the receivers of mutating methods, private attributes and
    __setattr__ / __delattr__ wrapped in calls of _Writes; every new node takes the place (line, columns) of the one it wraps."""

    def __init__(self):
        self.count = 0

    def _check(self, method: str, node: ast.expr, name: str) -> ast.Call:
        self.count += 1
        call = ast.Call(ast.Attribute(ast.Constant(_TOKEN), method, ast.Load()), [node, ast.Constant(name)], [])
        for part in (call, call.func, call.func.value, call.args[1]):
            ast.copy_location(part, node)
        return call

    def _chain(self, node: ast.expr) -> ast.expr:
        """``node`` with an owner check on every object an attribute is read from, down its chain of attributes and subscripts."""
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            node.value = self._check("owner", self._chain(node.value), node.attr)
        elif isinstance(node, ast.Subscript):
            node.value = self._chain(node.value)
        return node

    def visit_Attribute(self, node: ast.Attribute):
        self.generic_visit(node)
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            node.value = self._check("store", self._chain(node.value), node.attr)
        elif node.attr in ("__setattr__", "__delattr__"):
            return self._check("route", node.value, node.attr)
        elif node.attr == "__dict__":
            return self._check("instance_dict", node.value, node.attr)
        elif node.attr in _SWAPPED:
            return self._check("swap", node.value, node.attr)
        elif node.attr.startswith("_") and not node.attr.startswith("__"):
            node.value = self._check("private", node.value, node.attr)
        return node

    # patterns: their names and attributes are checked in the text (_pattern_reads), and the compiler takes only names and
    # attribute lookups there, so only their sub-patterns are visited
    def visit_MatchValue(self, node: ast.MatchValue):
        return node

    def visit_MatchMapping(self, node: ast.MatchMapping):
        node.patterns = [self.visit(pattern) for pattern in node.patterns]
        return node

    def visit_MatchClass(self, node: ast.MatchClass):
        node.patterns = [self.visit(pattern) for pattern in node.patterns]
        node.kwd_patterns = [self.visit(pattern) for pattern in node.kwd_patterns]
        if node.patterns:  # C(x) / C(_) of a builtin that matches itself (_self_match; check_cell refused any other): C() as x
            capture, node.patterns = node.patterns[0].name, []
            if capture is not None:
                return ast.copy_location(ast.MatchAs(pattern=node, name=capture), node)
        return node

    def visit_Subscript(self, node: ast.Subscript):
        self.generic_visit(node)
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            node.value = self._chain(node.value)
        return node

    def _held(self, node: ast.expr) -> ast.expr:
        """``node``, the receiver of a mutating method, with every attribute read down its chain checked by _Writes.held."""
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            node.value = self._held(node.value)
            if not (node.attr.startswith("__") and not node.attr.endswith("__")):  # a private name the compiler mangles stays
                return self._check("held", node.value, node.attr)
        elif isinstance(node, ast.Subscript):
            node.value = self._held(node.value)
        return node

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
            node.func.value = self._held(node.func.value)
        return node


def _bind(code: types.CodeType) -> types.CodeType:
    consts = tuple(_WRITES if type(c) is str and c == _TOKEN else _bind(c) if isinstance(c, types.CodeType) else c for c in code.co_consts)
    return code.replace(co_consts=consts)


def compiled(tree: ast.AST, filename, mode: str, flags: int = 0, dont_inherit: bool = False, optimize: int = -1) -> types.CodeType:
    """A cell's checked syntax tree compiled, its writes going through _Writes (the tree is changed in place).  Compiled here, the
    code inherits this module's future flags, as the runner's own compile did."""
    rewrite = _Rewrite()
    rewrite.visit(tree)
    code = compile(tree, filename, mode, flags, dont_inherit, optimize)
    return _bind(code) if rewrite.count else code


def _getattr(obj, name, *default):
    return _safe(getattr(obj, _check_name(obj, name), *default))


def _hasattr(obj, name):
    return hasattr(obj, _check_name(obj, name))


def _setattr(obj, name, value):
    name = _check_name(obj, name)
    if _store_refused(obj, name):
        raise AttributeError(_LIBRARY)
    return setattr(obj, name, value)


def _delattr(obj, name):
    name = _check_name(obj, name)
    if _store_refused(obj, name):
        raise AttributeError(_LIBRARY)
    return delattr(obj, name)


# vars(): of a class or a module (whose dict holds what the attribute checks refuse) a copy without the closed names (of a module
# also without its private names), of any other object its own dict unless that holds a closed name too.  No docstring: help(vars)
# in a cell shows the signature only.
def _vars(*obj):
    if not obj:
        return sys._getframe(1).f_locals
    found = vars(*obj)
    private = isinstance(obj[0], types.ModuleType)
    if isinstance(obj[0], type) or private or any(isinstance(name, str) and _closed(name) for name in found):
        return {name: _safe(value) for name, value in found.items()
                if not (isinstance(name, str) and (_closed(name) or private and name.startswith("_")))}
    return found


def _callers_scope(globals, locals):
    """The namespaces exec and eval run in; a namespace without builtins gets the cell's (Python would give it the real ones)."""
    caller = sys._getframe(2)
    scope = caller.f_globals if globals is None else globals
    if globals is None and locals is None:
        locals = caller.f_locals
    if isinstance(scope, dict) and "__builtins__" not in scope:
        scope["__builtins__"] = caller.f_builtins
    return scope, scope if locals is None else locals


_CODES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class _Compiled:
    """What compile() gives a cell: exec() and eval() run it, and it shows as the code object.  The code object itself stays out
    of the cell's reach: its replace() would make code that the guard never saw."""
    __slots__ = ("__weakref__",)

    def __repr__(self):
        return repr(_CODES[self])


def _source(source):
    """A source exec, eval and compile check: str and bytes as they are, the code of compile()'s answer, any other buffer
    (bytearray, memoryview) as bytes, which Python would run unchecked otherwise; anything else as it is, for Python to refuse."""
    if isinstance(source, str):
        return _plain(source)
    if isinstance(source, _Compiled):
        return _CODES[source]
    if not isinstance(source, (bytes, ast.AST)):
        try:
            return bytes(memoryview(source))
        except TypeError:
            return source
    return bytes(source) if isinstance(source, bytes) else source


def _exec(source, globals=None, locals=None, /):
    source = _source(source)
    if isinstance(source, (str, bytes)):
        tree = ast.parse(source)
        check_cell(tree)
        source = compiled(tree, "<string>", "exec")
    return exec(source, *_callers_scope(globals, locals))  # noqa: S102


def _eval(source, globals=None, locals=None, /):
    source = _source(source)
    if isinstance(source, (str, bytes)):
        check_cell(ast.parse(source.strip() if isinstance(source, str) else source, mode="eval"))
        source = compiled(ast.parse(source.lstrip(" \t" if isinstance(source, str) else b" \t"), "<string>", "eval"), "<string>", "eval")
    return eval(source, *_callers_scope(globals, locals))  # noqa: S307


# compile() of a cell: a syntax tree is checked as its text (ast.unparse), for which it is read once (a node of a class the cell
# defined could answer the check one way and the compiler another); the code comes back as a _Compiled.  No docstring, as the
# other builtins it replaces: help(compile) in a cell shows the signature only.
def _compile(source, filename, mode, flags=0, dont_inherit=False, optimize=-1):
    source = _source(source)
    if isinstance(source, ast.AST) and not flags & ast.PyCF_ONLY_AST:
        source = ast.unparse(source)
    if isinstance(source, (str, bytes)):
        check_cell(ast.parse(source, mode="exec" if mode == "single" else mode))
    elif isinstance(source, ast.AST):
        check_cell(source)
    if flags & ast.PyCF_ONLY_AST or not isinstance(source, (str, bytes)):
        return compile(source, filename, mode, flags, dont_inherit, optimize)
    tree = compile(source, filename, mode, flags | ast.PyCF_ONLY_AST, dont_inherit, optimize)
    handle = _Compiled()
    _CODES[handle] = compiled(tree, filename, mode, flags, dont_inherit, optimize)
    return handle


def builtins_for(workspace: Path) -> dict:
    """The builtins of the cells that work in ``workspace``."""
    out = {name: value for name, value in vars(builtins).items() if name not in _REMOVED}
    return {**out, "__import__": _cell_import, "open": _open_in(workspace), "getattr": _getattr, "hasattr": _hasattr, "setattr": _setattr,
            "delattr": _delattr, "vars": _vars, "exec": _exec, "eval": _eval, "compile": _compile}
