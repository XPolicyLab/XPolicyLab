"""Durable static smoke checks across HarnessTree programs and core modules.

Catches high-confidence structural bugs without requiring simulator or GPU assets:
- Syntax / compile validity and core module importability
- Selector-to-program completeness
- Scope-aware tuple-return arity vs tuple-unpack mismatches (same-module & cross-module)
- List-of-tuples ``for a, b in fn():`` unpack mismatches
- Call-signature mismatches (same-module helpers, ``skill_helpers.*``, ``robo.*``, ``self.*``)
- Scope-aware undefined names (accounting for ``episode_runner`` injected globals & ``global``)
- Classic pitfalls: duplicate top-level defs, bare ``except:``, ``assert (a, b)``,
  duplicate literal dict keys, and ``%``-format argument count mismatches.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import re
import unittest
from pathlib import Path

from XPolicyLab.policy.HarnessTree import robot_api, selector, skill_helpers

POLICY_ROOT = Path(__file__).resolve().parents[1]
PROGRAMS_DIR = POLICY_ROOT / "programs"
SCRIPTS_DIR = POLICY_ROOT / "scripts"

# Runtime globals injected into program scripts by episode_runner.run_episode().
INJECTED_PROGRAM_GLOBALS = frozenset(
    {
        "__name__",
        "__file__",
        "robo",
        "skill_helpers",
        "math",
        "time",
        "cv2",
        "np",
        "numpy",
        "display",
        "log",
    }
)
BUILTINS = frozenset(dir(builtins)) | frozenset(
    {"__name__", "__file__", "__doc__", "__package__", "__spec__", "__builtins__"}
)
PCT_SPEC_RE = re.compile(
    r"%(?:\([^)]+\))?[#0\- +]?(?:\*|\d+)?(?:\.(?:\*|\d+))?[hlL]?([diouxXeEfFgGcrsa%])"
)


def _program_files() -> list[Path]:
    return sorted(PROGRAMS_DIR.glob("*.py"))


def _core_files() -> list[Path]:
    return sorted(POLICY_ROOT.glob("*.py")) + sorted(SCRIPTS_DIR.glob("*.py"))


def _direct_returns(fn: ast.FunctionDef) -> list[ast.Return]:
    """Return ``ast.Return`` nodes owned directly by ``fn`` (ignoring nested defs/lambdas)."""
    out: list[ast.Return] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.Return):
            out.append(node)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in fn.body:
        visit(stmt)
    return out


def _fn_return_info(fn: ast.FunctionDef) -> dict[str, object]:
    tuple_arities: set[int] = set()
    other_returns: list[str] = []
    has_starred = False
    for ret in _direct_returns(fn):
        val = ret.value
        if val is None or (isinstance(val, ast.Constant) and val.value is None):
            continue
        if isinstance(val, ast.Tuple):
            if any(isinstance(e, ast.Starred) for e in val.elts):
                has_starred = True
            else:
                tuple_arities.add(len(val.elts))
        else:
            other_returns.append(type(val).__name__)
    return {
        "tuple_arities": tuple_arities,
        "other_returns": other_returns,
        "has_starred": has_starred,
    }


def _fn_signature(fn: ast.FunctionDef) -> dict[str, object]:
    args = fn.args
    posonly = [a.arg for a in args.posonlyargs]
    regular = [a.arg for a in args.args]
    kwonly = [a.arg for a in args.kwonlyargs]
    total_pos = len(posonly) + len(regular)
    return {
        "all_pos": posonly + regular,
        "min_pos": total_pos - len(args.defaults),
        "max_pos": None if args.vararg else total_pos,
        "has_kwarg": args.kwarg is not None,
        "req_kwonly": {
            a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None
        },
        "valid_kw": set(regular) | set(kwonly),
    }


def _check_call_sig(call: ast.Call, sig: dict[str, object], *, is_method: bool = False) -> list[str]:
    has_star = any(isinstance(a, ast.Starred) for a in call.args)
    has_kwstar = any(k.arg is None for k in call.keywords)
    n_pos = len(call.args) + (1 if is_method else 0)
    kw_names = [k.arg for k in call.keywords if k.arg is not None]
    errs: list[str] = []
    max_pos = sig["max_pos"]
    all_pos: list[str] = sig["all_pos"]  # type: ignore[assignment]
    if not has_star and max_pos is not None and n_pos > max_pos:  # type: ignore[operator]
        errs.append(f"too many positional args ({n_pos} > {max_pos})")
    if not has_kwstar and not sig["has_kwarg"]:
        valid_kw: set[str] = sig["valid_kw"]  # type: ignore[assignment]
        for kw in kw_names:
            if kw not in valid_kw:
                errs.append(f"unexpected keyword arg {kw!r}")
    if not has_star:
        bound_pos = set(all_pos[:n_pos])
        for kw in kw_names:
            if kw in bound_pos:
                errs.append(f"multiple values for arg {kw!r}")
    if not has_star and not has_kwstar:
        bound = set(all_pos[:n_pos]) | set(kw_names)
        min_pos: int = sig["min_pos"]  # type: ignore[assignment]
        req_kwonly: set[str] = sig["req_kwonly"]  # type: ignore[assignment]
        missing_pos = [p for p in all_pos[:min_pos] if p not in bound]
        missing_kw = sorted(k for k in req_kwonly if k not in bound)
        if missing_pos:
            errs.append(f"missing required positional arg(s): {missing_pos}")
        if missing_kw:
            errs.append(f"missing required kwonly arg(s): {missing_kw}")
    return errs


def _collect_targets(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _collect_targets(elt, out)
    elif isinstance(node, ast.Starred):
        _collect_targets(node.value, out)


def _core_module_exports() -> dict[str, dict[str, tuple[dict[str, object], dict[str, object]]]]:
    exports: dict[str, dict[str, tuple[dict[str, object], dict[str, object]]]] = {}
    for path in _core_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        mod = path.stem
        exports[mod] = {
            node.name: (_fn_signature(node), _fn_return_info(node))
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
    return exports


def _robo_instance_attrs() -> set[str]:
    attrs = set(dir(robot_api.HarnessRobot))
    tree = ast.parse(Path(robot_api.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "HarnessRobot":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "self"
                ):
                    attrs.add(sub.attr)
    return attrs


def scan_source(
    source: str,
    filename: str = "<memory>",
    *,
    is_program: bool = False,
    core_exports: dict[str, dict[str, tuple[dict[str, object], dict[str, object]]]] | None = None,
    robo_attrs: set[str] | None = None,
) -> list[str]:
    """Run high-confidence static checks on a single Python module's source."""
    tree = ast.parse(source, filename=filename)
    exports = core_exports if core_exports is not None else {}
    issues: list[str] = []

    # 1. Duplicate top-level definitions
    top_defs: dict[str, ast.AST] = {}
    dup_top: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in top_defs:
                dup_top.add(node.name)
                issues.append(
                    f"{filename}:{node.lineno}: duplicate top-level def {node.name!r}"
                )
            top_defs[node.name] = node

    top_fn_ret: dict[str, dict[str, object]] = {}
    top_fn_sig: dict[str, dict[str, object]] = {}
    top_fn_list_arity: dict[str, int] = {}
    for name, node in top_defs.items():
        if isinstance(node, ast.FunctionDef) and name not in dup_top:
            top_fn_ret[name] = _fn_return_info(node)
            top_fn_sig[name] = _fn_signature(node)
            # Detect functions returning a list populated exclusively with K-tuples
            non_none = [
                r.value
                for r in _direct_returns(node)
                if r.value is not None
                and not (isinstance(r.value, ast.Constant) and r.value.value is None)
            ]
            if len(non_none) == 1 and isinstance(non_none[0], ast.Name):
                ret_var = non_none[0].id
                app_arities: set[int] = set()
                other_app = False
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == ret_var
                        and sub.func.attr == "append"
                        and len(sub.args) == 1
                    ):
                        a0 = sub.args[0]
                        if isinstance(a0, ast.Tuple) and not any(
                            isinstance(e, ast.Starred) for e in a0.elts
                        ):
                            app_arities.add(len(a0.elts))
                        else:
                            other_app = True
                if len(app_arities) == 1 and not other_app:
                    top_fn_list_arity[name] = next(iter(app_arities))

    imported_attrs: dict[str, tuple[str, str]] = {}
    imported_mods: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[-1]
            if mod in exports:
                for alias in node.names:
                    imported_attrs[alias.asname or alias.name] = (mod, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[-1]
                if mod in exports:
                    imported_mods[alias.asname or alias.name] = mod
    if is_program and "skill_helpers" in exports:
        imported_mods["skill_helpers"] = "skill_helpers"

    # 2. Scope-aware unpack arity, call signature, bare except, assert tuple, dict keys, % format
    def walk_scope(
        body: list[ast.stmt],
        local_ret: dict[str, dict[str, object]],
        local_sig: dict[str, dict[str, object]],
    ) -> None:
        cur_ret = dict(local_ret)
        cur_sig = dict(local_sig)
        for stmt in body:
            if isinstance(stmt, ast.FunctionDef):
                cur_ret[stmt.name] = _fn_return_info(stmt)
                cur_sig[stmt.name] = _fn_signature(stmt)

        def visit(node: ast.AST) -> None:
            if isinstance(node, ast.FunctionDef):
                walk_scope(node.body, cur_ret, cur_sig)
                return
            if isinstance(node, ast.ClassDef):
                methods = {
                    s.name: _fn_signature(s)
                    for s in node.body
                    if isinstance(s, ast.FunctionDef)
                }
                for s in node.body:
                    if isinstance(s, ast.FunctionDef):
                        walk_scope(s.body, cur_ret, cur_sig)
                        for sub in ast.walk(s):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Attribute)
                                and isinstance(sub.func.value, ast.Name)
                                and sub.func.value.id == "self"
                                and sub.func.attr in methods
                            ):
                                for err in _check_call_sig(
                                    sub, methods[sub.func.attr], is_method=True
                                ):
                                    issues.append(
                                        f"{filename}:{sub.lineno}: {node.name}.{sub.func.attr}(): {err}"
                                    )
                return
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                issues.append(f"{filename}:{node.lineno}: bare except:")
            if isinstance(node, ast.Assert) and isinstance(node.test, ast.Tuple) and node.test.elts:
                issues.append(f"{filename}:{node.lineno}: assert on non-empty tuple is always True")
            if isinstance(node, ast.Dict):
                seen_keys: set[tuple[type, object]] = set()
                for k in node.keys:
                    if isinstance(k, ast.Constant):
                        key_id = (type(k.value), k.value)
                        if key_id in seen_keys:
                            issues.append(f"{filename}:{node.lineno}: duplicate dict key {k.value!r}")
                        seen_keys.add(key_id)
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Mod)
                and isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, str)
            ):
                fmt = node.left.value
                specs = [m for m in PCT_SPEC_RE.finditer(fmt) if m.group(1) != "%"]
                if not any("(" in m.group(0) or "*" in m.group(0) for m in specs):
                    expected = len(specs)
                    if isinstance(node.right, ast.Tuple) and len(node.right.elts) != expected:
                        issues.append(
                            f"{filename}:{node.lineno}: format expects {expected} args, got {len(node.right.elts)}"
                        )
                    elif expected > 1 and isinstance(node.right, ast.Constant):
                        issues.append(
                            f"{filename}:{node.lineno}: format expects {expected} args, got scalar constant"
                        )

            if isinstance(node, ast.Call):
                sig: dict[str, object] | None = None
                cname = ""
                if isinstance(node.func, ast.Name):
                    if node.func.id in cur_sig:
                        sig = cur_sig[node.func.id]
                        cname = node.func.id
                    elif node.func.id in imported_attrs:
                        m, a = imported_attrs[node.func.id]
                        if a in exports.get(m, {}):
                            sig = exports[m][a][0]
                            cname = f"{m}.{a}"
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    m = imported_mods.get(node.func.value.id)
                    if m and node.func.attr in exports.get(m, {}):
                        sig = exports[m][node.func.attr][0]
                        cname = f"{m}.{node.func.attr}"
                if sig is not None:
                    for err in _check_call_sig(node, sig):
                        issues.append(f"{filename}:{node.lineno}: {cname}(): {err}")

                # Live API signature check for robo.* and skill_helpers.* in programs
                if (
                    is_program
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ("robo", "skill_helpers")
                ):
                    prefix = node.func.value.id
                    attr = node.func.attr
                    if prefix == "robo" and robo_attrs is not None and attr not in robo_attrs:
                        issues.append(f"{filename}:{node.lineno}: unknown robo.{attr}")
                    elif prefix == "skill_helpers" and not hasattr(skill_helpers, attr):
                        issues.append(f"{filename}:{node.lineno}: unknown skill_helpers.{attr}")
                    else:
                        target_fn = (
                            getattr(robot_api.HarnessRobot, attr, None)
                            if prefix == "robo"
                            else getattr(skill_helpers, attr, None)
                        )
                        if callable(target_fn):
                            has_star = any(isinstance(a, ast.Starred) for a in node.args)
                            has_kwstar = any(k.arg is None for k in node.keywords)
                            if not has_star and not has_kwstar:
                                try:
                                    dummy_args = ([None] if prefix == "robo" else []) + [None] * len(node.args)
                                    dummy_kw = {k.arg: None for k in node.keywords if k.arg is not None}
                                    inspect.signature(target_fn).bind(*dummy_args, **dummy_kw)
                                except TypeError as exc:
                                    issues.append(f"{filename}:{node.lineno}: {prefix}.{attr}(): {exc}")

            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                call = node.value
                rinfo: dict[str, object] | None = None
                cname = ""
                if isinstance(call.func, ast.Name):
                    if call.func.id in cur_ret:
                        rinfo = cur_ret[call.func.id]
                        cname = call.func.id
                    elif call.func.id in imported_attrs:
                        m, a = imported_attrs[call.func.id]
                        if a in exports.get(m, {}):
                            rinfo = exports[m][a][1]
                            cname = f"{m}.{a}"
                elif isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                    m = imported_mods.get(call.func.value.id)
                    if m and call.func.attr in exports.get(m, {}):
                        rinfo = exports[m][call.func.attr][1]
                        cname = f"{m}.{call.func.attr}"
                if rinfo is not None and not rinfo["has_starred"]:
                    arities: set[int] = rinfo["tuple_arities"]  # type: ignore[assignment]
                    others: list[str] = rinfo["other_returns"]  # type: ignore[assignment]
                    if arities and not others:
                        for tgt in node.targets:
                            if isinstance(tgt, (ast.Tuple, ast.List)) and not any(
                                isinstance(e, ast.Starred) for e in tgt.elts
                            ):
                                if len(tgt.elts) not in arities:
                                    issues.append(
                                        f"{filename}:{node.lineno}: {cname}() unpacked as {len(tgt.elts)}, returns {sorted(arities)}"
                                    )

            if (
                isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id in top_fn_list_arity
                and isinstance(node.target, (ast.Tuple, ast.List))
                and not any(isinstance(e, ast.Starred) for e in node.target.elts)
            ):
                expected = top_fn_list_arity[node.iter.func.id]
                if len(node.target.elts) != expected:
                    issues.append(
                        f"{filename}:{node.lineno}: for ({len(node.target.elts)} vars) in {node.iter.func.id}() returning {expected}-tuples"
                    )

            for child in ast.iter_child_nodes(node):
                visit(child)

        for stmt in body:
            visit(stmt)

    walk_scope(tree.body, top_fn_ret, top_fn_sig)

    # 3. Scope-aware undefined-name check (honoring module-level bindings and `global` decls)
    global_decls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            global_decls.update(node.names)

    def gather_bound(stmts: list[ast.stmt]) -> tuple[set[str], set[str]]:
        bound: set[str] = set()
        gdecl: set[str] = set()
        ndecl: set[str] = set()

        def walk_defs(nd: ast.AST) -> None:
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(nd.name)
                return
            if isinstance(nd, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for sub in ast.walk(nd):
                    if isinstance(sub, ast.NamedExpr):
                        bound.add(sub.target.id)
                return
            if isinstance(nd, ast.Global):
                gdecl.update(nd.names)
                return
            if isinstance(nd, ast.Nonlocal):
                ndecl.update(nd.names)
                return
            if isinstance(nd, ast.Import):
                for a in nd.names:
                    bound.add((a.asname or a.name).split(".")[0])
                return
            if isinstance(nd, ast.ImportFrom):
                for a in nd.names:
                    bound.add("*" if a.name == "*" else (a.asname or a.name))
                return
            if isinstance(nd, ast.Assign):
                for t in nd.targets:
                    _collect_targets(t, bound)
            elif isinstance(nd, ast.AnnAssign) and nd.target is not None:
                _collect_targets(nd.target, bound)
            elif isinstance(nd, ast.AugAssign):
                _collect_targets(nd.target, bound)
            elif isinstance(nd, ast.NamedExpr):
                bound.add(nd.target.id)
            elif isinstance(nd, (ast.For, ast.AsyncFor)):
                _collect_targets(nd.target, bound)
            elif isinstance(nd, (ast.With, ast.AsyncWith)):
                for item in nd.items:
                    if item.optional_vars:
                        _collect_targets(item.optional_vars, bound)
            elif isinstance(nd, ast.ExceptHandler) and nd.name:
                bound.add(nd.name)
            for c in ast.iter_child_nodes(nd):
                walk_defs(c)

        for s in stmts:
            walk_defs(s)
        return bound - gdecl - ndecl, gdecl

    mod_bound, _ = gather_bound(tree.body)
    has_star_import = "*" in mod_bound
    base_scope = set(BUILTINS) | mod_bound | global_decls | (
        set(INJECTED_PROGRAM_GLOBALS) if is_program else set()
    )

    def check_names(node: ast.AST | None, scopes: list[set[str]]) -> None:
        if node is None:
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and not has_star_import:
                if not any(node.id in s for s in scopes):
                    issues.append(f"{filename}:{node.lineno}: undefined name {node.id!r}")
            return
        if isinstance(node, ast.Lambda):
            lb = {a.arg for a in (node.args.posonlyargs + node.args.args + node.args.kwonlyargs)}
            if node.args.vararg:
                lb.add(node.args.vararg.arg)
            if node.args.kwarg:
                lb.add(node.args.kwarg.arg)
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x]:
                check_names(d, scopes)
            check_names(node.body, scopes + [lb])
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            cur = list(scopes)
            for idx, gen in enumerate(node.generators):
                check_names(gen.iter, scopes if idx == 0 else cur)
                gb: set[str] = set()
                _collect_targets(gen.target, gb)
                cur.append(gb)
                for cond in gen.ifs:
                    check_names(cond, cur)
            if isinstance(node, ast.DictComp):
                check_names(node.key, cur)
                check_names(node.value, cur)
            else:
                check_names(node.elt, cur)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                check_names(dec, scopes)
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x]:
                check_names(d, scopes)
            fb = {a.arg for a in (node.args.posonlyargs + node.args.args + node.args.kwonlyargs)}
            if node.args.vararg:
                fb.add(node.args.vararg.arg)
            if node.args.kwarg:
                fb.add(node.args.kwarg.arg)
            body_bound, gdecl = gather_bound(node.body)
            inner_scopes = scopes + [fb | body_bound | gdecl]
            for s in node.body:
                check_names(s, inner_scopes)
            return
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                check_names(dec, scopes)
            for b in node.bases:
                check_names(b, scopes)
            for kw in node.keywords:
                check_names(kw.value, scopes)
            cbound, _ = gather_bound(node.body)
            for s in node.body:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    check_names(s, scopes)
                else:
                    check_names(s, scopes + [cbound])
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                check_names(node.value, scopes)
            if not isinstance(node.target, ast.Name):
                check_names(node.target, scopes)
            return
        for c in ast.iter_child_nodes(node):
            check_names(c, scopes)

    for stmt in tree.body:
        check_names(stmt, [base_scope])

    return issues


class ProgramStaticSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.core_exports = _core_module_exports()
        cls.robo_attrs = _robo_instance_attrs()

    def test_all_policy_python_files_compile(self) -> None:
        py_files = sorted(POLICY_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 70)
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            compile(source, str(path), "exec")

    def test_all_core_modules_import_cleanly(self) -> None:
        core_mods = sorted(POLICY_ROOT.glob("*.py"))
        self.assertGreaterEqual(len(core_mods), 15)
        for path in core_mods:
            modname = (
                "policy.HarnessTree"
                if path.name == "__init__.py"
                else f"policy.HarnessTree.{path.stem}"
            )
            importlib.import_module(modname)

    def test_selector_specs_all_have_program_files(self) -> None:
        self.assertGreaterEqual(len(selector.SKILL_SPECS), 42)
        missing = [
            spec.skill_id
            for spec in selector.SKILL_SPECS
            if not (PROGRAMS_DIR / f"{spec.skill_id}.py").is_file()
        ]
        self.assertEqual(missing, [], f"missing program files for selector specs: {missing}")

    def test_all_programs_pass_static_smoke(self) -> None:
        programs = _program_files()
        self.assertGreaterEqual(len(programs), 54)
        all_issues: list[str] = []
        for path in programs:
            all_issues.extend(
                scan_source(
                    path.read_text(encoding="utf-8"),
                    str(path.relative_to(POLICY_ROOT)),
                    is_program=True,
                    core_exports=self.core_exports,
                    robo_attrs=self.robo_attrs,
                )
            )
        self.assertEqual(all_issues, [], "\n".join(all_issues))

    def test_all_core_modules_pass_static_smoke(self) -> None:
        core_files = _core_files()
        self.assertGreaterEqual(len(core_files), 15)
        all_issues: list[str] = []
        for path in core_files:
            all_issues.extend(
                scan_source(
                    path.read_text(encoding="utf-8"),
                    str(path.relative_to(POLICY_ROOT)),
                    is_program=False,
                    core_exports=self.core_exports,
                    robo_attrs=self.robo_attrs,
                )
            )
        self.assertEqual(all_issues, [], "\n".join(all_issues))

    def test_scanner_catches_real_bug_classes_and_ignores_nested_returns(self) -> None:
        bad_unpack = (
            "def overview():\n"
            "    return 1, 2, 3\n"
            "def recover():\n"
            "    a, b, c, d = overview()\n"
        )
        self.assertTrue(
            any("unpacked as 4, returns [3]" in m for m in scan_source(bad_unpack, "bad_unpack.py"))
        )

        # Nested inner 4-tuple return must not fool outer 5-tuple return (plug_in_charger:fit_slots pattern)
        nested_ok = (
            "def fit_slots():\n"
            "    def scores():\n"
            "        return 1, 2, 3, 4\n"
            "    a, b, c, d = scores()\n"
            "    return a, b, c, d, 5\n"
            "x, y, z, s, m = fit_slots()\n"
        )
        self.assertEqual(scan_source(nested_ok, "nested_ok.py"), [])

        bad_sig = (
            "def helper(a, b):\n"
            "    return a + b\n"
            "x = helper(1, 2, 3)\n"
        )
        self.assertTrue(any("too many positional args" in m for m in scan_source(bad_sig, "bad_sig.py")))

        bad_undef = "def f():\n    return nonexistent_var + 1\n"
        self.assertTrue(any("undefined name 'nonexistent_var'" in m for m in scan_source(bad_undef, "bad_undef.py")))

        bad_except = "try:\n    x = 1\nexcept:\n    pass\n"
        self.assertTrue(any("bare except" in m for m in scan_source(bad_except, "bad_except.py")))

        bad_fmt = "s = '%s %s' % (1,)\n"
        self.assertTrue(any("format expects 2 args, got 1" in m for m in scan_source(bad_fmt, "bad_fmt.py")))


if __name__ == "__main__":
    unittest.main()
