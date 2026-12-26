"""Episode-local parameterized skill compiler with AST coordinate guards and private audit logging.

Key guarantees:
1. Requires parameterized functions (at least 1 argument) so skills accept live measured poses.
2. AST guard blocks hardcoded 3D world-coordinate literals in motion calls while explicitly
   ALLOWING unit direction/axis/normal vectors (e.g. ``axis=(0, 0, -1)``).
3. Supports late-bound helper calls and live sandbox global binding with atomic rollback.
4. Always writes complete skill source + SHA-256 into host-private audit logs
   (inaccessible to the agent container) and destroys all in-memory skills at episode end.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import math
import re
import types
from typing import Any, Callable, Optional

from knowin_agent.core.recorder import RunRecorder
from knowin_agent.program.sandbox import Sandbox, validate_sandbox_ast

MOTION_CALLS = {
    "move_to",
    "both",
    "pick",
    "thin_wall_pick",
    "rim_wall_pick",
    "place",
    "handover",
    "guarded_insert",
    "advance_until",
    "pivot_pour",
    "axial_thread_plan",
    "axial_rotate_step",
}
DIRECTION_KEYWORDS = {"axis", "normal", "plane_normal", "direction", "axis_world", "tool_axis", "approach_axis"}
POSITION_KEYWORDS = {
    "xyz",
    "target",
    "target_xyz",
    "entry_xyz",
    "mouth_xyz",
    "receiver_xyz",
    "tip_xyz",
    "root_xyz",
    "grasp_xyz",
    "place_xyz",
    "plane_point",
    "pos",
}
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")


class SkillCompilationError(ValueError):
    pass


def _numeric_3tuple(node: ast.AST) -> Optional[tuple[float, float, float]]:
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) == 3:
        vals: list[float] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, (int, float)) and not isinstance(elt.value, bool):
                vals.append(float(elt.value))
            elif (
                isinstance(elt, ast.UnaryOp)
                and isinstance(elt.op, (ast.UAdd, ast.USub))
                and isinstance(elt.operand, ast.Constant)
                and isinstance(elt.operand.value, (int, float))
            ):
                v = float(elt.operand.value)
                vals.append(-v if isinstance(elt.op, ast.USub) else v)
            else:
                return None
        return (vals[0], vals[1], vals[2])
    return None


def _is_cardinal_or_unit_axis(vec: tuple[float, float, float]) -> bool:
    norm = math.hypot(vec[0], vec[1], vec[2])
    return abs(norm - 1.0) <= 0.05 and all(abs(v) <= 1.01 for v in vec)


def _check_skill_ast(tree: ast.Module, entry_name: str) -> None:
    """Validate pure function definitions and block hardcoded world-position literals."""
    top_funcs: dict[str, ast.FunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            top_funcs[stmt.name] = stmt
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        elif isinstance(stmt, ast.Assign):
            # Allow simple scalar constant assignments; disallow literal 3D world points.
            if _numeric_3tuple(stmt.value) is not None and not _is_cardinal_or_unit_axis(_numeric_3tuple(stmt.value)):  # type: ignore[arg-type]
                raise SkillCompilationError("hardcoded 3D coordinate constant is not allowed in an episode skill")
        else:
            raise SkillCompilationError(
                f"episode skills may only contain function definitions and pure imports, got {type(stmt).__name__}"
            )

    if entry_name not in top_funcs:
        raise SkillCompilationError(f"skill code must define function {entry_name!r}")
    entry_fn = top_funcs[entry_name]
    total_params = len(entry_fn.args.args) + len(entry_fn.args.kwonlyargs) + (1 if entry_fn.args.vararg else 0)
    if total_params < 1:
        raise SkillCompilationError(f"skill {entry_name!r} must accept at least one geometric/target parameter")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            if fn_name in MOTION_CALLS:
                for kw in node.keywords:
                    if kw.arg in DIRECTION_KEYWORDS:
                        continue
                    tup = _numeric_3tuple(kw.value)
                    if tup is not None:
                        if kw.arg in POSITION_KEYWORDS or not _is_cardinal_or_unit_axis(tup):
                            raise SkillCompilationError(
                                f"hardcoded 3D coordinate literal {tup} in {fn_name}({kw.arg}=...); pass live measured geometry"
                            )
                # Check positional arguments: skip arg 0 (arm name), inspect position-bearing args.
                for pos_idx, arg in enumerate(node.args):
                    tup = _numeric_3tuple(arg)
                    if tup is not None and not _is_cardinal_or_unit_axis(tup):
                        raise SkillCompilationError(
                            f"hardcoded 3D coordinate literal {tup} in {fn_name}() positional arg {pos_idx}; pass live measured geometry"
                        )


@dataclass
class CompiledSkill:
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


class SkillCompiler:
    """Compiles, registers, audits, and cleans up episode-local parameterized Python skills."""

    def __init__(self, sandbox: Sandbox, recorder: Optional[RunRecorder] = None) -> None:
        self.sandbox = sandbox
        self.recorder = recorder
        self._skills: dict[str, CompiledSkill] = {}
        self._owned_names: set[str] = set()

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
        clean_name = str(name).strip()
        if not NAME_RE.fullmatch(clean_name):
            raise SkillCompilationError("skill name must match ^[a-z][a-z0-9_]{1,48}$")
        if not str(summary).strip():
            raise SkillCompilationError("skill summary must be non-empty")
        if not phases or not invariants or not verification_gates:
            raise SkillCompilationError("phases, invariants, and verification_gates must each be non-empty lists")

        tree = validate_sandbox_ast(code, filename=f"<episode_skill:{clean_name}>")
        _check_skill_ast(tree, clean_name)
        shadowed = sorted(
            stmt.name for stmt in tree.body
            if isinstance(stmt, ast.FunctionDef) and self.sandbox.is_protected(stmt.name)
        )
        if shadowed:
            raise SkillCompilationError(f"skill functions must not shadow built-in SDK names: {shadowed}")

        # Compile inside an isolated staging namespace before atomic bind into live sandbox.
        staging: dict[str, Any] = dict(self.sandbox.globals)
        try:
            compiled = compile(tree, filename=f"<episode_skill:{clean_name}>", mode="exec")
            exec(compiled, staging, staging)
        except Exception as exc:
            raise SkillCompilationError(f"failed to compile skill {clean_name!r}: {exc}") from exc

        defined_funcs: dict[str, types.FunctionType] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef):
                obj = staging.get(stmt.name)
                if not isinstance(obj, types.FunctionType):
                    raise SkillCompilationError(f"symbol {stmt.name!r} did not evaluate to a function")
                # Rebind globals directly to live sandbox.globals so skills share live SDK & helpers.
                rebound = types.FunctionType(
                    obj.__code__,
                    self.sandbox.globals,
                    name=obj.__name__,
                    argdefs=obj.__defaults__,
                    closure=obj.__closure__,
                )
                rebound.__kwdefaults__ = obj.__kwdefaults__
                rebound.__doc__ = obj.__doc__
                defined_funcs[stmt.name] = rebound

        prev = self._skills.get(clean_name)
        version = 1 if prev is None else prev.version + 1
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()

        # Wrap entry function to track call telemetry cleanly without mutating return semantics.
        raw_entry = defined_funcs[clean_name]

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            skill_obj = self._skills.get(clean_name)
            if skill_obj is not None:
                skill_obj.call_count += 1
            res = raw_entry(*args, **kwargs)
            if self.recorder is not None:
                status = res.get("status") if isinstance(res, dict) else None
                ok_flag = (
                    status not in ("failed", "blocked", "path_blocked", "uncertain", "support_unverified")
                    if isinstance(res, dict)
                    else True
                )
                self.recorder.record_episode_skill(
                    {
                        "event": "skill_call",
                        "name": clean_name,
                        "version": version,
                        "code_sha256": digest,
                        "status": status,
                        "ok": bool(ok_flag),
                    }
                )
            return res

        wrapped.__name__ = clean_name
        wrapped.__doc__ = raw_entry.__doc__

        for fn_name, fn_obj in defined_funcs.items():
            self.sandbox.bind_function(fn_name, wrapped if fn_name == clean_name else fn_obj)
            self._owned_names.add(fn_name)

        skill = CompiledSkill(
            name=clean_name,
            version=version,
            summary=str(summary).strip(),
            phases=[str(p) for p in phases],
            invariants=[str(i) for i in invariants],
            verification_gates=[str(g) for g in verification_gates],
            code=code,
            code_sha256=digest,
            fn=wrapped,
            helper_names=set(defined_funcs.keys()) - {clean_name},
        )
        self._skills[clean_name] = skill

        # Always persist full skill source into host-private audit storage for reproducibility.
        if self.recorder is not None:
            self.recorder.record_episode_skill(
                {
                    "event": "skill_registered",
                    "name": clean_name,
                    "version": version,
                    "summary": skill.summary,
                    "phases": skill.phases,
                    "invariants": skill.invariants,
                    "verification_gates": skill.verification_gates,
                    "code_sha256": digest,
                    "code": code,
                }
            )
        return {
            "status": "registered",
            "name": clean_name,
            "version": version,
            "code_sha256": digest,
            "helpers": sorted(skill.helper_names),
        }

    def get(self, name: str) -> Optional[CompiledSkill]:
        return self._skills.get(str(name).strip())

    def names(self) -> list[str]:
        return sorted(self._skills.keys())

    def clear(self) -> None:
        self.sandbox.unbind_names(self._owned_names)
        self._owned_names.clear()
        self._skills.clear()
