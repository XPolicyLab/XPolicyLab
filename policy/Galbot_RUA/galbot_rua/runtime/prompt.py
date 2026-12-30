"""Model-facing prompt built from the live library.

The API reference is generated from the robot class's signatures and
docstrings (``inspect``), so the model always sees exactly the functions
the host injects.
"""

from __future__ import annotations

import inspect
import json
import textwrap
from dataclasses import dataclass, field, fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from ._robot import PRIMITIVE_SETS, RobotBase
RESULT_TYPES = ()

_HOST_ONLY = frozenset({"ledger", "backend"})
_LINE = 88


def _annotation(value: Any) -> str:
    if value is inspect.Parameter.empty:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, type):
        return value.__name__
    return str(value).replace("typing.", "")


def _format_parameters(sig: inspect.Signature) -> list[str]:
    parts: list[str] = []
    seen_kw_only = False
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind is inspect.Parameter.KEYWORD_ONLY and not seen_kw_only:
            parts.append("*")
            seen_kw_only = True
        text = name
        annotation = _annotation(param.annotation)
        if annotation:
            text += f": {annotation}"
        if param.default is not inspect.Parameter.empty:
            text += f" = {param.default!r}" if annotation else f"={param.default!r}"
        parts.append(text)
    return parts


def _render_callable(owner: str, name: str, fn: Any) -> str:
    sig = inspect.signature(fn)
    params = _format_parameters(sig)
    ret = _annotation(sig.return_annotation)
    suffix = f" -> {ret}" if ret else ""
    head = f"{owner}.{name}({', '.join(params)}){suffix}"
    if len(head) > _LINE:
        joined = ",\n    ".join(params)
        head = f"{owner}.{name}(\n    {joined},\n){suffix}"
    doc = inspect.getdoc(fn) or ""
    return head + "\n" + textwrap.indent(doc, "    ") if doc else head


def _render_property(owner: str, name: str, prop: property) -> str:
    fn = prop.fget
    ret = ""
    if fn is not None:
        ret = _annotation(inspect.signature(fn).return_annotation)
    head = f"{owner}.{name}" + (f" -> {ret}" if ret else "") + "  (read-only attribute)"
    doc = inspect.getdoc(fn) if fn is not None else ""
    return head + ("\n" + textwrap.indent(doc, "    ") if doc else "")


def _render_result_type(cls: type) -> str:
    parts = []
    for item in fields(cls):
        parts.append(f"{item.name}: {_annotation(item.type)}")
    head = f"class {cls.__name__}({', '.join(parts)})"
    if len(head) > _LINE:
        head = f"class {cls.__name__}(\n    " + ",\n    ".join(parts) + ",\n)"
    extra = []
    for name, member in vars(cls).items():
        if isinstance(member, property) and not name.startswith("_"):
            ret = _annotation(inspect.signature(member.fget).return_annotation)
            doc = inspect.getdoc(member.fget) or ""
            extra.append(f"    .{name} -> {ret}: {doc}")
    doc = inspect.getdoc(cls) or ""
    body = textwrap.indent(doc, "    ") if doc else ""
    return "\n".join(part for part in [head, body, *extra] if part)


def _public_members(robot_cls: type) -> dict[str, Any]:
    """Public methods and properties in definition order, base classes first.

    An override keeps the position of the member it overrides, so a robot
    that re-documents ``image`` for its own cameras does not reorder the
    reference.  ``RobotBase``'s configuration attributes never show, and
    neither do the members the robot declares absent (``ABSENT_MEMBERS``).
    """

    absent = frozenset(getattr(robot_cls, "ABSENT_MEMBERS", ()))
    members: dict[str, Any] = {}
    for klass in reversed(robot_cls.__mro__):
        if klass is object:
            continue
        for name, member in vars(klass).items():
            if name.startswith("_") or name in _HOST_ONLY or name in absent:
                continue
            if isinstance(member, property) or inspect.isfunction(member):
                members[name] = member
    return members


def _return_type_name(member: Any) -> str | None:
    fn = member.fget if isinstance(member, property) else member
    if fn is None:
        return None
    annotation = inspect.signature(fn).return_annotation
    if annotation is inspect.Signature.empty:
        return None
    return annotation if isinstance(annotation, str) else getattr(annotation, "__name__", None)


def vla_hidden(robot_cls: type, primitives: str = "full") -> tuple[frozenset[str], frozenset[str]]:
    """What the ``no-vla`` primitive set hides: ``(member names, result type names)``.

    The members are ``robot_cls.VLA_PRIMITIVES`` (methods, or constants of
    that name); the result types are those returned by a hidden method and
    by no remaining public member.  ``full`` hides nothing.
    """

    if primitives not in PRIMITIVE_SETS:
        raise ValueError(f"primitives must be one of {PRIMITIVE_SETS}, got {primitives!r}")
    if primitives == "full":
        return frozenset(), frozenset()
    names = frozenset(getattr(robot_cls, "VLA_PRIMITIVES", ()))
    members = _public_members(robot_cls)
    returned_by_vla = {_return_type_name(members[n]) for n in names if n in members}
    returned_by_rest = {_return_type_name(m) for n, m in members.items() if n not in names}
    return names, frozenset(t for t in returned_by_vla - returned_by_rest if t)


def _apply_edits(text: str, edits: tuple[tuple[str, str], ...], what: str) -> str:
    for old, new in edits:
        found = text.count(old)
        if found != 1:
            raise RuntimeError(f"{what} drifted: {old[:60]!r} found {found} times, expected once")
        text = text.replace(old, new)
    return text


def api_reference(
    robot_cls: type, *, var: str = "robo", primitives: str = "full"
) -> str:
    """Render the policy-facing API of ``robot_cls`` from its live definition.

    ``primitives="no-vla"`` leaves out the robot's ``VLA_PRIMITIVES``, the
    result types only they return, and (through ``VLA_REFERENCE_EDITS``) the
    sentences of the other docstrings that describe the VLA.
    """

    vla_members, vla_types = vla_hidden(robot_cls, primitives)
    sections: list[str] = []
    class_doc = inspect.getdoc(robot_cls) or ""
    sections.append(f"class {robot_cls.__name__}\n{textwrap.indent(class_doc, '    ')}")
    # Base-class configuration, ``RESULT_TYPES`` (rendered as the result-type
    # section below) and ``ClassVar``-annotated configuration are not
    # constants the policy needs.
    hidden = set(vars(RobotBase)) | {"RESULT_TYPES"} | set(vla_members)
    # A robot class may build on another robot's (the same robot on another host): what it
    # inherits from that one is as much its API as what it defines itself.
    lineage = [cls for cls in reversed(robot_cls.__mro__) if not issubclass(RobotBase, cls)]
    defined: dict[str, Any] = {}
    for cls in lineage:
        hidden |= {
            name
            for name, annotation in inspect.get_annotations(cls).items()
            if str(annotation).replace("typing.", "").startswith("ClassVar")
        }
        defined.update(vars(cls))
    constants = [
        f"{var}.{name} = {value!r}"
        for name, value in defined.items()
        if name.isupper() and not name.startswith("_") and name not in hidden
    ]
    if constants:
        sections.append("Constants:\n" + "\n".join(f"    {c}" for c in constants))
    members: list[str] = []
    for name, member in _public_members(robot_cls).items():
        if name in vla_members:
            continue
        if isinstance(member, property):
            members.append(_render_property(var, name, member))
        else:
            members.append(_render_callable(var, name, member))
    sections.append("Methods and attributes of `robo`:\n\n" + "\n\n".join(members))
    result_types = tuple(getattr(robot_cls, "RESULT_TYPES", ()) or RESULT_TYPES)
    results = [
        _render_result_type(cls)
        for cls in result_types
        if is_dataclass(cls) and cls.__name__ not in vla_types
    ]
    sections.append(
        "Result types (frozen dataclasses; access fields as attributes):\n\n" + "\n\n".join(results)
    )
    # A robot without ``done`` never ends an episode as "terminated".
    absent = frozenset(getattr(robot_cls, "ABSENT_MEMBERS", ()))
    reasons = "truncated | timeout | cancelled"
    if "done" not in absent:
        reasons = "terminated | " + reasons
    sections.append(
        "Exceptions:\n"
        "    ToolError(RuntimeError): a call was rejected or a service failed; "
        "catch it if you have a fallback.\n"
        "    ValueError: an argument was invalid (e.g. a planar move over "
        "0.30 m) - nothing was executed.\n"
        "    EpisodeFinished(BaseException): the episode is over "
        f"(reason: {reasons}); return."
    )
    text = "\n\n".join(sections)
    if primitives == "no-vla":
        edits = tuple(getattr(robot_cls, "VLA_REFERENCE_EDITS", ()))
        text = _apply_edits(text, edits, f"{robot_cls.__name__} docstrings")
    return text


def knowledge_stem(name: str, primitives: str = "full") -> str:
    """Knowledge file stem: ``<name>`` for the full primitive set, ``<name>-novla`` otherwise."""

    if primitives not in PRIMITIVE_SETS:
        raise ValueError(f"primitives must be one of {PRIMITIVE_SETS}, got {primitives!r}")
    return name if primitives == "full" else f"{name}-novla"


def knowledge_text(name: str = "robodojo_xpl_rgb", primitives: str = "full") -> str:
    """Return the packaged operating-knowledge markdown for a backend.

    ``primitives="no-vla"`` reads ``knowledge/<name>-novla.md``: the same
    document with the sections and sentences about the VLA removed.
    """

    stem = knowledge_stem(name, primitives)
    return resources.files("galbot_rua.runtime").joinpath(f"knowledge/{stem}.md").read_text(encoding="utf-8")


__all__ = [
    "api_reference",
    "knowledge_stem",
    "knowledge_text",
    "vla_hidden",
]
