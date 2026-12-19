"""Split tools/<task>/__init__.py into one module per public tool (the layout guard.py requires).

python -m outer.split_tools CHECKOUT TASK
python -m outer.split_tools --round TASK    the candidate of TASK's round in validation: split it, check it
                                            with the guard, rebuild its overlay; the version keeps its name

Each public top-level function goes to tools/<task>/<name>.py; everything else at module level
(imports, constants, _-prefixed helpers) goes to tools/<task>/_common.py; a tool that calls another
tool imports it. __init__.py keeps only its docstring. The code itself is not changed.
"""
import ast
import sys
from pathlib import Path


def split(checkout, task):
    folder = Path(checkout) / "tools" / task
    init = folder / "__init__.py"
    source = init.read_text()
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    doc = ast.get_docstring(tree) or f"{task} tools"
    body = tree.body[1:] if ast.get_docstring(tree) else tree.body

    def text(node):
        start = (node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno) - 1
        return "".join(lines[start:node.end_lineno])

    tools = [n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")]
    if not tools:
        return []
    names = {t.name for t in tools}
    rest = [n for n in body if n not in tools]
    shared = [n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else
              getattr(n, "name", None) for n in rest]
    shared = [s for s in shared if s]
    imports = [text(n) for n in rest if isinstance(n, (ast.Import, ast.ImportFrom))]
    (folder / "_common.py").write_text(f'"""Helpers shared by the {task} tools."""\n'
                                       + "".join(text(n) + ("\n" if not isinstance(n, (ast.Import, ast.ImportFrom)) else "")
                                                 for n in rest).rstrip() + "\n")
    for t in tools:
        used = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
        head = "".join(imports)
        common = sorted(s for s in shared if s in used)
        if common:
            head += f"\nfrom tools.{task}._common import {', '.join(common)}\n"
        for other in sorted((used & names) - {t.name}):
            head += f"from tools.{task}.{other} import {other}\n"
        first = (ast.get_docstring(t) or t.name).splitlines()[0]
        (folder / f"{t.name}.py").write_text(f'"""{first}"""\n{head}\n\n{text(t).rstrip()}\n')
    init.write_text(f'"""{doc.splitlines()[0]} (one tool per module: {", ".join(sorted(names))})."""\n')
    return sorted(names)


def split_round(task):
    import json
    from outer import guard
    from outer.loop import REPO, Round, build_overlay, git, now, parse_set, write_json
    from outer.remote import Remote
    r = Round(task, parse_set([]), Remote(), launch=False)
    if r.state.get("phase") != "validate" or r.state.get("val_new_batch"):
        raise SystemExit(f"{task}: only a candidate waiting for validation (phase validate, no batch yet) is split")
    rd, wd = r.rdir(), r.rdir() / "wt"
    names = split(wd, task)
    notes = wd / "notes" / "tasks" / f"{task}.md"  # the notes call the tools by their new import path
    text = notes.read_text()
    for name in names:
        text = text.replace(f"from tools.{task} import {name}", f"from tools.{task}.{name} import {name}")
        text = text.replace(f"tools.{task}.{name}(", f"{name}(")
    if names and f"from tools.{task}." not in text:
        text = text.replace("## Subgoals", "- Task tools: " + "; ".join(
            f"`from tools.{task}.{n} import {n}`" for n in names) + ".\n\n## Subgoals", 1)
    notes.write_text(text)
    problems, changes = guard.check(wd, r.state["base"], task, REPO)
    if problems:
        raise SystemExit("guard problems after the split:\n" + "\n".join(problems))
    digest = build_overlay(wd, task, rd / "overlay_new")
    (rd / "diff.patch").write_text(git(wd, "diff", "--cached", r.state["base"], check=False) + "\n")
    r.state.update(new_overlay=digest, changes=changes,
                   diff_stat=git(wd, "diff", "--cached", "--stat", r.state["base"], check=False))
    name = r.state["new_version"]
    entry = {"name": name, "task": task, "digest": digest, "created": now(), "origin": f"round {r.state['round']} candidate",
             "files": json.loads((rd / "overlay_new" / "OVERLAY.json").read_text()).get("files"),
             "note": "tools split one per module before validation"}
    r.remote.write_file(f"opt/{task}/{name}/VERSION.json", json.dumps(entry, indent=1) + "\n")
    r.save()
    r.write_index()
    return names, name, digest[:8]


if __name__ == "__main__":
    print(split_round(sys.argv[2]) if sys.argv[1] == "--round" else split(*sys.argv[1:3]))
