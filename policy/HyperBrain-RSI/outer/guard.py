"""Check an optimizer round's edits before any simulation is spent on them.

check(workdir, base, task) stages everything in the round's checkout (git add -A; nothing is
committed) and inspects the change against base. Problems are returned as text lines that name
the file and line, so the loop can hand them back to the driver for one repair pass.

Hard rules:
- Paths: only notes/tasks/<task>.md, optimizer/<task>/** and tools/<task>/** may change.
  Handbook, robo/, batch/ and other tasks are never touched: handbook proposals go into the
  round output for review.
- Task notes, on every added or changed line: no layout- or seed-specific facts (layout 3, L3, seed).
- Task notes, the whole file: no evidence tags ([runs ...], [demo ...], ...); the notes say what to
  do and the digest holds the evidence.
- Task tools (Python under tools/<task>/): parse; import only numpy, math, PIL, small standard
  modules (no os, subprocess, socket, urllib, pathlib, io) and robo's own planner, kinematics and
  fixed camera calibration (robo.motion, robo.kinematics, robo.calib: pure computation); no
  open/eval/exec/__import__/compile; no task names as strings (no task-name routing); no 'truth' or
  'seed' strings; every public function has a docstring (the executor's prompt shows it); one tool
  per module, named like the file (tools/<task>/place_on.py defines place_on), helpers in
  _-prefixed functions or modules.
"""
import ast
import json
import re
import subprocess
from pathlib import Path

from outer.drivers import is_writable

TAG = re.compile(r"\[(card|demo|view|bench|runs|judge|inferred)\b[^\]]*\]")
LAYOUT = re.compile(r"\blayouts?\s*#?\d|\bL\d+\b|\bseeds?\b", re.I)
ALLOWED_IMPORTS = {"numpy", "math", "PIL", "time", "json", "re", "dataclasses", "typing", "itertools",
                   "functools", "collections", "statistics", "tools"}
ALLOWED_ROBO = {"robo.motion", "robo.kinematics", "robo.calib"}  # the robot's own planner, kinematics and camera calibration
BANNED_CALLS = {"open", "eval", "exec", "__import__", "compile", "globals", "breakpoint", "input"}


PATH_PROBLEM = "may not be changed by the optimizer"


def writable_patterns(task):
    return [f"notes/tasks/{task}.md", f"optimizer/{task}/**", f"tools/{task}/**"]


def protected(task):
    return []


def task_names(repo):
    try:
        data = json.loads((Path(repo) / "extract" / "tasks.json").read_text())
        names = {t["task"] for t in data["tasks"]}
    except (OSError, ValueError, KeyError, TypeError):
        names = set()
    return names | {n + "_random" for n in names}


def git(wd, *args, check=True):
    return subprocess.run(["git", "-C", str(wd), *args], capture_output=True, text=True, check=check).stdout


def changed_files(wd, base):
    git(wd, "add", "-A")
    out = git(wd, "diff", "--cached", "--name-status", "--no-renames", base)
    return [(line.split("\t", 1)[0], line.split("\t", 1)[1]) for line in out.splitlines() if "\t" in line]


def sections(text):
    """{heading: body} of the '## ' sections of a Markdown file ('' for the part before the first)."""
    out, name = {"": []}, ""
    for line in text.splitlines():
        if line.startswith("## "):
            name = line[3:].strip()
            out[name] = []
        else:
            out[name].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def section_of(text, lineno):
    name = ""
    for i, line in enumerate(text.splitlines(), start=1):
        if i > lineno:
            break
        if line.startswith("## "):
            name = line[3:].strip()
    return name


def added_lines(wd, base, rel):
    """(new line number, text) of the lines added or changed in rel, from the staged diff."""
    diff = git(wd, "diff", "--cached", "-U0", base, "--", rel)
    out, n = [], 0
    for line in diff.splitlines():
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if m:
            n = int(m.group(1))
        elif line.startswith("+") and not line.startswith("+++"):
            out.append((n, line[1:]))
            n += 1
    return out


def check_notes(wd, base, task, rel):
    problems = []
    new = (Path(wd) / rel).read_text()
    old = git(wd, "show", f"{base}:{rel}", check=False)
    old_card = (sections(old).get("Task card") or "").strip()
    if old_card and old_card != (sections(new).get("Task card") or "").strip():
        problems.append(f"{rel}: the Task card section changed; it is generated from the official card")
    for n, line in added_lines(wd, base, rel):
        where = f"{rel}:{n}"
        text = line.strip()
        if not text.startswith("- ") or section_of(new, n) == "Task card":
            continue
        body = TAG.sub("", text)
        if LAYOUT.search(body):
            problems.append(f"{where}: layout- or seed-specific wording; write 'when you see X, do Y'")
    return problems


def tags_in(wd, rel):
    path = Path(wd) / rel
    if not path.exists():
        return []
    return [f"{rel}:{n}: no evidence tags in the notes ({m.group(0)}); the digest holds the evidence"
            for n, line in enumerate(path.read_text().splitlines(), 1) if (m := TAG.search(line))]


def check_tool(path, rel, names):
    problems = []
    try:
        public = [n.name for n in ast.parse(path.read_text()).body
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")]
    except SyntaxError:
        public = []
    stem = path.stem
    if stem == "__init__" or stem.startswith("_"):
        if public:
            problems.append(f"{rel}: public functions {public} belong in their own modules (one tool per file, "
                            f"named like it); {rel} holds only helpers")
    elif public != [stem]:
        problems.append(f"{rel}: a tool module holds exactly one public function named like the file ({stem}); "
                        f"found {public}; helpers go in _-prefixed functions or modules")
    try:
        tree = ast.parse(path.read_text(), filename=rel)
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno}: syntax error: {exc.msg}"]
    for node in ast.walk(tree):
        where = f"{rel}:{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = (["tools"] if node.level else [f"robo.{a.name}" for a in node.names] if node.module == "robo"
                    else [node.module or ""])
        else:
            mods = []
        for mod in mods:
            if mod not in ALLOWED_ROBO and mod.split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"{where}: import {mod} is not allowed in task tools")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            problems.append(f"{where}: {node.func.id}() is not allowed in task tools")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value.strip().lower()
            if value in names:
                problems.append(f"{where}: task name {node.value!r} in code; no task-name routing")
            if re.search(r"\btruth\b|\bseed\b", value):
                problems.append(f"{where}: 'truth'/'seed' in tool code; tools see only what robo returns")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            if node in tree.body and not ast.get_docstring(node):
                problems.append(f"{where}: public function {node.name} needs a docstring (the executor reads it)")
    return problems


def check(wd, base, task, repo_for_names=None):
    """Return (problems, changes): problems as text lines, changes as [(status, path)]."""
    wd = Path(wd)
    changes = changed_files(wd, base)
    problems = []
    allowed, locked = writable_patterns(task), protected(task)
    names = task_names(repo_for_names or wd)
    for status, rel in changes:
        if not is_writable(rel, allowed) or is_writable(rel, locked):
            problems.append(f"{rel}: {PATH_PROBLEM} ({status})")
            continue
        if status == "D":
            continue
        if rel == f"notes/tasks/{task}.md":
            problems += check_notes(wd, base, task, rel)
        elif rel.startswith(f"tools/{task}/") and rel.endswith(".py"):
            problems += check_tool(wd / rel, rel, names)
    problems += tags_in(wd, f"notes/tasks/{task}.md")
    return problems, changes
