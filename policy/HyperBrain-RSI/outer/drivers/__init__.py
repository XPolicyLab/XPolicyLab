"""Optimizer drivers: interchangeable ways to run the optimizer model for one round.

Every driver gets the same DriverRequest and returns a DriverResult. The protocol is fixed by
outer/loop.py and outer/instructions.md, not by the driver:

- workdir: a git checkout of the repo on the round's branch; the driver edits files there.
- read_dirs: extra read-only inputs (the round folder: digest, ledger history, targets row).
- writable: repo-relative glob patterns the driver may create or change; everything else is
  read-only. Drivers enforce this as well as they can (permission rules, path checks), and
  outer/guard.py checks the resulting diff afterwards whatever the driver did.
- The driver's last message is the proposal (a change summary and hypotheses, ending in a
  fenced JSON block, see instructions.md); the loop takes the diff from git, not from the driver.

Drivers: "api" (OpenAI chat completions or Anthropic Messages API with file tools; runs on any machine
that reaches the API), "mock" (scripted, for dry runs).
"""
import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DriverRequest:
    workdir: Path                 # repo checkout the driver edits
    system: str                   # the optimizer instructions (outer/instructions.md, filled in)
    prompt: str                   # the round's message: task, inputs, what to produce
    writable: list                # repo-relative globs, e.g. ["notes/tasks/stack_bowls.md", "tools/stack_bowls/**"]
    read_dirs: list = field(default_factory=list)   # extra read-only dirs (absolute)
    log_dir: Path = None          # transcript and driver logs go here
    model: str = None             # driver-specific model name; None = the driver's default
    effort: str = None            # reasoning effort low..max (cli: --effort; api: reasoning.effort); None = default
    max_turns: int = None         # None: no limit
    max_wall_s: int = None        # None: no limit
    max_usd: float = 3.0          # api: hard stop on reported cost; cli: notional (subscription)


@dataclass
class DriverResult:
    ok: bool
    final_text: str = ""
    turns: int = 0
    wall_s: float = 0.0
    cost_usd: float = 0.0         # cli on a subscription: Claude Code's notional figure, not billed
    usage: dict = field(default_factory=dict)
    stop_reason: str = ""         # done | max_turns | max_wall_s | max_usd | error
    error: str = ""
    transcript: str = ""          # path of the transcript file


def is_writable(rel, patterns):
    """True if repo-relative path rel matches one of the writable glob patterns ('**' = any depth)."""
    rel = rel.replace(os.sep, "/").lstrip("./")
    if not rel or rel.startswith("../") or "/../" in rel:
        return False
    for pat in patterns:
        if pat.endswith("/**") and (rel == pat[:-3] or rel.startswith(pat[:-2])):
            return True
        if fnmatch.fnmatchcase(rel, pat):
            return True
    return False


def get_driver(name):
    """Return the driver module's run(request) -> DriverResult function."""
    if name == "api":
        from outer.drivers import api
        return api.run
    if name == "mock":
        from outer.drivers import mock
        return mock.run
    raise ValueError(f"unknown driver {name!r} (api, mock)")


def resolve_inside(path, roots):
    """The real path of path if it lies inside one of roots, else None."""
    real = Path(os.path.realpath(path))
    for root in roots:
        root = Path(os.path.realpath(root))
        if real == root or root in real.parents:
            return real
    return None
