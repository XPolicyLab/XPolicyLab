"""The policy's environment file: settings and the API key given to the policy as a file (``gigabrain_raasc.env``).

Plain ``NAME=VALUE`` lines (``#`` comments, blank lines; one pair of surrounding quotes is removed), never evaluated by a shell.

* ``GIGABRAIN_RAASC_*`` names go into ``os.environ`` only when not already set there: the real environment wins.
* The variable named by ``api_key_env`` (OPENAI_API_KEY by default) goes into the in-memory key cache only, never into
  ``os.environ`` (so no child process and no cell sees it); a key in the real environment still wins.
* Any other name is ignored with a warning; so is a file that group or others can read (it is still used).

The file is ``<policy dir>/gigabrain_raasc.env``, or the path in GIGABRAIN_RAASC_ENV_FILE (which must then exist).  No file: nothing happens.
"""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import Any, Callable

from ..episode import settings as settings_module

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def parse(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """The pairs and the warnings (by line number: a bad line may hold a secret, so it is never quoted)."""
    pairs, notes = [], []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not _NAME.fullmatch(name):
            notes.append(f"line {number} skipped (it is not of the form NAME=VALUE)")
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        pairs.append((name, value))
    return pairs, notes


def load(policy_dir: Path, config: dict[str, Any], say: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Read the file, if there is one; returns what was done (names only, never values)."""
    say = say or (lambda text: print(f"[GigaBrain-Harness] {text}", flush=True))
    named = os.environ.get("GIGABRAIN_RAASC_ENV_FILE", "").strip()
    path = Path(named).expanduser() if named else Path(policy_dir) / "gigabrain_raasc.env"
    report: dict[str, Any] = {"path": str(path), "found": path.is_file(), "set": [], "kept": [], "key": None, "ignored": []}
    if not path.is_file():
        if named:
            raise FileNotFoundError(f"GIGABRAIN_RAASC_ENV_FILE names {path}, which is not a file")
        return report
    mode = path.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        say(f"warning: {path} can be read by group or others (mode {stat.filemode(mode)}); chmod 600 it")
    pairs, notes = parse(path.read_text(encoding="utf-8"))
    for note in notes:
        say(f"warning: {path} {note}")
    for name, value in pairs:  # settings first: the key's variable name may be one of them
        if name.startswith("GIGABRAIN_RAASC_") and name != "GIGABRAIN_RAASC_ENV_FILE":
            if name in os.environ:
                report["kept"].append(name)
            else:
                os.environ[name] = value
                report["set"].append(name)
    key_env = os.environ.get("GIGABRAIN_RAASC_API_KEY_ENV") or str(config.get("api_key_env") or "") or "OPENAI_API_KEY"
    for name, value in pairs:
        if name.startswith("GIGABRAIN_RAASC_") and name != "GIGABRAIN_RAASC_ENV_FILE":
            continue
        if name == key_env:
            if value and not settings_module._KEYS.get(name):
                settings_module._KEYS[name] = value
            report["key"] = name
        else:
            report["ignored"].append(name)
            say(f"warning: {path}: {name} is neither GIGABRAIN_RAASC_* nor the key variable {key_env}; ignored")
    say(f"environment file {path}: set {report['set']}, kept from the environment {report['kept']}, key {'yes' if report['key'] else 'no'}")
    return report
