#!/usr/bin/env python3
"""Send a short message into another agent's terminal.

    python tools/agent_msg.py runner "EXP-0007 ready: tasks/.../experiments/EXP-0007/experiment.yaml"
    python tools/agent_msg.py engineer "EXP-0007 done: runtime/results/.../EXP-0007/result.yaml"

The target role is resolved to a tmux session through ``agents/tmux.yaml``
(``{task_id}`` comes from ``runtime/ACTIVE_TASK.yaml``). The text is pasted
into that pane and submitted; a copy is appended to
``runtime/tasks/<task_id>/messages.log`` so either side can re-read what was
said. Nothing is validated, hashed or acknowledged: the receiving agent reads
the message and the files it names.

Use ``--dry-run`` to see the resolved target without sending.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def active_task_id(root: Path = ROOT) -> str:
    data = yaml.safe_load((root / "runtime" / "ACTIVE_TASK.yaml").read_text(encoding="utf-8"))
    return str(data["task_id"])


def load_sessions(root: Path = ROOT) -> dict[str, str]:
    spec = yaml.safe_load((root / "agents" / "tmux.yaml").read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in spec["sessions"].items()}


def current_role(sessions: dict[str, str], task_id: str) -> str:
    """Infer the sender from the tmux session this process runs in."""
    if os.environ.get("ADE_ROLE"):
        return os.environ["ADE_ROLE"]
    if not os.environ.get("TMUX"):
        return "user"
    try:
        name = subprocess.run(["tmux", "display-message", "-p", "#S"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"
    for role, pattern in sessions.items():
        if pattern.format(task_id=task_id) == name:
            return role
    return name or "unknown"


def tmux_session_exists(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def deliver(session: str, text: str, submit_keys: int = 2) -> None:
    subprocess.run(["tmux", "load-buffer", "-b", "ade-msg", "-"], input=text, text=True, check=True)
    subprocess.run(["tmux", "paste-buffer", "-b", "ade-msg", "-t", session, "-d"], check=True)
    # Let the terminal finish processing bracketed paste before submitting.
    time.sleep(0.5)
    for _ in range(submit_keys):
        subprocess.run(["tmux", "send-keys", "-t", session, "C-m"], check=True)
        time.sleep(0.2)


def log(root: Path, task_id: str, sender: str, target: str, text: str) -> Path:
    path = root / "runtime" / "tasks" / task_id / "messages.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{stamp} {sender} -> {target}: {text}\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", help="engineer | runner | researcher")
    parser.add_argument("text", help="the message; name the files the receiver should read")
    parser.add_argument("--from", dest="sender", default=None, help="override the inferred sender role")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_sessions()
    if args.target not in sessions:
        print(f"unknown target {args.target!r}; known: {', '.join(sessions)}", file=sys.stderr)
        return 2
    task_id = active_task_id()
    sender = args.sender or current_role(sessions, task_id)
    session = sessions[args.target].format(task_id=task_id)
    text = f"[{sender}] {args.text}"
    if args.dry_run:
        print(f"would send to tmux session {session!r}: {text}")
        return 0
    if not tmux_session_exists(session):
        print(f"tmux session {session!r} is not running; message logged only", file=sys.stderr)
        log(ROOT, task_id, sender, args.target, text + "  (NOT DELIVERED)")
        return 1
    deliver(session, text)
    path = log(ROOT, task_id, sender, args.target, text)
    print(f"sent to {session}; logged in {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
