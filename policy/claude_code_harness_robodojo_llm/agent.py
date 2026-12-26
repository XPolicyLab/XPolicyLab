"""One Claude Code turn per episode, and the record it leaves."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .claude_runner import ClaudeAuth, ToolError, resolve_auth, run_turn
from .record import Recorded, Transcript
from .settings import Settings
from .tools import HISTORY, INSTRUCTIONS, LATEST, NARRATE, SHELL, RobotTools


class ClaudeFailed(ConnectionError):
    """Claude Code could not play the episode, so the episode must not be scored.

    RoboDojo ends the evaluation on a ``ConnectionError``. It counts most other exceptions as a
    failed episode and goes on.
    """


def play(tools: RobotTools) -> dict[str, Any]:
    """Let a fresh Claude Code process work on the episode of ``tools`` and return the report.

    A new folder in ``record_dir`` receives the record, with the report as ``report.json``. When
    Claude Code fails, or the simulator fails in a tool call, the report is written first and the
    failure is then raised.
    """
    started, env = time.monotonic(), tools.env
    settings, auth = _with_claude(tools.settings)
    records = settings.record_dir or env.save_dir / "claude"
    records.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder = Path(tempfile.mkdtemp(prefix=f"{env.case['task_name']}-{stamp}-", dir=records)).resolve()
    print(f"[claude] record in {folder}", flush=True)
    transcript = Transcript(folder, env.task)
    failure: BaseException | None = None
    instructions = INSTRUCTIONS.format(time_limit_s=settings.time_limit_s)
    if settings.shell:
        history = HISTORY if settings.shell_image_history else LATEST
        instructions += SHELL.format(folder_mb=settings.shell_folder_mb, cpus=settings.shell_cpus, history=history)
    if settings.narrate:
        instructions += NARRATE
    try:
        turn = run_turn(
            Recorded(tools, folder, transcript),
            env.task,
            settings,
            auth=auth,
            instructions=instructions,
            record=folder,
            said=transcript.said,
        )
        if turn["stop_reason"] == "claude_error":
            failure = ClaudeFailed(f"Claude Code failed: {turn['error']}")
        elif turn["stop_reason"] == "refused" and not tools.steps()["used"]:
            # Too early for a conversation that got too long. The settings do not fit the API or model.
            failure = ClaudeFailed(f"The model's API refused a request before the first step: {turn['error']}")
    except ToolError as error:
        turn, failure = error.report, error.__cause__

    report = {
        **env.case,
        "instruction": env.task,
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(settings).items()
        },
        **turn,
        "finish": tools.finish,
        "steps": tools.steps(),
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    (folder / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    transcript.ended(report)
    steps = report["steps"]
    print(
        f"[claude] stop={report['stop_reason']} steps={steps['used']}/{steps['limit']} "
        f"tokens={report['tokens'].get('total_tokens', 0)} tool_calls={report['tool_calls']} "
        f"agent_s={report['agent_time_s']}" + (f" error={report['error']}" if "error" in report else ""),
        flush=True,
    )
    if failure is not None:
        raise failure
    return report


def _with_claude(settings: Settings) -> tuple[Settings, ClaudeAuth]:
    """Resolve ``claude_bin`` to an absolute path and validate subscription or API-key auth."""
    claude = shutil.which(settings.claude_bin)
    if claude is None:
        raise ClaudeFailed(f"No Claude Code executable {settings.claude_bin!r}; see claude_bin in deploy.yml")
    try:
        auth = resolve_auth(settings)
    except ValueError as problem:
        raise ClaudeFailed(str(problem)) from None
    # Claude Code starts in an isolated work directory, where a relative binary path would not resolve.
    return replace(settings, claude_bin=os.path.abspath(claude)), auth
