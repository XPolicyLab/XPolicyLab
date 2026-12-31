"""One Codex turn per episode, and the record it leaves."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .app_server import ToolError, codex_switches, run_turn
from .chat_api import ChatApi
from .record import Recorded, Transcript
from .settings import Settings
from .tools import HISTORY, INSTRUCTIONS, LATEST, NARRATE, SHELL, RobotTools


class CodexFailed(ConnectionError):
    """Codex could not play the episode, so the episode must not be scored.

    RoboDojo ends the evaluation on a ``ConnectionError``. It counts most other exceptions as a
    failed episode and goes on.
    """


def play(tools: RobotTools) -> dict[str, Any]:
    """Let a fresh Codex work on the episode of ``tools`` and return the report.

    A new folder in ``record_dir`` receives the record, with the report as ``report.json``. When
    Codex fails, or the simulator fails in a tool call, the report is written first and the
    failure is then raised.
    """
    settings = tools.settings
    # Codex speaks only the Responses API.
    chat = settings.api_format == "chat"
    api = ChatApi(settings.api_base, settings.chat_timeout_s) if chat else contextlib.nullcontext(settings.api_base)
    with api as api_base:
        return _play(tools, api_base)


def _play(tools: RobotTools, api_base: str | None) -> dict[str, Any]:
    started, env = time.monotonic(), tools.env
    settings, switches = _with_codex(tools.settings, api_base)
    records = settings.record_dir or env.save_dir / "codex"
    records.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder = Path(tempfile.mkdtemp(prefix=f"{env.case['task_name']}-{stamp}-", dir=records)).resolve()
    print(f"[codex] record in {folder}", flush=True)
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
            Recorded(tools, folder, transcript), env.task, settings,
            switches=switches, instructions=instructions, record=folder, said=transcript.said,
        )
        if turn["stop_reason"] == "codex_error":
            failure = CodexFailed(f"Codex failed: {turn['error']}")
        elif turn["stop_reason"] == "refused" and not tools.steps()["used"]:
            # Too early for a conversation that got too long. The settings do not fit the API or the model.
            failure = CodexFailed(f"The model's API refused a request before the first step: {turn['error']}")
    except ToolError as error:
        turn, failure = error.report, error.__cause__
    report = {
        # Which episode this is: bench_name, task_name, env_cfg_type, seed and layout_id.
        **env.case,
        # The task text exactly as Codex received it at the start of the turn.
        "instruction": env.task,

        # The settings of deploy.yml as used. Holds no key, only the variable's name.
        "settings": {key: str(value) if isinstance(value, Path) else value
                     for key, value in asdict(settings).items()},

        # What ran, did and used what: the keys explained at the end of run_turn in app_server.py.
        **turn,

        # How Codex left the episode. The score is the evaluation's and is not here.
        # Codex's own verdict, {"status": "done" or "give_up", "summary": text}, or null when
        # it never called finish. A claim of the model, not a result.
        "finish": tools.finish,
        # Control steps {"used", "limit", "remaining"}. deploy.py holds still for the rest.
        "steps": tools.steps(),
        # Wall time in seconds, Codex and tools together.
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    (folder / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    transcript.ended(report)
    steps = report["steps"]
    print(
        f"[codex] stop={report['stop_reason']} steps={steps['used']}/{steps['limit']} "
        f"tokens={report['tokens'].get('totalTokens', 0)} tool_calls={report['tool_calls']} "
        f"agent_s={report['agent_time_s']}" + (f" error={report['error']}" if "error" in report else ""),
        flush=True,
    )
    if failure is not None:
        raise failure
    return report


def _with_codex(settings: Settings, api_base: str | None) -> tuple[Settings, list[str]]:
    """``settings`` with the full path of Codex, and the switches that Codex starts with."""
    codex = shutil.which(settings.codex_bin)
    if codex is None:
        raise CodexFailed(f"No Codex executable {settings.codex_bin!r}; see codex_bin in deploy.yml")
    try:
        switches = codex_switches(settings, api_base)
    except (ValueError, OSError) as problem:
        raise CodexFailed(str(problem)) from None
    # Codex starts in a directory of its own, where a relative path would not lead to it.
    return replace(settings, codex_bin=os.path.abspath(codex)), switches
