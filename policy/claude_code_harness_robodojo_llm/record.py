"""What each episode leaves on disk besides Claude Code's own records.

``calls.jsonl`` has every tool call with its result, and the images Claude Code saw
are next to it. ``transcript.md`` shows the same episode for reading: what the
model thought and said, each tool call with its result, each shell command with
its output, and the images. Both are written while the episode runs, so they can
be followed with ``tail -f`` and are there after a crash.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .tools import RobotTools


class Transcript:
    """Append the events of one episode to ``transcript.md`` in ``folder``."""

    def __init__(self, folder: Path, task: str) -> None:
        self._path = folder / "transcript.md"
        self._started = time.monotonic()
        quoted = "\n".join(f"> {line}".rstrip() for line in task.splitlines())
        self._write(f"# {folder.name}", quoted)

    def said(self, kind: str, text: str) -> None:
        """Add what ``run_turn`` hands over: a ``message`` of Claude, its ``reasoning``, a ``command``,
        its ``output`` or a ``compaction``."""
        speaker = {"reasoning": "Reasoning", "reasoning_summary": "Reasoning, summarized",
                   "command": "Shell command", "output": "Shell output",
                   "compaction": "Compaction"}.get(kind, "Claude")
        head = f"**{speaker}** ({self._now()}):"
        if kind in ("command", "output"):
            self._write(head, _fenced(text.strip()))
        else:
            self._write(f"{head} {text.strip()}")

    def calling(self, number: int, name: str, arguments: Any) -> None:
        """Add a tool call before it runs."""
        self._write(f"## {number}. {name} ({self._now()})", _block(arguments))

    def returned(self, result: Mapping[str, Any], files: Iterable[Path] = ()) -> None:
        """Add the result of that call and the files that hold its images or document."""
        self._write(
            # The state is long and changes at every call; calls.jsonl has it.
            _block({key: value for key, value in result.items() if key != "state"}),
            " ".join(f"{'!' if file.suffix == '.jpg' else ''}[{file.stem}]({file.name})"
                     for file in files),
        )

    def ended(self, report: Mapping[str, Any]) -> None:
        """Add how the episode ended, from its report."""
        keys = ("stop_reason", "error", "finish", "steps", "tool_calls", "agent_time_s", "tool_time_s")
        self._write(f"## End ({self._now()})", _block({key: report[key] for key in keys if key in report}))

    def _now(self) -> str:
        return f"{time.monotonic() - self._started:.1f} s"

    def _write(self, *paragraphs: str) -> None:
        with self._path.open("a", encoding="utf-8") as stream:
            stream.write("".join(f"{text}\n\n" for text in paragraphs if text))


class Recorded:
    """Forward tool calls and keep each call, its result and its images in ``folder``."""

    def __init__(self, tools: RobotTools, folder: Path, transcript: Transcript) -> None:
        self.tools, self.folder, self.transcript = tools, folder, transcript
        self.specs = tools.specs
        self._calls = 0
        self._started = time.monotonic()

    @property
    def ended(self) -> bool:
        return self.tools.ended

    @property
    def scratch(self) -> Path:
        return self.tools.scratch

    @scratch.setter
    def scratch(self, folder: Path) -> None:
        self.tools.scratch = folder

    def call(self, name: str, arguments: Any, used_s: float) -> tuple[dict[str, Any] | str, dict[str, bytes]]:
        self._calls += 1
        started = time.monotonic()
        entry: dict[str, Any] = {
            "call": self._calls,
            "t_s": round(started - self._started, 2),
            "tool": name,
            "arguments": arguments,
        }
        self.transcript.calling(self._calls, name, arguments)
        try:
            data, images = self.tools.call(name, arguments, used_s)
        except Exception as error:
            entry["raised"] = f"{type(error).__name__}: {error}"
            self._write(entry)
            self.transcript.returned({"raised": entry["raised"]})
            raise
        entry["seconds"] = round(time.monotonic() - started, 2)
        if isinstance(data, str):
            files = [self.folder / f"{self._calls:03d}_{name}.md"]
            files[0].write_text(data, encoding="utf-8")
        else:
            entry["result"] = data
            files = [self.folder / f"{self._calls:03d}_{camera}.jpg" for camera in images]
            for file, image in zip(files, images.values()):
                file.write_bytes(image)
        self._write(entry)
        self.transcript.returned({} if isinstance(data, str) else data, files)
        return data, images

    def _write(self, entry: dict[str, Any]) -> None:
        with (self.folder / "calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _block(data: Any) -> str:
    """``data`` as a code block with one line per key, and per item of a list or a nested object."""
    if not data:
        return ""
    lines = []
    for key, value in data.items() if isinstance(data, Mapping) else [("", data)]:
        if isinstance(value, Mapping) and any(isinstance(item, Mapping) for item in value.values()):
            lines += [f"{key}.{name}: {_json(item)}" for name, item in value.items()]
        elif isinstance(value, list) and value and all(isinstance(item, Mapping) for item in value):
            lines += [f"{key}[{number}]: {_json(item)}" for number, item in enumerate(value)]
        else:
            lines.append(f"{key}: {_json(value)}" if key else _json(value))
    return _fenced("\n".join(lines))


def _fenced(text: str) -> str:
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}text\n{text}\n{fence}"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
