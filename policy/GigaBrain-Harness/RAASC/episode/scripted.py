"""Replays cells from a file in place of model replies.

With ``GIGABRAIN_RAASC_SCRIPT=path.py`` the file is cut into cells at every line beginning with ``# %%``; one cell is submitted
per turn, and after the last one the episode is finished with status ``keep_partial``.  Everything else (cell runner, robot,
records) is unchanged, which makes it possible to test the tools without calling a model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..llm.chat import Reply


def cells_of(text: str) -> list[str]:
    blocks = [[]]
    for line in text.splitlines():
        if line.startswith("# %%"):
            blocks.append([])
        else:
            blocks[-1].append(line)
    return ["\n".join(block).strip("\n") for block in blocks if any(line.strip() for line in block)]


def _script(path):
    """The script file and its cells."""
    source = Path(path).expanduser()
    return source, cells_of(source.read_text())


class ScriptedModel:
    asked = 0  #: replies given so far

    def __init__(self, path: str, *, log=None):
        self.path, self.cells = _script(path)

    def settings(self) -> dict[str, Any]:
        return dict(model="script:" + self.path.name, cells=len(self.cells))

    def ask(self, messages, tools, *, deadline=None, stop=None) -> Reply:
        name, arguments = "finish", {"status": "keep_partial", "summary": f"script {self.path.name} done"}
        if self.asked < len(self.cells):
            name, arguments = "python", {"code": self.cells[self.asked]}
        self.asked += 1
        call = {"id": f"script_{self.asked}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        return Reply("", [call], "tool_calls", {})

    def close(self) -> None:
        pass
