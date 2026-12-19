"""Driver "mock": a scripted optimizer for dry runs and tests; no model is called.

It appends one tagged item to the task notes' Throughout section (or the file's end) and returns
a proposal in the format instructions.md asks for. HPP_MOCK_EDIT overrides the appended line,
HPP_MOCK_PATH the repo-relative file it edits (to test the guard).
"""
import json
import os
import re
import time
from pathlib import Path

from outer.drivers import DriverResult

LINE = "- Before releasing a bowl, look at a wrist image to confirm it sits inside the bowl below."


def run(req):
    start = time.monotonic()
    task = re.search(r"^Task: (\w+)", req.prompt, re.M)
    task = task.group(1) if task else "unknown"
    rel = os.environ.get("HPP_MOCK_PATH", f"notes/tasks/{task}.md")
    line = os.environ.get("HPP_MOCK_EDIT", LINE)
    path = Path(req.workdir) / rel
    text = path.read_text() if path.is_file() else ""
    if "\n## Throughout\n" in text:
        head, tail = text.split("\n## Throughout\n", 1)
        body, sep, rest = tail.partition("\n## ")
        text = head + "\n## Throughout\n" + body.rstrip("\n") + "\n" + line + "\n" + ("\n## " + rest if sep else "")
    else:
        text = text + ("" if text.endswith("\n") or not text else "\n") + line + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    proposal = {"summary": "mock: one inferred check before release", "files": [rel],
                "hypotheses": [{"id": "H1", "change": "check nesting before release",
                                "expect": "fewer S2 re-grasps", "measure": "S2 attempts per episode"}],
                "handbook_proposals": []}
    final = "Mock proposal.\n\n```json\n" + json.dumps(proposal, indent=1) + "\n```\n"
    if req.log_dir:
        Path(req.log_dir).mkdir(parents=True, exist_ok=True)
        (Path(req.log_dir) / "driver.jsonl").write_text(json.dumps({"mock": True, "edited": rel}) + "\n")
    return DriverResult(ok=True, final_text=final, turns=1, wall_s=time.monotonic() - start, stop_reason="done",
                        transcript=str(Path(req.log_dir or ".") / "driver.jsonl"))
