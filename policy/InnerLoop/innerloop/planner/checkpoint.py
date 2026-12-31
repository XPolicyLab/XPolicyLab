"""The checkpoint reviewer between two action groups: CONTINUE releases the pending group, REPLAN discards it.

Default: the local vision judge (Qwen3-VL-8B behind ``judge.ask`` on an RPent HTTP RPC server, e.g.
http://127.0.0.1:8116), asked one closed question about the three current images, so no codex quota is spent.
Fallback (``checkpoint_reviewer: codex`` or the judge unreachable): one low-effort codex turn without tools that
answers CONTINUE or REPLAN with a reason. A reviewer only approves or rejects; it never changes targets.
"""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

QUESTION = (
    "A robot arm just executed one motion. The expected visible outcome of that motion was: \"{expectation}\". "
    "The next motion would be: {next_motion}. Looking at the images (head camera, left wrist camera, right wrist "
    "camera), does the scene show the expected outcome with no visible failure (dropped or knocked-over object, "
    "missed grasp, collision) that would make the next motion unsafe? Answer yes or no."
)


def describe_group(group: dict) -> str:
    arms = group.get("active_arms")
    grippers = ", ".join(f"{arm} gripper {cmd.get('command')} {cmd.get('when')}" for arm, cmd in (group.get("grippers") or {}).items()
                         if cmd.get("command") != "keep")
    return f"move {arms} arm(s)" + (f" ({grippers})" if grippers else "")


def ask_judge(url: str, images: list[Path], question: str, timeout_s: float = 30.0) -> dict:
    payload = {"method": "judge.ask", "args": [], "session_id": None,
               "kwargs": {"images": [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in images],
                          "question": question, "choices": ["yes", "no"]}}
    request = urllib.request.Request(url.rstrip("/") + "/call", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout_s) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raw = exc.read()
    reply = json.loads(raw)
    if not isinstance(reply, dict) or not reply.get("ok"):
        raise RuntimeError(f"judge error: {str(reply)[:300]}")
    return reply.get("result") or {}


def judge_decision(url: str, images: list[Path], expectation: str, remaining: list) -> tuple[dict, dict]:
    next_motion = describe_group(remaining[0]) if remaining else "none"
    question = QUESTION.format(expectation=expectation.strip()[:500], next_motion=next_motion)
    started = time.monotonic()
    answer = ask_judge(url, images, question)
    verdict = str(answer.get("answer", "")).lower()
    confidence = float(answer.get("confidence", 0.0) or 0.0)
    detail = {"reviewer": "judge", "question": question, "answer": verdict, "confidence": confidence,
              "seconds": round(time.monotonic() - started, 2)}
    if verdict == "yes":
        return {"decision": "CONTINUE", "reason": f"reviewer saw the expected outcome (confidence {confidence:.2f})"}, detail
    reason = "reviewer did not see the expected outcome" if verdict == "no" else "reviewer was unsure of the expected outcome"
    return {"decision": "REPLAN", "reason": f"{reason} (answer {verdict or 'none'}, confidence {confidence:.2f})"}, detail


DECISION = re.compile(r"\b(CONTINUE|REPLAN)\b")


def parse_codex_decision(text: str) -> dict:
    """``{'decision', 'reason'}`` from a codex reply; REPLAN when no decision word is found."""
    try:
        value = json.loads(text[text.index("{"):text.rindex("}") + 1])
        decision = str(value.get("decision", "")).upper()
        if decision in ("CONTINUE", "REPLAN"):
            reason = str(value.get("reason") or "no reason given").strip()[:300] or "no reason given"
            return {"decision": decision, "reason": reason}
    except (ValueError, AttributeError):
        pass
    m = DECISION.search(text or "")
    if not m:
        return {"decision": "REPLAN", "reason": "reviewer gave no decision"}
    reason = (text[m.end():].strip(" :.-\n") or "no reason given")[:300]
    return {"decision": m.group(1), "reason": reason}
