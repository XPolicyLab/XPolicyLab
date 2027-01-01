"""Drives a single episode: opening the session, the model conversation, and writing the final record.

The model has a ``python`` tool, which executes a cell inside this process, and a ``finish`` tool, which ends the episode;
``recall_pictures`` brings back pictures that fell out of the window.  Cells from one reply run one after another, and the images
they request through ``robot.view`` arrive together in one follow-up ``user`` message.  The episode stops when the benchmark closes
it, at a ``finish`` call or at a cap (replies, time, a gateway giving up), scoring the scene as left; benchmark details sit in Session.
"""

from __future__ import annotations

import functools
import json
import re
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..cells.runner import CellRunner
from .dialogue import Dialogue, Picture
from .prompt import system_prompt
from .records import Records
from .scripted import ScriptedModel
from .session import Session
from .settings import Settings
from ..llm.chat import ChatModel, ModelError
from ..llm.claude import ClaudeModel
from ..llm.responses import ResponsesModel

#: run limit: the model API's "Maximum input tokens: 922,000" (developers.openai.com/api/docs/models/gpt-6.3-astra)
API_INPUT_TOKENS = 922_000
#: the deployment's API limit: at most 50 images in one request, this turn's pictures included (the deployment's stated
#: limit; deploy.yml:22 "at most 50 pictures per request")
IMAGES_PER_REQUEST = 50
#: run limit: "1 token is approximately 4 characters" of English text (help.openai.com/en/articles/4936856), an estimate
CHARS_PER_TOKEN = 4
#: run limit: the share of the input that tool results may take, shared by the replies of a default episode
RESULTS_SHARE = 0.5
#: run limit: longest tool result kept in the conversation (characters); the middle of a longer one is cut
RESULT_MAX = int(API_INPUT_TOKENS * RESULTS_SHARE / Settings.max_turns) * CHARS_PER_TOKEN

_END_OF = {"time": "time_limit", "stopped": "episode_over"}  #: by kind of ModelError
#: the texts of the unbounded loop profile (clock_texts)
CLOCK_CONTINUE = ("The episode is still running: {steps} steps are used so far, about {minutes:.0f} minutes of the time budget remain, "
                  "and finish has not been called. Keep working in python; call finish only once nothing more you could do would make "
                  "the result better.")
CLOCK_OVER = "No more actions are possible: the episode has ended. Call finish and give a short summary."
def recall_tool(per_turn: int) -> dict[str, Any]:
    """Pictures that were left out (their placeholders name them) come back on request."""
    return {"type": "function", "function": {
        "name": "recall_pictures",
        "description": "Show again pictures that were left out of the conversation (a placeholder names each one). They follow this "
                       f"turn's results, with the pictures of robot.view(), at most {per_turn} per turn.",
        "parameters": {"type": "object", "properties": {"numbers": {"type": "array", "items": {"type": "integer"},
                                                                    "description": "the picture numbers"}},
                       "required": ["numbers"]}}}


def with_recall(tools: list[dict], per_turn: int) -> list[dict]:
    """The tools with recall_pictures (re)described for ``per_turn`` pictures, in its place or at the end."""
    fresh = recall_tool(per_turn)
    name = fresh["function"]["name"]
    kept = [tool for tool in tools if tool.get("function", {}).get("name") != name]
    return kept + [fresh] if len(kept) == len(tools) else [fresh if tool.get("function", {}).get("name") == name else tool
                                                             for tool in tools]
#: a gateway's refusal of a request with too many pictures (DMX: "Exceeded maximum number of images (50) allowed in the request.")
_PICTURE_LIMIT = re.compile(r"maximum number of images \((\d+)\)", re.I)


def clipped(text: str) -> str:
    """At most RESULT_MAX characters of ``text`` kept: its head and tail, with a note on how much of the middle was cut."""
    extra = len(text) - RESULT_MAX
    if extra <= 0:
        return text
    cut = RESULT_MAX // 2
    return "\n".join((text[:cut], f"[{extra} characters skipped in the middle of this result]", text[cut + extra:]))


def _argument_text(arguments: Any) -> str:
    """A tool call's arguments as the JSON text the history keeps."""
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments or {})


class Episode:
    #: set by prepare(): seconds the session took to open, the conversation, the model client and the cell runner
    open_s: float | None = None
    dialogue: Dialogue | None = None
    model = None
    cells: CellRunner | None = None
    turns = cells_run = 0  #: replies taken, cells run
    end = "unknown"  #: why the episode ended
    finish: dict[str, str] | None = None  #: the arguments of the finish call

    def __init__(self, session: Session, settings: Settings, result_dir: Path):
        self.session, self.settings = session, settings
        self.records = Records(result_dir, session.info, name=session.record_name())
        self._start_clock(time.monotonic())
        self.began = self.agent_began
        self.tools, self.turn_pictures, self.errors = [], [], []
        self.robot_calls, self.card_parts = {}, {}
        self.tokens = {kind: 0 for kind in ("prompt", "completion", "cached", "reasoning")}

    def _start_clock(self, now: float) -> None:
        """The budget is the agent's own time, from when the episode is open; what gateway failures cost is given back, up to one
        more budget, so ``deadline`` is the latest end."""
        self.agent_began = now
        self.deadline = now + self.session.deadline_budgets * self.settings.budget_s

    # -- the whole episode -----------------------------------------------------------------------
    def run(self) -> None:
        try:
            for stage in (self.prepare, self.converse):
                stage()
        except Exception as exc:  # noqa: BLE001 - recorded; the scene is judged as it stands
            self._failed(exc)
        finally:
            self._wrap_up()

    def _failed(self, exc: Exception) -> None:
        """Called from the except clause, so format_exc still sees the exception."""
        self.end, written = "error", traceback.format_exc()
        self.errors.append(f"{type(exc).__name__}: {exc}")
        self.records.event(dict(kind="error", traceback=written))

    def prepare(self) -> None:
        session, s = self.session, self.settings
        session.open(s, self.records, functools.partial(self._new_picture, turn=True))  # attach(kind, image, caption)
        self._start_clock(time.monotonic())
        self.open_s = round(self.agent_began - self.began, 1)
        self.tools = session.tools()
        self.dialogue = Dialogue(system_prompt(session.prompt_folder()), images_max=min(s.images_max, IMAGES_PER_REQUEST),
                                 bytes_max=s.images_bytes_max, quality=s.jpeg_quality)
        self.model = self._model()
        self.cells = CellRunner(self.records.workspace, session.run_native, cpu_s=s.cell_cpu_s, idle_s=s.cell_idle_s, total_s=s.cell_total_s,
                                log=self.records.event)
        self.cells.start()
        text, self.card_parts = session.card(s)
        text += f"\n{self._limits_text()}; {session.timing_note()}\n"
        pictures = [self._new_picture(f"start_{cam}", image, f"{cam} at the start", pinned=True)
                    for cam, image in session.start_pictures()]
        self.tools = with_recall(self.tools, self._per_turn())
        self._started(text, pictures)

    def _model(self):
        s, log = self.settings, self.records.event
        if s.script:
            return ScriptedModel(s.script, log=log)
        if s.api not in ("anthropic", "openai", "responses"):
            raise ValueError(f"api {s.api!r} is not supported; the choices are openai, responses and anthropic")
        common = {"reasoning_effort": s.reasoning_effort, "max_tokens": s.max_tokens, "request_timeout_s": s.request_timeout_s,
                  "stream": s.stream, "log": log, "ca_file": s.ca_file or None}
        if s.api == "openai":
            return ChatModel(s.api_base, s.api_key(), s.model, **common)
        if s.api == "responses":
            return ResponsesModel(s.api_base, s.api_key(), s.model, system_in=s.system_in, **common)
        return ClaudeModel(s.api_base, s.api_key(), s.model, display=s.thinking_display, **common)

    def _counts_replies(self) -> bool:
        capped = self.settings.max_turns > 0  # replies are counted only with a cap and without the clock texts
        return capped and not self.settings.clock_texts

    def _limits_text(self) -> str:
        if not self._counts_replies():
            return f"Time for this episode: about {self.settings.budget_s / 60:.0f} minutes"
        return f"This episode allows at most {self.settings.max_turns} replies and {self.settings.budget_s / 60:.0f} minutes"

    def _minutes_left(self) -> float:
        return max(0.0, self.settings.budget_s - self._agent_seconds()) / 60

    def _started(self, text: str, pictures: list[Picture], **more) -> None:
        self.dialogue.user(text, pictures)
        self.records.write_text("prompt.md", self.dialogue.system + "\n\n" + text)
        self.records.event({"kind": "start", "settings": self._settings_record(), "card": self.card_parts,
                            "perception": self.session.perception, **more})

    # -- the conversation --------------------------------------------------------------------------
    def converse(self) -> None:
        continued = False  # the reply before called no tool and was answered
        while self.finish is None:
            if self._at_limit():
                return
            self._trim()
            try:
                reply = self.model.ask(self.dialogue.wire(), self.tools, deadline=self.deadline, stop=lambda: self.session.over)
            except ModelError as exc:
                if self._lower_picture_window(exc):
                    continue  # the same request again, with fewer pictures
                self.end = _END_OF.get(exc.kind, "gateway_error")
                if exc.kind not in _END_OF:
                    self.errors.append(str(exc))
                return
            calls = self._take(reply)
            if calls:
                self._answer_all(calls)
                continued = False
            elif not continued:
                continued = True
                self.dialogue.user(self._nudge_text())
                self.records.event({"kind": "nudge"})
            else:
                self.end = "no_tool_call"
                return
        self.end = "finish"

    def _nudge_text(self) -> str:
        if not self.settings.clock_texts:
            return self.session.nudge_text()
        return CLOCK_CONTINUE.format(steps=self.session.step or 0, minutes=self._minutes_left())

    def _lower_picture_window(self, exc: ModelError) -> bool:
        """After a refusal that names the gateway's picture limit N: at most N pictures from now on, and fewer than were refused, so the
        episode goes on.  False when that leaves no room beside the start pictures (the refusal stands)."""
        found = _PICTURE_LIMIT.search(str(exc)) if exc.kind == "refused" else None
        dialogue = self.dialogue
        if not found or dialogue is None:
            return False
        live = dialogue.live_counts()[0]
        allowed = min(int(found.group(1)), live - 1)
        if allowed <= dialogue.pinned_count():
            return False
        before, dialogue.images_max = dialogue.images_max, allowed
        self.records.event({"kind": "picture_limit", "limit": allowed, "was": before, "live": live})
        self.tools = with_recall(self.tools, self._per_turn())  # recall_pictures names the new per-turn count
        return True

    def _at_limit(self) -> bool:
        if self.session.over:
            self.end = "episode_over"
        elif 0 < self.settings.max_turns <= self.turns:
            self.end = "turn_limit"
        elif self.out_of_time():
            self.end = "time_limit"
        else:
            return False
        return True

    def out_of_time(self) -> bool:
        return self._agent_seconds() >= self.settings.budget_s or time.monotonic() >= self.deadline

    def _trim(self) -> None:
        dropped = self.dialogue.trim()
        if dropped:
            self.records.event({"kind": "pictures_dropped", "numbers": dropped, "total": self.dialogue.dropped,
                                "thinking_cleared": self.dialogue.thinking_cleared, "live": self.dialogue.live_counts()[0]})

    def _recall(self, numbers: Any) -> str:
        if not isinstance(numbers, list) or not numbers or not all(isinstance(n, int) and not isinstance(n, bool) for n in numbers):
            return "recall_pictures needs `numbers`: a list of picture numbers, e.g. [12, 17]."
        shown, other = [], []
        for number in dict.fromkeys(numbers):
            picture = self.dialogue.recall(number)
            if picture is None or picture in self.turn_pictures:
                other.append(number)
            else:
                self.turn_pictures.append(picture)
                shown.append(number)
        self.records.event({"kind": "pictures_recalled", "numbers": shown, "not": other})
        text = f"After this turn's results come pictures {shown}." if shown else "No picture to show."
        if other:
            text += f" Not shown: {other} (no such picture, or it is still in the conversation)."
        return text

    def _take(self, reply) -> list[dict[str, Any]]:
        """Put a reply into the conversation; its tool calls."""
        self.turns += 1
        for kind in self.tokens:
            self.tokens[kind] += reply.usage.get(kind, 0)
        calls = [self._normal(call, index) for index, call in enumerate(reply.calls)]
        send_back = self.settings.history_reasoning and self.settings.api == "openai"
        self.dialogue.assistant(reply.text, calls, reply.raw_message.get("_blocks"), reply.reasoning if send_back else None)
        self.records.event({"kind": "reply", "turn": self.turns, "text": reply.text, "reasoning": reply.reasoning,
                            "calls": [call["function"]["name"] for call in calls], "finish_reason": reply.finish_reason,
                            "usage": reply.usage, "seconds": round(reply.seconds, 2), "attempts": reply.attempts})
        return calls

    def _normal(self, call: dict[str, Any], index: int) -> dict[str, Any]:
        """A tool call in the form the history keeps: an id (made up when missing), a name and the arguments as JSON text."""
        named = call.get("id") or f"call_{self.turns}_{index}"
        function = call.get("function") or {}
        wanted = dict(name=str(function.get("name") or ""), arguments=_argument_text(function.get("arguments")))
        return dict(id=named, type="function", function=wanted)

    def _answer_all(self, calls) -> None:
        self.turn_pictures = []
        for call in calls:
            self.dialogue.tool(call["id"], self._answer(call["function"]["name"], call["function"]["arguments"]))
        pictures = self.pictures_of_turn()
        if pictures:
            skipped = len(self.turn_pictures) - len(pictures)
            note = f" ({skipped} older ones omitted; a turn shows no more than {self._per_turn()})" if skipped else ""
            self.dialogue.user(f"robot.view() pictures from this turn{note}:", pictures)
        self.session.results_shown()

    def _per_turn(self) -> int:
        """pictures one turn may add (the latest are kept): what the request's limit leaves beside the start pictures."""
        room = self.dialogue.images_max - self.dialogue.pinned_count()
        return room if room > 1 else 1

    def pictures_of_turn(self) -> list[Picture]:
        return self.turn_pictures[-self._per_turn():]

    def _answer(self, name: str, arguments: str) -> str:
        if self.finish is not None:
            return "Not run: this reply had already called finish."
        if self.session.over:
            return "Not run: " + self.session.over_text()
        try:
            given = json.loads(arguments or "{}")
            if not isinstance(given, dict):
                raise ValueError("expected one JSON object holding the arguments")
        except ValueError as exc:
            return f"The arguments for {name} could not be parsed ({exc}); pass them as one JSON object."
        if name == "finish":
            return self.call_finish(given)
        if name == "recall_pictures":
            return self._recall(given.get("numbers"))
        if name != "python":
            return f"{name!r} is not a tool here; the tools are python, recall_pictures and finish."
        code = given.get("code")
        if not isinstance(code, str) or not code.strip():
            return "The python tool takes one argument, `code`: the source to execute."
        text = self.run_cell(code)
        if self.settings.clock_texts:
            text += "\n" + self._clock_status()
        return text

    def _clock_status(self) -> str:
        step = self.session.step
        line = "" if step is None else f"-- {step} steps used so far; about {self._minutes_left():.0f} min of wall-clock time left"
        return line + (("\n" if line else "") + CLOCK_OVER if self.session.over else "")

    def call_finish(self, given: dict[str, Any]) -> str:
        self.finish = {key: str(given.get(key) or "") for key in ("status", "summary")}
        self.records.event({"kind": "finish", **self.finish})
        return self.session.finished_text()

    # -- cells -----------------------------------------------------------------------------------
    def run_cell(self, code: str) -> str:
        self.cells_run += 1
        session, before = self.session, self.session.step
        result = self.cells.run(code)
        for call in result.calls:
            self.robot_calls[call["name"]] = self.robot_calls.get(call["name"], 0) + 1
        after = session.step
        self.records.cell(self.cells_run, code, {
            "output": result.output, "error": result.error, "stopped": result.stopped, "restarted": result.restarted,
            "seconds": round(result.elapsed, 2), "calls": result.calls, "step_before": before, "step_after": after, "turn": self.turns})
        text = "\n— ".join((self._result_text(result), self._status_line(after, result.restarted)))
        if result.stopped or session.over:
            text += "\n" + session.over_text()
        if None not in (before, after) and after != before:
            self.records.frames(f"cell{self.cells_run:03d}", session.frames())
        return text

    @staticmethod
    def _result_text(result) -> str:
        text = result.output
        if result.error:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + result.error
        return clipped(text.strip("\n") or "(no output)")

    def _status_line(self, step, restarted) -> str:
        parts = ["" if step is None else f"{step} steps used so far", self._reply_count(),
                 "the session was started afresh, none of its variables kept" if restarted else ""]
        return " · ".join(part for part in parts if part)

    def _reply_count(self) -> str:
        return f"reply {self.turns} of {self.settings.max_turns}" if self._counts_replies() else ""

    def _new_picture(self, kind: str, image: np.ndarray, caption: str, pinned: bool = False, turn: bool = False) -> Picture:
        """A new picture of the dialogue, its file written; with ``turn``, also shown after this turn's results (what the
        session's attach callback does)."""
        made = self.dialogue.picture(image, caption, pinned=pinned, kind=kind)
        number, data = made.number, made.data
        made.file = self.records.picture(number, made.kind, data)
        if turn:
            self.turn_pictures.append(made)
        return made

    # -- the end ---------------------------------------------------------------------------------
    def _wrap_up(self) -> None:
        verdict = {}
        try:
            verdict = self.session.conclude(60.0) or {}
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"verdict: {exc}")
        for part in (self.cells, self.model, self.session):
            try:
                if part is not None:
                    part.close()
            except Exception:  # noqa: BLE001
                pass
        result = self._result(verdict)
        try:
            if self.dialogue is not None:
                self.records.write_json("transcript.json", self.dialogue.for_record())
            self.records.write_json("result.json", result)
        finally:
            self.records.close()

    def _which_episode(self, verdict) -> dict[str, Any]:
        try:
            head = self.session.result_fields(verdict)
        except Exception as exc:  # noqa: BLE001 - the record is still written
            head = {"task": self.session.info.get("task_name"), "seed": self.session.info.get("eval_seed")}
            self.errors.append(f"result fields: {exc}")
        return head if self.session.bench == "robodojo" else {"bench": self.session.bench, **head}

    def _result(self, verdict: dict[str, Any]) -> dict[str, Any]:
        dialogue = self.dialogue
        return {
            **self._which_episode(verdict),
            "step": verdict.get("step"), "verdict": verdict, "end": self.end,
            "finish": self.finish, "turns": self.turns, "cells": self.cells_run, "robot_calls": self.robot_calls, "tokens": self.tokens,
            "pictures": {"shown": len(dialogue.pictures) if dialogue else 0, "dropped": dialogue.dropped if dialogue else 0},
            "seconds": round(time.monotonic() - self.began, 1), "open_s": self.open_s, "gateway_lost_s": round(self._lost_seconds(), 1),
            "settings": self._settings_record(), "card": self.card_parts, "errors": self.session.errors + self.errors,
            "gigabrain_raasc": __version__, **self.session.report(self.finish)}

    def _lost_seconds(self) -> float:
        """Seconds the model client reports as lost to failed requests and retry pauses (0.0 when it keeps no such count)."""
        lost = getattr(self.model, "lost_s", None)
        return float(lost) if lost else 0.0

    def _agent_seconds(self) -> float:
        """Elapsed agent time: seconds since the session opened, minus the gateway's lost time capped at one budget."""
        given_back = min(self._lost_seconds(), self.settings.budget_s)
        return time.monotonic() - self.agent_began - given_back

    def _settings_record(self) -> dict[str, Any]:
        sent = {} if self.model is None else {"sent": self.model.settings()}  # what every request carried
        return {**self.settings.as_record(), **sent}
