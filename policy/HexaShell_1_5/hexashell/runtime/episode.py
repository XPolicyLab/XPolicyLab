"""One episode, from the first observation to the verdict.

The model works through two tools: ``python`` runs a cell in the sandboxed worker (the cell's
``robot.*`` calls come back here and are answered by the session, which drives the robot) and
``finish`` stops the episode.  After every reply its cells run in order; the pictures they asked
for with ``robot.look`` follow in one ``user`` message.  The loop ends when the benchmark ends the
episode, when the model calls ``finish``, or at a limit (replies, time, the gateway giving up); the
scene is then judged as it stands.  Before the conversation would outgrow the model's context window
(``context_window``, 256k), the model sums it up and the summary takes its place, as in OpenAI's Codex
(:mod:`hexashell.runtime.compaction`, :meth:`Episode._compact`).  With ``demonstration`` on, the model first
writes the episode's skill from one official demonstration of its task (:mod:`hexashell.runtime.demo`,
:meth:`Episode._watch_demo`).

What depends on the benchmark (observations, the ``robot`` calls, the task card, the verdict) is
the :class:`~hexashell.runtime.session.Session`'s; RoboDojo's is built by :func:`play`.
"""

from __future__ import annotations

import json
import os
import time
import traceback
import uuid
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..kernel.host import Kernel
from ..vision.overlay import jpeg
from . import card as cards
from . import compaction, demo, stream_exec
from .conversation import Conversation, data_url
from .llm import AnthropicGateway, Gateway, GatewayError
from .records import Records
from .session import Session

#: Longest tool result kept in the conversation (characters); the middle of a longer one is cut.
TOOL_TEXT_MAX = 16_000
#: Pictures one turn may add (the latest are kept).
PICTURES_PER_TURN = 8

TOOLS = [
    {"type": "function", "function": {
        "name": "python",
        "description": ("Run Python code in your persistent session (`robot`, `np` and `math` are defined; "
                        "variables stay between calls). Returns what the code printed, the value of a final "
                        "expression, and any error. Pictures from robot.look() follow the result."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Python code to run."}},
            "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": ("End your work on the episode: from then on the robot holds still, and the scene is judged "
                        "as it is. Call it when the scene matches the task's description, or when you cannot get "
                        "any further."),
        "parameters": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["done", "keep_partial", "stuck"],
                       "description": ("done: the scene matches the description; keep_partial: stop here to keep "
                                       "what has been achieved; stuck: no way forward.")},
            "summary": {"type": "string", "description": "What was achieved and what is missing, if anything."}},
            "required": ["status", "summary"]}}},
]

NUDGE = "Your reply had no tool call. Go on with the python tool, or call finish to end the episode."


@dataclass
class Settings:
    #: "openai" (chat completions) or "anthropic" (Messages API, for Claude)
    api: str = "openai"
    #: one endpoint, or several replicas of the same model separated by commas: each episode stays on one
    #: (runtime/llm.py), so its replica's prefix cache holds the conversation
    api_base: str = "https://api.openai.com/v1"
    api_key_file: str = "~/.config/hexashell/api-key"
    #: a private CA for the gateway's certificate (empty: the usual ones)
    ca_file: str = ""
    model: str = "gpt-6.2-astra"
    reasoning_effort: str = "xhigh"
    #: Anthropic only: what the thinking blocks show ("summarized" or "omitted")
    thinking_display: str = "summarized"
    max_tokens: int = 32000
    #: the model first writes the episode's own skill from one official demonstration of its task (runtime/demo.py,
    #: prompts/demo.md): on or off for every task alike
    demonstration: bool = False
    #: the first finish("done") of an episode does not end it yet: the model is shown the scene at the start and now, and
    #: how the demonstration ended, and asked to go through the result once more (prompts/finish.md)
    last_check: bool = False
    max_turns: int = 150
    budget_s: float = 5400.0
    nudges: int = 3
    #: the picture window (runtime/conversation.py): at most images_max pictures and images_bytes_max bytes of
    #: data URIs (as sent) per request; beyond either they are sampled evenly down to images_low and 70% of the bytes,
    #: the pictures not sent yet staying whole
    images_max: int = 20  # 0 disables both picture limits, independently of context compaction
    images_low: int = 10
    images_bytes_max: int = 10_000_000
    jpeg_quality: int = 90
    #: the model's context window in tokens, request and reply together: 256k.  The conversation is compacted
    #: before it would outgrow it, as in OpenAI's Codex (runtime/compaction.py); 0: never compacted
    context_window: int = 262_144
    #: compact once the next request is estimated at this many tokens; 0: at 90% of context_window (Codex's
    #: auto-compact limit).  Either way early enough for max_tokens and the summary prompt to fit in the window
    compact_limit: int = 0
    cell_cpu_s: float = 120.0
    cell_idle_s: float = 150.0
    cell_total_s: float = 1800.0
    sam3_url: str = ""
    request_timeout_s: float = 900.0
    #: stream the replies (the gateway allows each user only a few non-streaming requests a minute)
    stream: bool = True
    #: run complete statements as the reply's first Python call arrives (api openai, streamed; runtime/stream_exec.py).
    #: Earlier statements can have effects even if the rest of the reply is lost or malformed.
    stream_exec: bool = True
    #: api openai: every request of the episode carries one prompt_cache_key of its own, as Codex sends its
    #: conversation id, so that they find the cache of the requests before them (runtime/llm.py)
    prompt_cache_key: bool = True
    #: a Move that ends holding something says how wide (the gap between the pads), and so does robot.state()
    #: for a hand that holds something (robot/host.py)
    held_width: bool = True
    #: a gripper that reads closed fully is looked at in its wrist picture - empty, something thin
    #: between the fingertips, or unclear - after a close and after each move (vision/fingertips.py, robot/host.py);
    #: HEXASHELL_FINGERTIPS=0 turns it off
    fingertips: bool = True
    #: only for a self-hosted Qwen on vLLM (api openai): send each reply's reasoning back with it in the
    #: history (a "reasoning" key, which vLLM hands to the chat template as reasoning_content), as a model
    #: trained on whole conversations with their thinking expects.  Off by default; keep it off for
    #: gpt-6.2-astra and other hosted models (only short reasoning titles, unused; a gateway may refuse the key).
    history_reasoning: bool = False
    #: a vLLM server started with --data-parallel-size N behind one URL: N, and each episode's requests go
    #: to one of its engines (X-data-parallel-rank); 0: the header is not sent
    data_parallel_size: int = 0
    #: only for a self-hosted model behind a router: send the episode's name with every request
    #: (X-Session-Id), so that the router keeps the episode on one replica; off: the header is not sent
    session_header: bool = False

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Settings":
        """deploy.yml values, overridden by HEXASHELL_<NAME> environment variables."""
        out = cls()
        for f in fields(cls):
            value = cfg.get(f.name, getattr(out, f.name))
            env = os.environ.get("HEXASHELL_" + f.name.upper())
            if env is not None:
                value = env
            if value is None:
                continue
            if isinstance(value, (list, tuple)):  # api_base as a YAML list of replicas
                value = ",".join(str(v) for v in value)
            kind = type(getattr(out, f.name))
            if kind is bool and isinstance(value, str):
                value = value.strip().lower() in ("1", "true", "yes", "on")
            setattr(out, f.name, kind(value))
        return out

    def api_key(self) -> str:
        path = Path(self.api_key_file).expanduser() if self.api_key_file else None
        if path is not None and path.exists():
            return path.read_text().strip()
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError(f"no API key: {path} does not exist and OPENAI_API_KEY is not set")
        return key


def play(bridge, info: dict[str, Any], cfg: dict[str, Any], result_dir: Path) -> None:
    """A RoboDojo episode: XPolicyLab's observations arrive through ``bridge``."""
    from ..xpl.session import RoboDojoSession

    Episode(RoboDojoSession(bridge, info), Settings.from_config(cfg), Path(result_dir)).run()


class Episode:
    def __init__(self, session: Session, settings: Settings, result_dir: Path):
        self.session = session
        self.info = session.info
        self.s = settings
        self.rec = Records(result_dir, session.info, name=session.record_name())
        self.t0 = time.monotonic()
        # the budget is the agent's own time, from when the episode is open (a simulator may take minutes
        # to start): what gateway failures cost is given back, up to one more budget, so this is the
        # latest end
        self.t_agent = self.t0
        self.open_s: float | None = None
        self.deadline = self.t0 + 2 * settings.budget_s
        self.conv: Conversation | None = None
        self.gateway: Gateway | None = None
        self.kernel: Kernel | None = None
        self.stream_exec_active = False
        self.turn_pictures: list = []
        self.turns = 0
        self.cells = 0
        self.tokens = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
        self.robot_calls: dict[str, int] = {}
        self.end = "unknown"
        self.finish: dict[str, str] | None = None
        #: the demonstration's sheets that show how it ended, as sent: (caption, JPEG)
        self.demo_end: list[tuple[str, bytes]] = []
        self.checked: int | None = None  # the turn in which the last check was made,
        self.claimed: dict[str, str] | None = None  # and the finish("done") that it answered
        self.errors: list[str] = []
        self.used: dict[str, Any] = {}
        # context compaction (runtime/compaction.py): the estimated request size that sets it off (0: never),
        # how many so far, the reply count at the last one (a compaction needs a reply after the last), and the
        # last request's size as the gateway counted it with the messages it covered (None: not counted)
        self.compact_at = 0
        self.compactions = 0
        self._compacted_turn = 0
        self._counted: int | None = None
        self._counted_upto = 0

    # -- the whole episode -----------------------------------------------------------------------
    def run(self) -> None:
        try:
            self._setup()
            if self._watch_demo():
                self._loop()
        except Exception as exc:  # noqa: BLE001 - recorded; the scene is judged as it stands
            self.end = "error"
            self.errors.append(f"{type(exc).__name__}: {exc}")
            self.rec.event({"kind": "error", "traceback": traceback.format_exc()})
        finally:
            self._wrap_up()

    def _setup(self) -> None:
        session, s = self.session, self.s
        session.open(s, self.rec, self._attach)
        self.t_agent = time.monotonic()
        self.open_s = round(self.t_agent - self.t0, 1)
        self.deadline = self.t_agent + 2 * s.budget_s
        self.conv = Conversation(cards.system_prompt(session.prompt_folder()),
                                 images_max=s.images_max, images_low=s.images_low,
                                 bytes_max=s.images_bytes_max, quality=s.jpeg_quality)
        # the episode's name: its record's name and a random part, unique across policy machines; it
        # picks the replica, and with session_header it is sent as X-Session-Id
        name = f"{self.rec.dir.name}-{uuid.uuid4().hex[:8]}"
        if s.api == "anthropic":
            self.gateway = AnthropicGateway(s.api_base, s.api_key(), s.model, display=s.thinking_display,
                                            reasoning_effort=s.reasoning_effort, max_tokens=s.max_tokens,
                                            request_timeout_s=s.request_timeout_s, stream=s.stream, log=self.rec.event,
                                            ca_file=s.ca_file or None, session=name,
                                            session_header=s.session_header,
                                            data_parallel_size=s.data_parallel_size)
        elif s.api == "openai":
            self.gateway = Gateway(s.api_base, s.api_key(), s.model, reasoning_effort=s.reasoning_effort,
                                   max_tokens=s.max_tokens, request_timeout_s=s.request_timeout_s, stream=s.stream,
                                   log=self.rec.event, ca_file=s.ca_file or None,
                                   cache_key=f"hexashell-{uuid.uuid4().hex}" if s.prompt_cache_key else None,
                                   session=name, session_header=s.session_header,
                                   data_parallel_size=s.data_parallel_size)
        else:
            raise ValueError(f"unknown api {s.api!r}: use openai or anthropic")
        self.stream_exec_active = (s.stream_exec and s.api == "openai"
                                   and getattr(self.gateway, "stream", False))
        self.kernel = Kernel(self.rec.workspace, session.dispatch, cpu_s=s.cell_cpu_s, idle_s=s.cell_idle_s,
                             total_s=s.cell_total_s, proxy=session.proxy, log=self.rec.event)
        self.kernel.start()
        text, self.used = session.card(s)
        text += (f"\nYou have up to {s.max_turns} replies and {s.budget_s / 60:.0f} minutes for this episode; "
                 "the simulation stands still while you think.\n")
        pictures = [self._keep(self.conv.picture(image, f"{cam} at the start", pinned=True, kind=f"start_{cam}"))
                    for cam, image in session.start_pictures()]
        self.conv.user(text, pictures)
        self.conv.head = len(self.conv.messages)  # the system prompt and the task card stay through compactions
        self.compact_at = compaction.compact_at(s.context_window, s.max_tokens, s.compact_limit)
        self.rec.write_text("prompt.md", self.conv.messages[0]["content"] + "\n\n" + text)
        self.rec.event({"kind": "start", "settings": self._settings_record(), "card": self.used,
                        "perception": session.perception, "compact_at": self.compact_at})

    def _watch_demo(self) -> bool:
        """With a demonstration: one request without tool calls shows it after the task card, and the skill
        the model writes from it stays behind the card, through compactions too (runtime/demo.py).  It counts for the
        episode's time and tokens, not as a reply.  Without a skill (no text, a gateway failure) the episode goes on,
        and result.json says so.  False when the episode ended meanwhile."""
        conv, s = self.conv, self.s
        video = self.session.demo_video(s)
        if video is None:
            return True
        t0 = time.monotonic()
        sheets, steps = demo.pictures(video), demo.steps_in(video)
        images = [jpeg(sheet.image, s.jpeg_quality) for sheet in sheets]
        files = [self.rec.demo(f"{n:02d}_{sheet.name}.jpg", data)
                 for n, (sheet, data) in enumerate(zip(sheets, images), 1)]
        self.demo_end = [(sheet.caption, data) for sheet, data in zip(sheets, images)
                         if sheet.name.startswith(("first_and_last", "changed"))]
        self.rec.demo("prompt.md", demo.prompt(steps) + "\n")
        request = conv.wire() + [demo.request(sheets, [data_url(data) for data in images], steps)]
        skill, problem, attempts, usage, reasoning, ended = "", None, 0, {}, None, False
        while not skill and attempts < demo.ATTEMPTS:
            attempts += 1
            try:
                reply = self.gateway.ask(request, TOOLS, deadline=self.deadline, stop=lambda: self.session.over,
                                         tool_choice="none")
            except GatewayError as exc:
                problem, ended = str(exc), exc.kind in ("time", "stopped")
                if ended:
                    self.end = "time_limit" if exc.kind == "time" else "episode_over"
                break
            for k in self.tokens:
                self.tokens[k] += reply.usage.get(k, 0)
            usage, reasoning = reply.usage, reply.reasoning
            skill = compaction.summary_text(reply.text)
            problem = None if skill else (f"the reply had no text (finish_reason {reply.finish_reason}, "
                                          f"{len(reply.calls)} tool calls)")
        if skill:
            text = demo.HEADER.format(steps=steps) + skill
            conv.user(text)
            conv.head = len(conv.messages)
            self.session.end_state(demo.end_state(skill))
            self.rec.demo("skill.md", skill + "\n")
            self.rec.write_text("prompt.md",
                                (self.rec.dir / "prompt.md").read_text(encoding="utf-8") + "\n" + text + "\n")
        elif not ended:
            self.errors.append(f"no skill from the demonstration: {problem}")
        self.used["demo"] = {"video": video.name, "steps": steps, "skill": bool(skill), "words": len(skill.split())}
        self.rec.event({"kind": "demo_skill", "video": video.name, "pictures": files, "skill": skill or None,
                        "reasoning": reasoning, "problem": problem, "attempts": attempts, "usage": usage,
                        "seconds": round(time.monotonic() - t0, 2)})
        return not ended

    def _loop(self) -> None:
        s = self.s
        nudges = s.nudges
        while True:
            if self.session.over:
                self.end = "episode_over"
                return
            if self.turns >= s.max_turns:
                self.end = "turn_limit"
                return
            if self._agent_seconds() >= s.budget_s or time.monotonic() >= self.deadline:
                self.end = "time_limit"
                return
            dropped = self.conv.trim()
            if dropped:
                self.rec.event({"kind": "pictures_dropped", "sampling": "uniform_newest_whole", "numbers": dropped,
                                "total": self.conv.dropped,
                                "thinking_cleared": self.conv.thinking_cleared})
            if self._compaction_due():
                if not self._compact("context_limit"):
                    return
                continue  # the limits again: the summary took time
            self.turn_pictures = []
            early = None
            try:
                if self.stream_exec_active:
                    reply, early = stream_exec.ask(self, TOOLS)
                else:
                    reply = self.gateway.ask(self.conv.wire(), TOOLS, deadline=self.deadline,
                                             stop=lambda: self.session.over)
            except GatewayError as exc:
                if exc.kind == "context" and self._can_compact():
                    # longer than the window after all (the estimate fell short): compact, and ask again
                    if self._compact("context_refused"):
                        continue
                    return
                self.end = {"time": "time_limit", "stopped": "episode_over"}.get(exc.kind, "gateway_error")
                if exc.kind in ("refused", "context", "failing"):
                    self.errors.append(str(exc))
                return
            self.turns += 1
            for k in self.tokens:
                self.tokens[k] += reply.usage.get(k, 0)
            calls = [self._normalise(c, i) for i, c in enumerate(reply.calls)]
            self.conv.assistant(reply.text, calls, reply.raw_message.get("_blocks"),
                                reply.reasoning if self.s.history_reasoning and self.s.api == "openai" else None)
            self._count(reply)
            self.rec.event({"kind": "reply", "turn": self.turns, "text": reply.text,
                            "reasoning": reply.reasoning, "calls": [c["function"]["name"] for c in calls],
                            "finish_reason": reply.finish_reason, "usage": reply.usage,
                            "seconds": round(reply.seconds, 2), "attempts": reply.attempts})
            if not calls:
                if nudges <= 0:
                    self.end = "no_tool_call"
                    return
                nudges -= 1
                self.conv.user(NUDGE)
                self.rec.event({"kind": "nudge", "left": nudges})
                continue
            for i, call in enumerate(calls):
                answer = self._cell(*early) if i == 0 and early is not None else self._answer(call)
                self.conv.tool(call["id"], answer)
            if self.turn_pictures:
                pics = self.turn_pictures[-PICTURES_PER_TURN:]
                skipped = len(self.turn_pictures) - len(pics)
                intro = "Pictures from robot.look() in this turn" + (
                    f" (the first {skipped} were left out: at most {PICTURES_PER_TURN} per turn)" if skipped else "")
                self.conv.user(intro + ":", pics)
            self.session.pictures_shown()
            if self.finish is not None:
                self.end = "finish"
                return

    def _normalise(self, call: dict[str, Any], index: int) -> dict[str, Any]:
        function = call.get("function") or {}
        return {"id": call.get("id") or f"call_{self.turns}_{index}", "type": "function",
                "function": {"name": str(function.get("name") or ""),
                             "arguments": function.get("arguments") if isinstance(function.get("arguments"), str)
                             else json.dumps(function.get("arguments") or {})}}

    def _answer(self, call: dict[str, Any]) -> str:
        name = call["function"]["name"]
        if self.finish is not None or self.checked == self.turns:
            return "Not run: finish was called earlier in this reply."
        if self.session.over:
            return "Not run: " + self._over_text()
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("the arguments are not a JSON object")
        except ValueError as exc:
            return f"Could not read the arguments of {name}: {exc}. Send them as a JSON object."
        if name == "python":
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                return "python needs `code`: the Python source to run."
            return self._cell(code)
        if name == "finish":
            status = str(args.get("status") or "")
            if status == "done" and self.s.last_check and self.checked is None and self.turns < self.s.max_turns:
                return self._last_check(str(args.get("summary") or ""))
            self.finish = {"status": status, "summary": str(args.get("summary") or "")}
            self.rec.event({"kind": "finish", **self.finish})
            return "Finishing: the robot holds still from now on, and the scene is judged as it stands."
        return f"There is no tool named {name!r}; use python or finish."

    def _last_check(self, summary: str) -> str:
        """The first finish("done"): not the end yet, but the pictures to check the result by (runtime/demo.py)."""
        self.checked, self.claimed = self.turns, {"status": "done", "summary": summary}
        start = dict(self.session.start_pictures()).get("head")
        text, sheets = demo.last_check(start, self.session.frames().get("head"), self.demo_end)
        for sheet in sheets:
            self._attach("check", sheet.image, sheet.caption)
        for caption, data in self.demo_end:
            self.turn_pictures.append(self._keep(self.conv.picture(data, caption, kind="check_demo")))
        self.rec.event({"kind": "last_check", "summary": summary, "pictures": len(self.turn_pictures)})
        return text

    # -- context compaction (runtime/compaction.py) ----------------------------------------------
    def _count(self, reply) -> None:
        """Keep the conversation's size as the gateway counted it, the reply included: the prompt, and the reply's
        tokens that go back with it, including reasoning only when the history carries it."""
        usage = reply.usage
        if not usage.get("prompt"):
            self._counted = None  # no count (a gateway that reports none): the whole is estimated
            return
        back = usage.get("completion", 0)
        message = self.conv.messages[-1]
        if self.s.api != "anthropic" and not message.get("reasoning"):
            back -= usage.get("reasoning", 0)
        self._counted = usage["prompt"] + max(0, back)
        self._counted_upto = len(self.conv.messages)

    def _context_tokens(self) -> int:
        """The next request's estimated size (Codex's get_total_token_usage): the gateway's count of the last one
        and an estimate of what was added since; all of it estimated when there is no count."""
        if self._counted is None:
            return compaction.conversation_tokens(self.conv.messages, TOOLS)
        return self._counted + compaction.conversation_tokens(self.conv.messages[self._counted_upto:])

    def _can_compact(self) -> bool:
        """Compaction is on, and there is a reply to sum up since the last one."""
        return self.compact_at > 0 and self.turns > self._compacted_turn

    def _compaction_due(self) -> bool:
        return self._can_compact() and self._context_tokens() >= self.compact_at

    def _compact(self, reason: str) -> bool:
        """Codex's compaction: the model sums the conversation up, and the summary takes its place after the
        system prompt and the task card.  Without a summary the newest replies stay.  False when the episode
        ended meanwhile (time, the benchmark)."""
        conv, s = self.conv, self.s
        number = self.compactions + 1
        t0 = time.monotonic()
        before = self._context_tokens()
        if reason == "context_refused":  # the gateway counted more than the estimate
            before = max(before, s.context_window - s.max_tokens)
        size = len(conv.messages)
        self.rec.write_json(f"transcript_before_compaction_{number}.json", conv.for_record())
        request, left_out = conv.wire(), 0
        room = s.context_window - s.max_tokens - compaction.HEADROOM
        if before > room:  # the summary request would not fit: its oldest replies are left out beforehand
            request, left_out = compaction.without_oldest(request, conv.head, before - room)
        summary, problem, usage, attempts = "", None, {}, 0
        while True:
            attempts += 1
            try:
                reply = self.gateway.ask(compaction.summary_request(request), TOOLS, deadline=self.deadline,
                                         stop=lambda: self.session.over, tool_choice="none")
            except GatewayError as exc:
                if exc.kind in ("time", "stopped"):
                    self.end = "time_limit" if exc.kind == "time" else "episode_over"
                    self.rec.event({"kind": "compaction", "number": number, "reason": reason, "mode": "interrupted",
                                    "turn": self.turns, "problem": str(exc), "attempts": attempts,
                                    "seconds": round(time.monotonic() - t0, 2)})
                    return False
                if exc.kind == "context" and attempts < compaction.SUMMARY_ATTEMPTS:
                    request, n = compaction.without_oldest(request, conv.head, s.context_window // 20)
                    if n:
                        left_out += n
                        continue
                problem = str(exc)
                break
            usage = reply.usage
            for k in self.tokens:
                self.tokens[k] += usage.get(k, 0)
            summary = compaction.summary_text(reply.text)
            if not summary:
                problem = f"the reply had no text (finish_reason {reply.finish_reason}, {len(reply.calls)} tool calls)"
            break
        head = conv.messages[:conv.head]
        groups = compaction.replies(conv.messages, conv.head)
        if summary:
            text = (f"{compaction.SUMMARY_PREFIX}\n{summary}\n\n"
                    + self._compaction_note(number, "the conversation before it was replaced by the summary above."))
            messages, mode = head + [{"role": "user", "content": text}], "summary"
        else:
            kept, gone = compaction.newest_replies(conv.messages, conv.head, compaction.RETAINED_TOKENS)
            if gone:
                carried = [m for m in conv.messages[conv.head:groups[0][0]] if compaction.is_summary(m)]
                first = self.turns - len(groups) + 1  # the replies are numbered back from the last one
                what = (f"no summary could be made, so {_replies(first, first + gone - 1)} "
                        f"{'was' if gone == 1 else 'were'} left out with {'its' if gone == 1 else 'their'} cell "
                        f"outputs and pictures; {_replies(first + gone, self.turns)} "
                        f"{'follows' if first + gone == self.turns else 'follow'}.")
                note = self._compaction_note(number, what)
                messages = head + carried + [{"role": "user", "content": note}] + kept
                mode = "fallback"
            else:  # nothing to leave out: the conversation stays (and the next reply may try again)
                messages, mode = conv.messages, "failed"
        removed = conv.replace(messages)
        self._compacted_turn = self.turns
        if mode != "failed":
            self.compactions += 1
            self._counted = None
        self.rec.event({"kind": "compaction", "number": number, "reason": reason, "mode": mode, "turn": self.turns,
                        "tokens_before": before, "tokens_after": self._context_tokens(),
                        "compact_at": self.compact_at, "context_window": s.context_window,
                        "summary": summary or None, "problem": problem, "attempts": attempts,
                        "left_out_of_request": left_out, "usage": usage, "messages": [size, len(conv.messages)],
                        "replies": len(groups), "pictures_removed": removed,
                        "seconds": round(time.monotonic() - t0, 2)})
        return True

    def _compaction_note(self, number: int, what: str) -> str:
        """The line after a summary (or in place of one): where the episode stands, and what stayed."""
        where = f"reply {self.turns} of {self.s.max_turns}"
        if self.session.step is not None:
            where += f", step {self.session.step}"
        return (f"[Context compaction {number}, after {where}: {what} The Python session with its variables, the "
                "robot and the scene are as they were. Call robot.look() for current pictures.]")

    # -- cells -----------------------------------------------------------------------------------
    def _cell(self, code: str, before=None, result=None) -> str:
        self.cells += 1
        number = self.cells
        session = self.session
        if result is None:
            before = session.step
            result = self.kernel.run(code)
        for c in result.calls:
            self.robot_calls[c["name"]] = self.robot_calls.get(c["name"], 0) + 1
        text = result.output
        if result.error:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + result.error
        text = _clip(text.strip("\n") or "(no output)")
        after = session.step
        moved = after is not None and before is not None and after != before
        status = [f"{after} steps used" if after is not None else "",
                  f"reply {self.turns} of {self.s.max_turns}"]
        if result.restarted:
            status.append("the Python session was restarted")
        text += "\n— " + " · ".join(x for x in status if x)
        if result.stopped or session.over:
            text += "\n" + self._over_text()
        self.rec.cell(number, code, {"output": result.output, "error": result.error, "stopped": result.stopped,
                                     "restarted": result.restarted, "seconds": round(result.elapsed, 2),
                                     "calls": result.calls, "step_before": before, "step_after": after,
                                     "turn": self.turns})
        if moved:
            self.rec.frames(f"cell{number:03d}", session.frames())
        return text

    def _over_text(self) -> str:
        return self.session.over_text()

    def _attach(self, kind: str, image: np.ndarray, caption: str) -> None:
        self.turn_pictures.append(self._keep(self.conv.picture(image, caption, kind=kind)))

    def _keep(self, pic):
        pic.file = self.rec.picture(pic.number, pic.kind, pic.data)
        return pic

    # -- the end ---------------------------------------------------------------------------------
    def _wrap_up(self) -> None:
        verdict = None
        try:
            verdict = self.session.conclude(60.0)
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"verdict: {exc}")
        for closer in (self.kernel, self.gateway, self.session):
            try:
                if closer is not None:
                    closer.close()
            except Exception:  # noqa: BLE001
                pass
        v = verdict or {}
        try:
            steps = self.session.step  # counted by the policy: the actions it sent
        except Exception:  # noqa: BLE001 - the record is still written
            steps = None
        try:
            head = self.session.result_fields(v)
        except Exception as exc:  # noqa: BLE001 - the record is still written
            head = {"task": self.info.get("task_name"), "seed": self.info.get("eval_seed")}
            self.errors.append(f"result fields: {exc}")
        if self.session.bench != "robodojo":
            head = {"bench": self.session.bench, **head}
        result = {
            **head,
            "step": steps, "verdict": v,
            "end": self.end, "finish": self.finish or self.claimed,
            "turns": self.turns, "cells": self.cells, "robot_calls": self.robot_calls,
            "tokens": self.tokens, "compactions": self.compactions,
            # the share of the prompt tokens the gateway served from its cache (None: none counted)
            "cached_share": (round(self.tokens["cached"] / self.tokens["prompt"], 3) if self.tokens["prompt"] else None),
            "pictures": {"shown": len(self.conv.pictures) if self.conv else 0,
                         "dropped": self.conv.dropped if self.conv else 0,
                         "compacted": self.conv.compacted if self.conv else 0},
            "seconds": round(time.monotonic() - self.t0, 1), "open_s": self.open_s,
            "gateway_lost_s": round(self._lost_seconds(), 1),
            "settings": self._settings_record(), "card": self.used,
            "errors": self.session.errors + self.errors, "hexashell": __version__,
        }
        try:
            if self.conv is not None:
                self.rec.write_json("transcript.json", self.conv.for_record())
            self.rec.write_json("result.json", result)
        finally:
            self.rec.close()

    def _lost_seconds(self) -> float:
        """Seconds the gateway's failed attempts and the pauses after them took so far."""
        return float(getattr(self.gateway, "lost_s", 0.0) or 0.0)

    def _agent_seconds(self) -> float:
        """Seconds since the episode opened, less what gateway failures took (given back up to one budget)."""
        return time.monotonic() - self.t_agent - min(self._lost_seconds(), self.s.budget_s)

    def _settings_record(self) -> dict[str, Any]:
        s = {f.name: getattr(self.s, f.name) for f in fields(self.s)}
        s.pop("api_key_file", None)
        s["stream_exec_active"] = self.stream_exec_active
        if self.gateway is not None:
            s["sent"] = self.gateway.settings()  # what every request carried
        return s


def _replies(first: int, last: int) -> str:
    return f"reply {first}" if first == last else f"replies {first} to {last}"


def _clip(text: str) -> str:
    if len(text) <= TOOL_TEXT_MAX:
        return text
    head = text[: TOOL_TEXT_MAX * 5 // 8]
    tail = text[-TOOL_TEXT_MAX * 3 // 8:]
    return f"{head}\n[... {len(text) - len(head) - len(tail)} characters cut ...]\n{tail}"
