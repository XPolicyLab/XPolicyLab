# SPDX-License-Identifier: Apache-2.0
"""A model/tool feedback loop with no robot, simulator or lifecycle dependencies.

Separation of orchestration, request context and tool routing keeps environment
admission, images and cleanup with the caller; this module never reads a native
verdict or launches a process.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import json
import math
import time
from typing import Any, Callable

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
        "description": ("End the episode now; the scene is judged as it is. The episode ends by itself the moment "
                        "the task is complete, so only call this when nothing you can still do would raise the "
                        "score."),
        "parameters": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["no_budget", "stuck", "keep_partial"],
                       "description": ("no_budget: what is left cannot cover another attempt; stuck: no way "
                                       "forward; keep_partial: more attempts would risk the partial result.")},
            "summary": {"type": "string", "description": "What was achieved and what is missing."}},
            "required": ["status", "summary"]}}},
]

NUDGE = ("The episode is still running, so the task is not complete yet (it ends by itself the moment it is). "
         "Continue with the python tool; call finish only if nothing you can still do would raise the score.")


def normalize_call(call: dict[str, Any], turn: int, index: int) -> dict[str, Any]:
    """Normalize provider spelling without altering source calls or argument text."""
    function = call.get("function") or {}
    arguments = function.get("arguments")
    return {"id": call.get("id") or f"call_{turn}_{index}", "type": "function",
            "function": {"name": str(function.get("name") or ""),
                         "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {})}}


def parse_arguments(call: dict[str, Any]) -> dict[str, Any]:
    """Decode a tool object. ValueError is correctable model feedback, not an infra failure."""
    arguments = json.loads(call["function"].get("arguments") or "{}")
    if not isinstance(arguments, dict):
        raise ValueError("the arguments are not a JSON object")
    return arguments


@dataclass(frozen=True)
class LoopLimits:
    max_turns: int
    deadline_monotonic: float
    nudges: int = 3
    history_reasoning: bool = False

    def __post_init__(self):
        if type(self.max_turns) is not int or self.max_turns < 0:
            raise ValueError("max_turns must be a nonnegative integer")
        if type(self.nudges) is not int or self.nudges < 0:
            raise ValueError("nudges must be a nonnegative integer")
        if not math.isfinite(self.deadline_monotonic):
            raise ValueError("deadline_monotonic must be finite")


@dataclass
class LoopResult:
    end: str
    turns: int
    tool_calls: int
    usage: dict[str, int]
    errors: list[str] = field(default_factory=list)
    finish: dict[str, str] | None = None


class AgentLoop:
    """Send context, execute calls in order, append feedback, and repeat.

    execute(call) must return tool text, including an explicit Not run response
    when an earlier call finished the episode. after_turn() publishes the images
    collected by those calls and acknowledges which pictures the model was shown.
    event('reply', ...) is emitted before execute, allowing the harness to update
    its turn number and reset only that turn's image buffer.
    """
    def __init__(self, conversation, model, tools: list[dict], execute: Callable,
                 limits: LoopLimits, *, stop_reason: Callable[[], str | None] = lambda: None,
                 finish_result: Callable[[], dict | None] = lambda: None,
                 nudge_text: str = NUDGE, event: Callable[[str, dict], None] = lambda *_: None,
                 before_turn: Callable[[], None] = lambda: None,
                 after_turn: Callable[[], None] = lambda: None,
                 model_error_types: tuple[type[Exception], ...] = (),
                 recover_no_action: Callable[[], str] | None = None,
                 request_observer: Callable[[int, list, list], None] | None = None):
        self.conversation, self.model, self.tools = conversation, model, tools
        self.execute, self.limits = execute, limits
        self.stop_reason, self.finish_result = stop_reason, finish_result
        self.nudge_text, self.event = nudge_text, event
        self.before_turn, self.after_turn = before_turn, after_turn
        self.model_error_types = model_error_types
        self.turns = self.tool_calls = 0
        self.usage = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
        self.errors: list[str] = []
        self._started = False
        self.recover_no_action = recover_no_action
        self._length_recovered = False
        self.request_observer = request_observer

    def _result(self, end: str) -> LoopResult:
        return LoopResult(end, self.turns, self.tool_calls, dict(self.usage),
                          list(self.errors), self.finish_result())

    def _expired(self) -> bool:
        return time.monotonic() >= self.limits.deadline_monotonic

    def run(self) -> LoopResult:
        """Run once. Reusing a loop object must never silently replay tools."""
        if self._started:
            raise RuntimeError("An AgentLoop can only run once")
        self._started = True
        nudges = self.limits.nudges
        while True:
            reason = self.stop_reason()
            if reason:
                return self._result(reason)
            if self.turns >= self.limits.max_turns:
                return self._result("turn_limit")
            if self._expired():
                return self._result("time_limit")
            dropped = self.conversation.trim()
            if dropped:
                self.event("pictures_dropped", {"numbers": dropped,
                           "total": self.conversation.dropped,
                           "thinking_cleared": self.conversation.thinking_cleared})
            try:
                messages = self.conversation.wire()
                if self.request_observer is not None:
                    self.request_observer(self.turns + 1, copy.deepcopy(messages), copy.deepcopy(self.tools))
                reply = self.model.ask(messages, self.tools,
                                       deadline=self.limits.deadline_monotonic,
                                       stop=lambda: bool(self.stop_reason()))
            except self.model_error_types as error:
                kind = getattr(error, "kind", None)
                if kind in {"refused", "failing"}:
                    self.errors.append(str(error))
                self.event("model_error", {"kind": kind, "message": str(error)})
                return self._result({"time": "time_limit", "stopped": "episode_over"}.get(kind, "gateway_error"))

            self.turns += 1
            for key in self.usage:
                self.usage[key] += reply.usage.get(key, 0)
            calls = [normalize_call(call, self.turns, index) for index, call in enumerate(reply.calls)]
            self.tool_calls += len(calls)
            self.conversation.assistant(reply.text, calls, reply.raw_message.get("_blocks"),
                                        reply.reasoning if self.limits.history_reasoning else None)
            self.event("reply", {"turn": self.turns, "text": reply.text, "reasoning": reply.reasoning,
                       "calls": [call["function"]["name"] for call in calls],
                       "finish_reason": reply.finish_reason, "usage": reply.usage,
                       "seconds": reply.seconds, "attempts": reply.attempts})
            # The transport also rejects late replies. This gate ensures a custom
            # model client cannot turn an archived late answer into robot actions.
            if not calls:
                if self._expired():
                    return self._result("time_limit")
                if reply.finish_reason == "length" and self.recover_no_action is not None:
                    if self._length_recovered:
                        return self._result("no_tool_call")
                    self._length_recovered = True
                    if nudges > 0:
                        nudges -= 1
                    self.conversation.user(self.recover_no_action())
                    self.event("no_action_recovery", {"reason": "output_limit", "remaining_nudges": nudges})
                    continue
                if nudges <= 0:
                    return self._result("no_tool_call")
                nudges -= 1
                self.conversation.user(self.nudge_text)
                self.event("nudge", {"left": nudges})
                continue
            self._length_recovered = False
            nudges = self.limits.nudges
            self.before_turn()
            expired = False
            for call in calls:
                if self._expired():
                    expired = True
                    text = "Not run: actor wall-time limit reached before this tool call."
                else:
                    text = self.execute(call)
                self.conversation.tool(call["id"], text)
            self.after_turn()
            if expired:
                return self._result("time_limit")
            if self.finish_result() is not None:
                return self._result("finish")
