"""The decision loop of one episode: the model writes code cells, and each cell's outcome and fresh images go back to it.

It runs on its own thread for the whole episode. The evaluator's requests never wait on it longer than the keepalive time (bridge.py). The
loop has no notion of being finished: only the evaluator ends an episode.
"""
from __future__ import annotations

import json
import re
import traceback
import threading
from collections import deque

from . import observe, prompt, sandbox
from .bridge import CAMERAS, EpisodeOver
from .client import InfrastructureFailure
from .robo import Robo
from .tools import Failed

CELL_TIME_LIMIT_S = 60.0
CALL_SUMMARY_LIMIT = 30
IMAGE_MESSAGES_KEPT = 8    # besides the first views, this many of the latest messages keep their images, so that requests stay small in a long episode ...
IMAGE_MESSAGES_DROPPED = 8 # ... and older ones lose them this many at a time, so that most requests start as the last one did and the service can reuse its work; each time the conversation goes on under a new cache key
IMAGE_GONE = "(this image is no longer shown)"
ACTUATION_ROBO_CALLS = frozenset({
    "pick", "place", "move", "shift", "grip", "stroke", "tap", "turn", "both", "home",
})
ACTIVE_PERCEPTION_OR_PLAN_CALLS = frozenset({
    "locate", "locate_at", "segment", "mask", "point", "triangulate", "project",
    "footprint", "register", "spatial_relation", "reach", "estimate",
    "hold_point", "opening_for", "hand", "turned", "second_look", "show", "watch", "look",
})
EMPTY_NOOP_AUDIT_THRESHOLD = 4
EMPTY_NOOP_AUTO_REVIEW_CELLS = 6
IDLE_COST_WARNING_CELLS = 12
MAX_MISSING_TOOL_RESPONSES = 3
_VERDICT_RE = re.compile(
    r"(?:[-*][ \t]+)?(?:final[ \t]+)?verdict[ \t]*[:-][ \t]*(COMPLETE|INCOMPLETE|UNCERTAIN)",
    re.IGNORECASE,
)


def _parse_second_look_verdict(opinion) -> str:
    """Require a standalone final verdict; conflicting verdicts cannot establish completion."""
    if not isinstance(opinion, str) or not opinion.strip() or opinion.startswith("No answer this time:"):
        return "unavailable"
    # The reviewer may wrap the whole line, label or verdict in Markdown.
    plain = opinion.replace("**", "").replace("`", "")
    lines = plain.strip().splitlines()
    final = _VERDICT_RE.fullmatch(lines[-1].strip()) if lines else None
    if not final:
        return "uncertain"
    verdict = final[1].lower()
    if verdict == "complete":
        for line in lines[:-1]:
            earlier = _VERDICT_RE.fullmatch(line.strip())
            if earlier and earlier[1].lower() != verdict:
                return "uncertain"
    return verdict


PYTHON_TOOL = {"type": "function", "name": "python",
               "description": "Run one code cell in this episode's persistent Python namespace. Variables and functions stay for later cells. Returns what the cell "
                              "printed, the value of its last expression, an error if it stopped, and what its robo calls did.",
               "parameters": {"type": "object", "properties": {"checklist": {"type": "string", "description": "Where the job stands as you start this cell: each item of your "
                                                                             "checklist, whether a fresh measurement has confirmed it, and the steps it may still use."},
                                                               "code": {"type": "string", "description": "Python source of one code cell."}},
                              "required": ["checklist", "code"], "additionalProperties": False}}


class Agent:
    def __init__(self, client, tools, bridge):
        self.client = client
        self.tools = tools
        self.bridge = bridge
        self._trace = deque()
        self._trace_lock = threading.Lock()
        self.items = []
        self.images_dropped = 0    # how many image messages after the first have lost their images
        self.decisions = 0
        self.cells = 0
        self._consecutive_noop_cells = 0
        self._consecutive_idle_cells = 0
        self._consecutive_wait_only_cells = 0
        self._ever_actuated = False
        self._second_look_verdict = None
        self._auto_review_attempts = 0
        self.idle_cost_warnings = 0
        self._last_dispatched = []
        self.session = sandbox.Session(time_limit_s=CELL_TIME_LIMIT_S, robo_class=Robo)
        tools.ask_fresh = self._ask_fresh

    def drain_trace(self):
        with self._trace_lock:
            result = list(self._trace)
            self._trace.clear()
        return result

    # -- messages ---------------------------------------------------------------------------------
    @staticmethod
    def _content(parts) -> list:
        content = []
        for part in parts:
            if part["type"] == "text":
                content.append({"type": "input_text", "text": part["text"]})
            else:
                content.append({"type": "input_image", "image_url": part["image_url"]["url"]})
        return content

    def _user(self, parts):
        self.items.append({"role": "user", "content": self._content(parts)})

    def _conversation(self) -> list:
        """The conversation as sent: everything, except the images of messages neither among the first nor the latest."""
        rows = [index for index, item in enumerate(self.items) if item.get("role") == "user" and any(part.get("type") == "input_image" for part in item["content"])]
        if len(rows) - 1 - self.images_dropped > IMAGE_MESSAGES_KEPT + IMAGE_MESSAGES_DROPPED:
            self.images_dropped += IMAGE_MESSAGES_DROPPED
            self.client.new_cache_key()
        gone = set(rows[1:1 + self.images_dropped])
        return [{**item, "content": [{"type": "input_text", "text": IMAGE_GONE} if part.get("type") == "input_image" else part for part in item["content"]]} if index in gone else item
                for index, item in enumerate(self.items)]

    def _ask_fresh(self, observation, question) -> str:
        text = "Instruction: " + observation.instruction + ("" if question is None else "\n\nQuestion: " + question)
        opinion = self.client.ask_fresh(prompt.SECOND_LOOK, self._content([{"type": "text", "text": text}, *self._camera_parts(observation)]))
        self._second_look_verdict = _parse_second_look_verdict(opinion)
        return opinion

    def _camera_parts(self, observation):
        parts = []
        for camera in CAMERAS:
            if camera in observation.images:
                parts += observe.jpeg_part(observation.images[camera], f"{camera} at step {observation.step}:")
        return parts

    def _status(self, observation) -> dict:
        tools = self.tools
        row = {"arms": {arm: {key: value for key, value in tools.arm_state(observation, arm).items() if key != "joints"} for arm in ("left", "right")},
               "steps_used": observation.step, "home_steps": tools.home_steps(observation)}
        holds = self.bridge.keepalive_unreported
        if holds:
            row["hold_steps_while_deciding"] = holds
            self.bridge.keepalive_unreported = 0
        return row

    # -- cells ------------------------------------------------------------------------------------
    def _run_cell(self, code: str) -> dict:
        """Run one cell to its end, carrying out its robo requests on this thread."""
        self.cells += 1
        tools = self.tools
        tools.calls = []
        self._last_dispatched = []
        started_step = self.bridge.current().step
        try:
            cell = self.session.compile(code)
        except (sandbox.SandboxViolation, SyntaxError) as error:
            return {"status": "rejected", "error": {"type": type(error).__name__, "message": str(error)}, "steps": 0}
        event = cell.begin()
        while event.kind != "done":
            method = event.method
            self._last_dispatched.append(method)
            before_action = self.bridge.current().step if method in ACTUATION_ROBO_CALLS else None
            try:
                value = tools.dispatch(method, dict(event.arguments))
                reply = sandbox.Reply.ok(value)
            except Failed as failed:
                reply = sandbox.Reply.failure(str(failed), failed.result)
            except Exception as error:   # misuse, or a defect here: the cell learns of it, the episode goes on
                if not isinstance(error, (ValueError, KeyError, TypeError)):
                    self.client._log("robo_call_failed", method=event.method, trace=traceback.format_exc()[-2000:])
                reply = sandbox.Reply.error(f"{type(error).__name__}: {error}")
            # Invalidate at the motion, not at cell end: a later review sees the new pose.
            if before_action is not None and self.bridge.current().step > before_action:
                self._second_look_verdict = None
                self._auto_review_attempts = 0
            event = cell.resume(reply)
        result = {key: value for key, value in event.summary.items() if value not in (None, "", False, [])}
        result.pop("namespace", None)
        calls = tools.calls
        if calls:
            # The final action or failure is the starting point for the next decision.
            result["robo_calls"] = calls[-CALL_SUMMARY_LIMIT:]
            if len(calls) > CALL_SUMMARY_LIMIT:
                result["robo_calls_not_listed"] = len(calls) - CALL_SUMMARY_LIMIT
        result["steps"] = self.bridge.current().step - started_step
        return result

    # -- the loop ---------------------------------------------------------------------------------
    def run(self):
        """Decide until the episode is over."""
        try:
            self._loop()
        except EpisodeOver:
            pass
        except InfrastructureFailure as error:
            if not self.client.ended.is_set():
                self.bridge.fail(error)
        except BaseException as error:
            self.bridge.fail(error)
            self.client._log("agent_failed", error_type=type(error).__name__, trace=traceback.format_exc()[-2000:])
        finally:
            self.session.close()

    def _loop(self):
        observation = self.bridge.wait_observation()
        self.tools.ctl.begin(observation)
        instructions = prompt.system_prompt()
        missing_calls = 0
        self._user([{"type": "text", "text": "Instruction: " + observation.instruction + "\n\nRobot now:\n" + json.dumps(self._status(observation))},
                    *self._camera_parts(observation)])
        while True:
            raw = self.client.complete(instructions, self._conversation(), [PYTHON_TOOL])
            self.decisions += 1
            calls = [item for item in raw.get("output") or [] if isinstance(item, dict) and item.get("type") == "function_call"]
            for item in raw.get("output") or []:
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    self.items.append({key: value for key, value in item.items() if key != "status"})
                if isinstance(item, dict) and item.get("type") == "message":
                    text = " ".join(c.get("text", "") for c in item.get("content", []) if isinstance(c, dict))
                    if text:
                        self.items.append({"role": "assistant", "content": [{"type": "output_text", "text": text}]})
            if not calls:
                missing_calls += 1
                self.client._log("missing_tool_call", turn=self.decisions, consecutive=missing_calls)
                if missing_calls >= MAX_MISSING_TOOL_RESPONSES:
                    raise InfrastructureFailure("Model repeatedly omitted the required tool call")
                self._user([{"type": "text", "text": "Reply with one python call."}])
                continue
            missing_calls = 0
            for call in calls:
                self.items.append({"type": "function_call", "call_id": call.get("call_id"), "name": call.get("name"), "arguments": call.get("arguments")})
                result = self._answer(call)
                self.items.append({"type": "function_call_output", "call_id": call.get("call_id"), "output": json.dumps(result, ensure_ascii=False, default=str)})
                with self._trace_lock:
                    self._trace.append({'policy_step': self.bridge.current().step,
                                        'kind': 'code_cell', 'arguments': call.get('arguments'),
                                        'result': result})
                self._after_cell(result)

    def _answer(self, call) -> dict:
        if call.get("name") != "python":
            return {"status": "rejected", "error": {"type": "UnknownTool", "message": "the only tool is python"}, "steps": 0}
        try:
            code = json.loads(call.get("arguments") or "{}").get("code")
        except (ValueError, AttributeError):
            code = None
        if not isinstance(code, str) or not code.strip():
            return {"status": "rejected", "error": {"type": "ValueError", "message": "python takes a checklist and the code as a string"}, "steps": 0}
        return self._run_cell(code)

    def _after_cell(self, result):
        """Report observations and advisory feedback without issuing robot actions."""
        observation = self.bridge.current()
        parts = list(self.tools.attachments)
        self.tools.attachments = []
        robo_calls = result.get("robo_calls") or []
        dispatched = list(self._last_dispatched)
        had_actuation = any(
            isinstance(c, dict) and c.get("call") in ACTUATION_ROBO_CALLS
            for c in robo_calls
        )
        had_active_perception_or_plan = any(
            method in ACTIVE_PERCEPTION_OR_PLAN_CALLS for method in dispatched
        )
        steps = int(result.get("steps") or 0)
        if steps > 0:
            self._consecutive_noop_cells = 0
            self._consecutive_idle_cells = 0
            if had_actuation:
                self._ever_actuated = True
                self._consecutive_wait_only_cells = 0
                parts = [{"type": "text", "text": "Robot now:\n" + json.dumps(self._status(observation))}, *self._camera_parts(observation), *parts]
            else:
                # Non-actuation motion (e.g., robo.wait / robo.watch / robo.look only): require verified COMPLETE before suggesting fast-wait.
                self._consecutive_wait_only_cells += 1
                header = "Robot now:\n" + json.dumps(self._status(observation))
                if self._consecutive_wait_only_cells >= 2:
                    if self._ever_actuated and self._second_look_verdict == "complete" and self._consecutive_wait_only_cells >= 3:
                        header = (
                            f"Notice: {self._consecutive_wait_only_cells} consecutive cells performed only wait/inspection without "
                            "manipulation actions, yet the episode is STILL ACTIVE. If a safe corrective fix is needed, perform it now. "
                            "Otherwise, ONLY if your careful multi-view check and robo.second_look() (Verdict: COMPLETE) leave you completely "
                            "certain that every observable requirement is satisfied and further contact would risk disturbing completed work, "
                            "finish cleanly with one large robo.wait(1000) call instead of small repeated waits.\n\n"
                            + header
                        )
                    else:
                        header = (
                            f"Notice: {self._consecutive_wait_only_cells} consecutive cells performed only wait/inspection without "
                            "manipulation actions, yet the episode is STILL ACTIVE (the evaluator has NOT confirmed completion). "
                            "Do NOT wait blindly. Carefully re-read the instruction and Scoring, inspect all camera views "
                            "(and take a safe close/oblique wrist view if depth, alignment or closure could be hidden), and call "
                            "robo.second_look() to check for any overlooked unmet condition before concluding.\n\n"
                            + header
                        )
                parts = [{"type": "text", "text": header}, *self._camera_parts(observation), *parts]
        else:
            self._consecutive_noop_cells += 1
            self._consecutive_wait_only_cells += 1
            is_idle_cell = result.get("status") == "complete" and not had_active_perception_or_plan
            if self._ever_actuated and is_idle_cell:
                self._consecutive_idle_cells += 1
            else:
                self._consecutive_idle_cells = 0

            # Only the main model can request a terminal wait, even after a positive audit.
            if self._consecutive_idle_cells == IDLE_COST_WARNING_CELLS:
                self.idle_cost_warnings += 1
                self.client._log(
                    "idle_cost_warning",
                    step=observation.step,
                    consecutive_idle_cells=self._consecutive_idle_cells,
                    second_look_verdict=self._second_look_verdict or "none",
                )

            extra_review = ""
            if (
                self._ever_actuated
                and self._consecutive_idle_cells >= EMPTY_NOOP_AUTO_REVIEW_CELLS
                and (
                    (self._second_look_verdict is None and self._auto_review_attempts == 0)
                    or (self._second_look_verdict == "unavailable" and self._auto_review_attempts < 2)
                )
            ):
                self._auto_review_attempts += 1
                opinion = self._ask_fresh(
                    observation,
                    "Carefully inspect all views against every clause of the instruction and Scoring. "
                    "Identify any unmet condition or hidden depth/alignment/closure issue, or confirm if everything visible looks complete.",
                )
                if opinion:
                    extra_review = f"\n\nIndependent visual audit (second_look, verdict={self._second_look_verdict}): {opinion}"

            if self._ever_actuated and self._consecutive_idle_cells >= EMPTY_NOOP_AUDIT_THRESHOLD:
                verdict = self._second_look_verdict
                if verdict == "complete":
                    notice = (
                        f"Notice: {self._consecutive_idle_cells} consecutive summary-only cells produced 0 steps after physical work "
                        "and an independent visual audit (Verdict: COMPLETE), yet the episode is STILL ACTIVE. Do NOT repeat zero-step prints. "
                        "Either perform a safe targeted fix if you still doubt any detail, or—ONLY if you are completely certain every "
                        "observable requirement is satisfied and further contact would risk disturbing completed work—call "
                        "robo.wait(1000) to hold still until the episode limit."
                        f"{extra_review}\n\nRobot now:\n"
                        + json.dumps(self._status(observation))
                    )
                elif verdict == "incomplete":
                    notice = (
                        f"Notice: {self._consecutive_idle_cells} consecutive summary-only cells produced 0 steps, yet the episode is STILL ACTIVE "
                        "and robo.second_look() reported Verdict: INCOMPLETE. Do NOT settle or repeat summary prints. "
                        "Address the unmet condition identified in the audit with concrete perception or manipulation actions."
                        f"{extra_review}\n\nRobot now:\n"
                        + json.dumps(self._status(observation))
                    )
                elif verdict == "uncertain":
                    notice = (
                        f"Notice: {self._consecutive_idle_cells} consecutive summary-only cells produced 0 steps, yet the episode is STILL ACTIVE "
                        "and robo.second_look() could NOT confirm completion (Verdict: UNCERTAIN / occluded or ambiguous). "
                        "Do NOT settle or repeat summary prints. Obtain a safe unobstructed view or directly verify and fix any unmet condition."
                        f"{extra_review}\n\nRobot now:\n"
                        + json.dumps(self._status(observation))
                    )
                elif verdict == "unavailable":
                    notice = (
                        f"Notice: {self._consecutive_idle_cells} consecutive summary-only cells produced 0 steps, yet the episode is STILL ACTIVE "
                        "and the second_look audit service was unavailable. Do NOT repeat summary prints. "
                        "Do not settle without a successful review. Use available evidence to resolve uncertainties "
                        "and retry the review before deciding to finish."
                        f"{extra_review}\n\nRobot now:\n"
                        + json.dumps(self._status(observation))
                    )
                else:
                    notice = (
                        f"Notice: {self._consecutive_idle_cells} consecutive summary-only cells produced 0 steps with no perception "
                        "or manipulation calls, yet the episode is STILL ACTIVE. Do NOT repeat summary prints. Carefully re-inspect "
                        "all views and call robo.second_look() to audit for any overlooked unmet condition before concluding."
                        f"{extra_review}\n\nRobot now:\n"
                        + json.dumps(self._status(observation))
                    )
                parts = [{"type": "text", "text": notice}, *self._camera_parts(observation), *parts]
            elif self._consecutive_noop_cells >= 2:
                notice = (
                    f"Notice: {self._consecutive_noop_cells} consecutive cells produced 0 robot steps, "
                    "yet the episode is STILL ACTIVE (the evaluator has NOT confirmed completion). "
                    "Use the latest receipt and current views to choose a feasible next action. "
                    "If a plan was refused, address the reason before retrying. Avoid repeated checks.\n\nRobot now:\n"
                    + json.dumps(self._status(observation))
                )
                parts = [{"type": "text", "text": notice}, *self._camera_parts(observation), *parts]
        if parts:
            self._user(parts)
