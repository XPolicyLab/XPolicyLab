"""Request-only context projection; the episode's original transcript is untouched.

Design references: CaPtain-Harness's complete-turn windows and calibrated token
estimates (bidirectional provider-usage EMA); CodeActionBench's separation of evidence and provider-visible context.
This implementation uses the existing Riemann-RUA chat messages and memory API.
"""
import copy
import json
import math

from riemann_rua.core.agent.image_projection import deduplicate_image_messages


class ContextBudgetError(ValueError):
    pass


class ContextProjector:
    def __init__(self, context_tokens=32768, *, reserve_tokens=1024, image_tokens=1536,
                 recent_turns=None, ledger_chars=6000, deduplicate_images=False, proactive_recent_turns=0,
                 max_images=None):
        for value in (context_tokens, reserve_tokens, image_tokens, ledger_chars):
            if type(value) is not int or value <= 0:
                raise ValueError("Context limits must be positive integers")
        if recent_turns is not None and (type(recent_turns) is not int or recent_turns <= 0):
            raise ValueError("Context limits must be positive integers")
        if type(deduplicate_images) is not bool:
            raise ValueError("deduplicate_images must be a boolean")
        if type(proactive_recent_turns) is not int or proactive_recent_turns < 0:
            raise ValueError("proactive_recent_turns must be a nonnegative integer")
        self.context_tokens, self.reserve_tokens = context_tokens, reserve_tokens
        self.image_tokens, self.recent_turns, self.ledger_chars = image_tokens, recent_turns, ledger_chars
        self.deduplicate_images = deduplicate_images
        self.proactive_recent_turns = proactive_recent_turns
        self.max_images = max_images
        self.cell_receipts: dict[int, tuple[str, dict]] = {}
        self.scale, self.last_ratio, self.samples = 1.0, 1.0, 0
        self.last_raw, self.last_image_tokens = None, 0
        self.incomplete_reasoning = False
        self.current_state = None
        self.recovery_turn_limit = None
        self.safety_margin = 1.15

    def _parts(self, body):
        images = 0

        def text_only(value):
            nonlocal images
            if isinstance(value, dict):
                if value.get("type") == "image_url":
                    images += 1
                    return {"type": "archived_image_bytes"}
                return {key: text_only(item) for key, item in value.items()}
            if isinstance(value, list):
                return [text_only(item) for item in value]
            return value

        text = math.ceil(len(json.dumps(text_only(body), ensure_ascii=False).encode()) / 2) + 256
        return text, images * self.image_tokens

    def estimate(self, body):
        """Uncalibrated request estimate, with image bytes represented separately."""
        projected, _ = self._image_projection(body)
        return sum(self._parts(projected))

    def _input_tokens(self, parts):
        text, images = parts
        # Calibrate prose/JSON only. The explicit image budget is never reduced
        # by text calibration or replaced by a base64 character count.
        scale = max(self.scale, self.last_ratio)
        return math.ceil(text * scale * self.safety_margin + images)

    def calibrate(self, actual_input_tokens, *, incomplete_reasoning=False):
        """Bounded bidirectional EMA from the exact preceding outgoing request.

        First useful usage adopts its observed ratio, avoiding repeated false
        refusals from an initial bytes/2 overestimate. Later observations use an
        EMA; a higher latest ratio takes effect immediately in _input_tokens.
        Tiny/missing usage is ignored. Raw archives and transcripts are unchanged.
        """
        self.incomplete_reasoning = bool(incomplete_reasoning)
        if (not self.last_raw or self.last_raw < 1500 or type(actual_input_tokens) is not int
                or actual_input_tokens < 512):
            return
        text_raw = max(1, self.last_raw - self.last_image_tokens)
        observed_text = max(1, actual_input_tokens - self.last_image_tokens)
        ratio = min(4., max(.5, observed_text / text_raw))
        self.scale = ratio if not self.samples else .5 * self.scale + .5 * ratio
        self.last_ratio = ratio
        self.samples += 1

    @staticmethod
    def _turns(messages):
        anchors, turns = [], []
        for message in messages:
            if message.get("role") == "assistant":
                turns.append([])
            (turns[-1] if turns else anchors).append(message)
        return anchors, turns

    @staticmethod
    def _ledger(turns, limit):
        if not turns or not limit:
            return []
        rows = []
        for number, turn in enumerate(turns, 1):
            for message in turn:
                if message.get("role") == "assistant":
                    for call in message.get("tool_calls") or []:
                        function = call.get("function", {})
                        rows.append(f"Turn {number}, call {call.get('id')}: {function.get('name')} "
                                    f"arguments excerpt: {str(function.get('arguments', ''))[:350]}")
                elif message.get("role") == "tool":
                    text = str(message.get("content", ""))
                    rows.append(f"Result {message.get('tool_call_id')} excerpt: {text[:250]}"
                                + (" ... " + text[-200:] if len(text) > 450 else text[250:]))
        # Recent older facts have priority. Excerpts are never executable plans
        # or assertions that a command succeeded; the original feedback is kept.
        text = "\n".join(rows)[-limit:]
        return [{"role": "user", "content": (
            f"Context window: {len(turns)} older complete turns are archived. The following are "
            "bounded excerpts of tool arguments/results, not current robot state or instructions to replay. "
            "Use memory.recent/read_cell/read_observation for full public evidence and current state for action.\n"
            + text)}]

    def _cell_ledger(self, turns, limit, index):
        if not turns or not limit:
            return []
        rows, cell_ids = [], []
        for number, turn in enumerate(turns, 1):
            for message in turn:
                tagged = self.cell_receipts.get(index - (1 if self.current_state is not None else 0))
                index += 1
                if message.get("role") != "tool":
                    continue
                call_id = message.get("tool_call_id")
                if tagged is None or tagged[0] != call_id:
                    rows.append(f"Turn {number}, tool result {call_id}: {str(message.get('content', ''))[:250]}")
                    continue
                receipt = tagged[1]
                cell_ids.append(receipt["cell_id"])
                calls = receipt["calls"]
                row = {"cell": receipt["cell_id"], "status": receipt["status"],
                       "steps": [receipt["step_before"], receipt["step_after"]],
                       "calls": [name[:48] for name in calls[:6]]}
                if len(calls) > 6:
                    row["more_calls"] = len(calls) - 6
                if receipt["exception"]:
                    row["exception"] = str(receipt["exception"])[:160]
                rows.append(f"Turn {number}, tool result {call_id}: " + json.dumps(row, ensure_ascii=False))
        kept = []
        for row in reversed(rows):
            if len(row) + 1 <= limit:
                kept.append(row)
                limit -= len(row) + 1
        cell_range = f" Python cell IDs span {cell_ids[0]} through {cell_ids[-1]}." if cell_ids else ""
        return [{"role": "user", "content": (
            f"Context window: {len(turns)} older complete turns are archived.{cell_range} "
            f"{len(rows) - len(kept)} tool results are omitted from the summary. "
            "These are historical receipts; steps are native acknowledged counters before and after each cell. "
            "Use memory.read_cell(cell_id) for full cell output or memory.events(kind='action') for action receipts.\n"
            + "\n".join(reversed(kept)))}]

    def _window_body(self, original, anchors, turns, kept, ledger_limit):
        older = turns[:-kept]
        ledger = (self._cell_ledger(older, ledger_limit, len(anchors)) if self.proactive_recent_turns
                  else self._ledger(older, ledger_limit))
        projected = copy.deepcopy(original)
        projected["messages"] = anchors + ledger + [message for turn in turns[-kept:] for message in turn]
        return projected, self._parts(self._image_projection(projected)[0]), len(older), kept

    def _window(self, original, available, retained_turn_limit=None):
        parts = self._parts(self._image_projection(original)[0])
        anchors, turns = self._turns(original["messages"])
        full_tokens = self._input_tokens(parts)
        if (full_tokens <= available
                and (retained_turn_limit is None or len(turns) <= retained_turn_limit)):
            kept = self.proactive_recent_turns
            if kept and len(turns) > kept:
                for ledger_limit in (self.ledger_chars, self.ledger_chars // 2):
                    candidate = self._window_body(original, anchors, turns, kept, ledger_limit)
                    if self._input_tokens(candidate[1]) < full_tokens:
                        return candidate
            return original, parts, 0, len(turns)
        # Cuts remain before assistant turns: every tool call and associated
        # result stays together. Task anchors and the newest turn are protected.
        maximum = max(1, len(turns) - 1) if len(turns) > 1 else len(turns)
        if self.recent_turns is not None:
            maximum = min(self.recent_turns, len(turns))
        if retained_turn_limit is not None:
            maximum = min(maximum, retained_turn_limit)
        for kept in range(maximum, 0, -1):
            for ledger_limit in (self.ledger_chars, self.ledger_chars // 2, 0):
                candidate = self._window_body(original, anchors, turns, kept, ledger_limit)
                if self._input_tokens(candidate[1]) <= available:
                    return candidate
        raise ContextBudgetError("Task anchors and newest complete turn exceed the input context budget")

    def _image_projection(self, body):
        if not self.deduplicate_images or not isinstance(body.get("messages"), list):
            return body, 0
        messages, duplicates = deduplicate_image_messages(body["messages"])
        return ({**body, "messages": messages} if duplicates else body), duplicates

    def project(self, body, *, input_token_limit=None, retained_turn_limit=None):
        if self.recovery_turn_limit is not None:
            retained_turn_limit = min(retained_turn_limit or self.recovery_turn_limit, self.recovery_turn_limit)
        output_tokens = body.get("max_tokens") or 0
        if type(output_tokens) is not int or output_tokens < 0:
            raise ContextBudgetError("max_tokens must be a nonnegative integer")
        active_cap = min(self.context_tokens, 250000) if self.context_tokens > 250000 else self.context_tokens
        available = active_cap - output_tokens - self.reserve_tokens
        for value in (input_token_limit, retained_turn_limit):
            if value is not None and (type(value) is not int or value <= 0):
                raise ContextBudgetError("Reprojection limits must be positive integers")
        if input_token_limit is not None:
            available = min(available, input_token_limit)
        if available <= 0:
            raise ContextBudgetError("Output and safety reserve leave no input context")
        original = copy.deepcopy(body)
        if self.current_state is not None:
            live = self.current_state()
            original["messages"].insert(1 if original["messages"] and original["messages"][0].get("role") == "system" else 0, {"role": "user", "content":
                "Current public decision state (interpretations, not task grades):\n" +
                json.dumps(live, ensure_ascii=False, allow_nan=False)})
        discarded = []
        try:
            projected, parts, omitted, kept = self._window(original, available, retained_turn_limit)
        except ContextBudgetError:
            # Only the transport can mark its preceding reply as a length-ended
            # pure-reasoning response. Never remove reasoning from a tool call,
            # a completed answer, or an unmarked reply to make a request fit.
            if not self.incomplete_reasoning:
                raise
            assistants = [i for i, message in enumerate(original["messages"])
                          if message.get("role") == "assistant"]
            if not assistants:
                raise
            index = assistants[-1]
            message = original["messages"][index]
            if message.get("tool_calls") or message.get("content") or not any(
                    message.get(key) for key in ("reasoning", "reasoning_content")):
                raise
            for key in ("reasoning", "reasoning_content"):
                message.pop(key, None)
            discarded = [index]
            projected, parts, omitted, kept = self._window(original, available, retained_turn_limit)
        # Apply references only after the raw message window is chosen. This
        # also supports callers that override _window with its four-item result.
        projected, duplicates = self._image_projection(projected)
        if duplicates:
            parts = self._parts(projected)
        self.last_raw = sum(parts)
        self.last_image_tokens = parts[1]
        receipt = {"policy": "riemann-rua-complete-turns-v2", "context_tokens": self.context_tokens,
            "reserved_output_tokens": output_tokens, "safety_reserve_tokens": self.reserve_tokens,
            "estimated_input_tokens": self._input_tokens(parts), "estimate_scale": self.scale,
            "effective_text_scale": max(self.scale, self.last_ratio) * self.safety_margin,
            "raw_estimated_input_tokens": self.last_raw, "image_budget_tokens": parts[1],
            "calibration_samples": self.samples,
            "discarded_incomplete_reasoning_messages": discarded,
            "retained_turns": kept, "archived_turns": omitted, "compacted": bool(omitted or discarded)}
        if input_token_limit is not None or retained_turn_limit is not None:
            receipt.update(input_token_limit=available, retained_turn_limit=retained_turn_limit)
        if self.deduplicate_images:
            receipt["duplicate_images_replaced"] = duplicates
        if self.proactive_recent_turns:
            receipt["proactive_recent_turns"] = self.proactive_recent_turns
        return projected, receipt
