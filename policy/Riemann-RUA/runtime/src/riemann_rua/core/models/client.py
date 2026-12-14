"""Explicit audited model client, not an episode-local generated subclass.

Provider protocols inherit Riemann-RUA's tested Gateway; Riemann-RUA owns projection,
raw evidence persistence, effective configuration and strict deadline checks.
"""
import hashlib
import re
import time
from pathlib import Path
import httpx
from riemann_rua.core.models.protocol import Gateway
from riemann_rua.core.models.protocol import GatewayError
from riemann_rua.core.models.protocol import _whole
from riemann_rua.core.agent.context import ContextBudgetError, ContextProjector
from riemann_rua.core.files import save_bytes, save_json

class ModelClient(Gateway):
    def __init__(self, *args, artifacts, model_config=None, **kwargs):
        self.artifacts = Path(artifacts)
        self.model_config = dict(model_config or {})
        self.context_reprojection_retries = self.model_config.get("context_reprojection_retries", 0)
        if type(self.context_reprojection_retries) is not int or self.context_reprojection_retries not in (0, 1):
            raise ValueError("context_reprojection_retries must be integer 0 or 1")
        self.reasoning_turns = self.model_config.get("reasoning_history_turns")
        if self.reasoning_turns is not None and (type(self.reasoning_turns) is not int or self.reasoning_turns < 1):
            raise ValueError("reasoning_history_turns must be a positive integer")
        retries = self.model_config.get("retries", kwargs.get("retries", 10))
        if type(retries) is not int or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        stream = bool(self.model_config.get("stream", kwargs.get("stream", False)))
        kwargs.update(retries=retries, stream=stream)
        super().__init__(*args, **kwargs)
        self.number = 0
        window = self.model_config.get("context_window_tokens", self.model_config.get("context_tokens", 32768))
        recent_turns = self.model_config.get("recent_turns")
        self.context = ContextProjector(window,
            recent_turns=recent_turns,
            deduplicate_images=self.model_config.get("deduplicate_images", False),
            proactive_recent_turns=self.model_config.get("proactive_recent_turns", 0))
        self.context_receipt = None
        self._retry_projection = None
        self._context_refusal = False

    def ask(self, messages, tools, *, deadline, stop=lambda: False):
        self._actor_deadline = deadline
        self._context_refusal = False
        reprojected = False
        if self.context_reprojection_retries:
            started, first_attempt = time.monotonic(), self.number
        try:
            try:
                reply = super().ask(messages, tools, deadline=deadline, stop=stop)
            except GatewayError as error:
                if (not self.context_reprojection_retries or error.kind != "refused"
                        or error.status != 400 or not self._context_refusal):
                    raise
                # A complete context-length rejection has produced no sampled
                # answer or tools. Never apply this path to ambiguous transport.
                receipt = self.context_receipt
                folder = self.artifacts / "model" / f"attempt-{self.number:06d}"
                reported_max = self._context_refusal.get("reported_max_context_tokens")
                window_clamped = False
                if isinstance(reported_max, int) and reported_max >= 4096:
                    if reported_max < self.context.context_tokens:
                        self.context.context_tokens = reported_max
                        window_clamped = True
                    if getattr(self, "max_tokens", 0) > reported_max // 2:
                        self.max_tokens = max(2048, reported_max // 4)
                        window_clamped = True
                if window_clamped and receipt["retained_turns"] <= 1:
                    limits = {"input_token_limit": max(1, self.context.context_tokens - (self.max_tokens or 0) - self.context.reserve_tokens),
                              "retained_turn_limit": receipt["retained_turns"] if receipt["retained_turns"] >= 1 else None}
                else:
                    limits = {"input_token_limit": int(receipt["estimated_input_tokens"] * .75),
                              "retained_turn_limit": receipt["retained_turns"] - 1}
                decision = {"classification": "context_length_reprojection", "max_retries": 1,
                            "rejected_attempt": self.number, "next_attempt": self.number + 1,
                            "sampling_rejected": True, "physical_actions_replayed": False,
                            "rejection": self._context_refusal,
                            "projection_limits": limits, "retry_planned": True}
                if ((limits["retained_turn_limit"] is not None and limits["retained_turn_limit"] < 1)
                        or limits["input_token_limit"] < 1):
                    decision["not_sent_reason"] = "Task anchors and newest turn are protected"
                    decision["retry_planned"] = False
                    save_json(folder / "context-reprojection.json", decision)
                    raise
                save_json(folder / "context-reprojection.json", decision)
                self._retry_projection = limits
                try:
                    reply = super().ask(messages, tools, deadline=deadline, stop=stop)
                    reprojected = True
                except ContextBudgetError as projection_error:
                    save_json(folder / "context-reprojection-not-sent.json", {
                        "reason": str(projection_error), "request_sent": False})
                    raise error from projection_error
                finally:
                    # Projection, stop or deadline checks may stop before _post
                    # creates the next folder; retain that fact beside the refusal.
                    save_json(folder / "context-reprojection-result.json", {
                        "last_attempt": self.number if self.number > decision["rejected_attempt"] else None,
                        "attempt_created": self.number > decision["rejected_attempt"]})
            if reprojected:
                reply.attempts = self.number - first_attempt
                reply.seconds = time.monotonic() - started
            self.context.calibrate(reply.usage.get("prompt"), incomplete_reasoning=(
                reply.finish_reason == "length" and not reply.calls and not reply.text.strip()))
            return reply
        finally:
            self._actor_deadline = None
            self._retry_projection = None
            self._context_refusal = False

    def body(self, messages, tools):
        body = super().body(messages, tools)
        body.update(self.model_config.get("extra_body", {}))
        # Harness reliability configuration is never a model request parameter.
        body.pop("context_reprojection_retries", None)
        body.pop("deduplicate_images", None)
        has_history_reasoning = bool(self.model_config.get("history_reasoning", False))
        if has_history_reasoning:
            # Conversation and raw responses keep full reasoning. When
            # reasoning_turns is None (default), retain all turns' reasoning so
            # vLLM Prefix Cache stays 100% intact until image trim or budget compaction fires.
            body["messages"] = [dict(message) for message in body["messages"]]
            assistants = [i for i, message in enumerate(body["messages"]) if message.get("role") == "assistant"]
            # Older aborted pure-reasoning turns (no tool_calls and no content) were
            # already nudged and should never bloat subsequent turns.
            for index in assistants[:-1]:
                msg = body["messages"][index]
                if not msg.get("tool_calls") and not (msg.get("content") or "").strip():
                    msg.pop("reasoning", None)
            if self.reasoning_turns is not None:
                for index in assistants[:-self.reasoning_turns]:
                    body["messages"][index].pop("reasoning", None)
        body["temperature"] = self.model_config.get("temperature", 0.)
        if tools:
            body["tool_choice"] = self.model_config.get("tool_choice", "auto")
            body["parallel_tool_calls"] = False
        proj_kwargs = self._retry_projection or {}
        if has_history_reasoning and self.reasoning_turns is None:
            try:
                projected, receipt = self.context.project(body, **proj_kwargs)
                if receipt.get("archived_turns", 0) > 0 and not self.context.proactive_recent_turns:
                    # Prefix cache is already invalidated when archiving turns; strip older
                    # reasoning first to preserve complete tool call/result turns if possible.
                    trimmed = dict(body, messages=[dict(m) for m in body["messages"]])
                    assistants = [i for i, m in enumerate(trimmed["messages"]) if m.get("role") == "assistant"]
                    for index in assistants[:-1]:
                        trimmed["messages"][index].pop("reasoning", None)
                    alt_projected, alt_receipt = self.context.project(trimmed, **proj_kwargs)
                    if alt_receipt.get("archived_turns", 0) < receipt.get("archived_turns", 0):
                        projected, receipt = alt_projected, alt_receipt
                body, self.context_receipt = projected, receipt
                return body
            except ContextBudgetError:
                trimmed = dict(body, messages=[dict(m) for m in body["messages"]])
                for m in trimmed["messages"]:
                    if m.get("role") == "assistant" and (m.get("tool_calls") or (m.get("content") or "").strip()):
                        m.pop("reasoning", None)
                body, self.context_receipt = self.context.project(trimmed, **proj_kwargs)
                return body
        body, self.context_receipt = self.context.project(body, **proj_kwargs)
        return body

    def settings(self):
        settings = {**super().settings(), "temperature": self.model_config.get("temperature", 0.),
                "tool_choice": self.model_config.get("tool_choice", "auto"),
                "extra_body": self.model_config.get("extra_body", {}),
                "context_window_tokens": self.context.context_tokens,
                "context_policy": "riemann-rua-complete-turns-v2"}
        if self.context_reprojection_retries:
            settings["context_reprojection_retries"] = self.context_reprojection_retries
        if self.context.deduplicate_images:
            settings["deduplicate_images"] = True
        if self.context.proactive_recent_turns:
            settings["proactive_recent_turns"] = self.context.proactive_recent_turns
        return settings

    def _post(self, payload, timeout_s):
        self._context_refusal = False
        self.number += 1
        folder = self.artifacts / "model" / f"attempt-{self.number:06d}"
        save_bytes(folder / "request.raw.json", payload)
        if self.context_receipt is not None:
            save_json(folder / "context.json", self.context_receipt)
        started = time.monotonic()
        actor_deadline = getattr(self, "_actor_deadline", None)
        if actor_deadline is not None:
            timeout_s = min(timeout_s, max(0., actor_deadline - started))
            if timeout_s <= 0:
                save_json(folder / "request-not-sent.json", {"classification": "actor_wall_time_limit",
                          "request_sent": False, "retry": False, "response_unknown": False})
                raise GatewayError("Actor wall-time limit reached before sending the request", "time")
        actor_limited = actor_deadline is not None and timeout_s < self.request_timeout_s
        try:
            response = self._http.post(self.url, content=payload, timeout=timeout_s)
        except Exception as error:
            actor_timeout = (isinstance(error, httpx.ReadTimeout) and actor_limited
                             and time.monotonic() >= actor_deadline)
            can_retry = isinstance(error, httpx.HTTPError) and not actor_timeout and self.retries > 0
            save_json(folder / "transport-error.json", {"type": type(error).__name__,
                      "message": str(error), "seconds": time.monotonic()-started,
                      "retry": can_retry, "response_unknown": True,
                      "timeout_s": timeout_s, "actor_limited": actor_limited,
                      "classification": "actor_wall_time_limit" if actor_timeout else "infrastructure_transport"})
            if actor_timeout:
                raise GatewayError("Actor wall-time limit reached while waiting for the model", "time") from error
            if can_retry:
                return 0, None, f"{type(error).__name__}: {error}"
            raise
        raw = response.content
        save_bytes(folder / "response.raw.json", raw)
        save_json(folder / "http.json", {"status": response.status_code,
                  "request_sha256": hashlib.sha256(payload).hexdigest(),
                  "response_sha256": hashlib.sha256(raw).hexdigest(),
                  "seconds": time.monotonic()-started})
        parsed = _whole(response)
        error = parsed[1].get("error") if isinstance(parsed[1], dict) else None
        if (self.context_reprojection_retries and parsed[0] == 400 and isinstance(error, dict)
                and "choices" not in parsed[1] and "usage" not in parsed[1]):
            message = str(error.get("message", "")).lower()
            if (error.get("code") == "context_length_exceeded"
                    or "maximum context length" in message
                    or "context_length_exceeded" in message):
                lower_bound = (
                    re.search(r"at least\s+(\d+)\s+input tokens", message)
                    or re.search(r"(\d+)\s+in the messages", message)
                    or re.search(r"messages resulted in\s+(\d+)\s+tokens", message)
                    or re.search(r"request has\s+(\d+)\s+input tokens", message)
                )
                max_ctx_match = re.search(r"maximum context length is\s+(\d+)\s+tokens", message)
                self._context_refusal = {"status": 400, "code": error.get("code"),
                    "param": error.get("param"), "input_count_is_lower_bound": bool(lower_bound),
                    "reported_input_tokens_lower_bound": int(lower_bound[1]) if lower_bound else None,
                    "reported_max_context_tokens": int(max_ctx_match[1]) if max_ctx_match else None}
        return parsed
