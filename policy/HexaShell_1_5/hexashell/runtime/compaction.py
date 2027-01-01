"""Context compaction, after OpenAI Codex's local compaction (codex-rs/core/src/compact.rs).

A model's context window holds the request and its reply together, and an endpoint refuses a conversation that
outgrew it.  ``context_window`` is 262,144 tokens (256k) here.
Codex keeps a long session going within its window this way, and so does an episode now
(:meth:`hexashell.runtime.episode.Episode._compact`):

* Count.  The next request's size is the last request's tokens as the gateway counted them (prompt and the
  reply's tokens that go back in the history) plus an estimate of what was added since: 4 bytes of text a
  token, 1,844 tokens a picture (codex's ``APPROX_BYTES_PER_TOKEN`` and ``RESIZED_IMAGE_BYTES_ESTIMATE``).
* Limit.  Compact when that reaches 90% of the window (codex's ``auto_compact_token_limit``; ``compact_limit``
  sets a lower one), and early enough that the request, its reply (``max_tokens``) and the summary prompt fit
  in the window.  A request the gateway still refuses as too long is compacted and asked again (codex
  compacts after ``ContextWindowExceeded``).
* Summarise.  The same model gets the whole conversation and :data:`SUMMARIZATION_PROMPT` as one more user
  message (codex's prompt, with what a robot episode must carry over); the tools are offered as always (the
  Anthropic API wants them beside tool calls, and the prompt prefix stays cached) but ``tool_choice`` is
  none.  When even that request is too long, its oldest replies are left out until it fits (codex removes
  the oldest history item and asks again).
* Replace.  The conversation becomes the system prompt, the task card with its start pictures (the
  episode's one real user message; codex keeps the user's messages and puts the initial context back) and
  one user message: :data:`SUMMARY_PREFIX` (codex's words), the summary, and a line on where the episode
  stands.  Earlier summaries go, as in codex: the new one was written from them.  The Python session, the
  robot and the scene stay as they are; the replies, cell outputs and other pictures go.
* Fallback.  When no summary comes (the request failed, or the reply had no text), the oldest replies are
  left out until the newest fit in :data:`RETAINED_TOKENS` (codex's remote compaction keeps that many
  tokens of the newest messages), after the card, the last summary if there is one, and a note saying so.

Codex's remote compaction (OpenAI's ``/responses/compact`` with encrypted items) needs OpenAI's own API and
is not ported; nor is its background compaction, which hides the summary's latency in an interactive CLI.
"""

from __future__ import annotations

import json
import re
from typing import Any

#: The estimate of what the gateway has not counted yet: bytes of text per token, tokens per picture (codex:
#: APPROX_BYTES_PER_TOKEN = 4, RESIZED_IMAGE_BYTES_ESTIMATE = 7373 bytes = 1,844 tokens; a 640x480 picture
#: costs Claude about 410 tokens and Qwen-VL about 400, so the estimate errs on the safe side).
BYTES_PER_TOKEN = 4
PICTURE_TOKENS = 1844
#: The compaction limit in percent of the window (codex: auto_compact_token_limit = 90% of the window).
LIMIT_PERCENT = 90
#: Kept free besides the reply's max_tokens: the summary prompt, and the error of the estimate.
HEADROOM = 2000
#: Without a summary, the newest replies kept, in estimated tokens (codex: RETAINED_MESSAGE_TOKEN_BUDGET).
RETAINED_TOKENS = 64_000
#: Requests for one summary at most (the first and the ones made shorter after a too-long refusal).
SUMMARY_ATTEMPTS = 6

#: Codex's prompts/templates/compact/prompt.md, with what a robot episode must carry over.
SUMMARIZATION_PROMPT = """\
You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Your summary replaces the conversation so far. What stays: the system prompt, the task card with its start \
pictures, the Python session with every variable in it, and the robot and the scene as they are now. Your earlier \
replies, the cell outputs and the other pictures will be gone.

Include:
- Current progress and key decisions made, and the state now: where the robot and the objects are, what each \
hand holds
- Important context and constraints: from the task card, and what this episode has shown about the scene and the tools
- What remains to be done (clear next steps)
- Any critical data needed to continue: measured positions, sizes and offsets with their numbers, the Python \
variables that hold them, and what was tried and failed, and why

Be concise, structured, and focused on helping the next LLM seamlessly continue the work. Reply with the summary \
only; do not call a tool."""

#: Codex's prompts/templates/compact/summary_prefix.md, word for word.
SUMMARY_PREFIX = (
    "Another language model started to solve this problem and produced a summary of its thinking process. You also "
    "have access to the state of the tools that were used by that language model. Use this to build on the work "
    "that has already been done and avoid duplicating work. Here is the summary produced by the other language "
    "model, use the information in this summary to assist with your own analysis:")

THINKING = ("thinking", "redacted_thinking")


# -- the count ---------------------------------------------------------------------------------------------
def text_tokens(text: str | None) -> int:
    """Codex's approx_token_count: a token per 4 bytes of UTF-8, rounded up."""
    return (len((text or "").encode("utf-8", "replace")) + BYTES_PER_TOKEN - 1) // BYTES_PER_TOKEN


def message_tokens(message: dict[str, Any]) -> int:
    """The estimated tokens of one chat message as the model gets it: its text, tool calls, the thinking it
    carries back (Claude's thinking blocks, a Qwen's reasoning) and its pictures."""
    total = 0
    content = message.get("content")
    if isinstance(content, str):
        total += text_tokens(content)
    elif isinstance(content, list):
        for part in content:
            if part.get("type") == "image_url":
                total += PICTURE_TOKENS
            else:
                total += text_tokens(part.get("text"))
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments")
        total += text_tokens(function.get("name")) + text_tokens(
            arguments if isinstance(arguments, str) else json.dumps(arguments or {}))
    total += text_tokens(message.get("reasoning"))
    for block in message.get("_blocks") or []:  # text and tool calls are counted above
        if block.get("type") in THINKING:
            total += text_tokens(block.get("thinking") or block.get("data"))
    return total


def conversation_tokens(messages: list[dict[str, Any]], tools: list[dict] | None = None) -> int:
    return sum(message_tokens(m) for m in messages) + (text_tokens(json.dumps(tools)) if tools else 0)


def compact_at(context_window: int, max_tokens: int, compact_limit: int = 0) -> int:
    """The estimated request size at which the conversation is compacted; 0: never (no window given)."""
    if context_window <= 0:
        return 0
    limit = context_window * LIMIT_PERCENT // 100
    if compact_limit > 0:
        limit = min(limit, compact_limit)
    return max(1, min(limit, context_window - (max_tokens or 0) - HEADROOM))


# -- the summary request ----------------------------------------------------------------------------------
def summary_request(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation as sent, and the summarization prompt after it."""
    return list(messages) + [{"role": "user", "content": SUMMARIZATION_PROMPT}]


def replies(messages: list[dict[str, Any]], head: int) -> list[tuple[int, int]]:
    """(start, end) of each reply after the first ``head`` messages: the assistant message and what follows it
    up to the next one (its tool results, the pictures of its cells, a nudge)."""
    starts = [i for i in range(head, len(messages)) if messages[i].get("role") == "assistant"]
    return [(s, e) for s, e in zip(starts, starts[1:] + [len(messages)])]


def without_oldest(messages: list[dict[str, Any]], head: int, tokens: int) -> tuple[list[dict[str, Any]], int]:
    """The messages with their oldest replies after the first ``head`` left out, at least one and enough for an
    estimated ``tokens``; and how many were left out (0: none left to leave out).  What lies between the head
    and the first reply (a summary) stays.  The remaining replies are copies without thinking blocks: Claude's
    are bound to everything before them."""
    groups = replies(messages, head)
    if not groups:
        return list(messages), 0
    cut, freed, n = groups[0][0], 0, 0
    for start, end in groups:
        if n and freed >= tokens:
            break
        freed += sum(message_tokens(m) for m in messages[start:end])
        cut, n = end, n + 1
    return messages[:groups[0][0]] + [without_thinking(m) for m in messages[cut:]], n


def without_thinking(message: dict[str, Any]) -> dict[str, Any]:
    blocks = message.get("_blocks")
    if not blocks:
        return message
    return dict(message, _blocks=[b for b in blocks if b.get("type") not in THINKING])


def summary_text(text: str | None) -> str:
    """The reply's text, without thinking or tool-call markup that a model served with tool_choice none may
    still write out (a Qwen without its parsers: <think>, <tool_call>)."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S)
    text = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.S)
    return text.strip()


def is_summary(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return message.get("role") == "user" and isinstance(content, str) and content.startswith(SUMMARY_PREFIX)


def newest_replies(messages: list[dict[str, Any]], head: int, budget: int) -> tuple[list[dict[str, Any]], int]:
    """The newest replies after the first ``head`` messages that fit in ``budget`` estimated tokens (at least the
    last one, whatever it costs), and how many older ones are left out."""
    groups = replies(messages, head)
    kept: list[tuple[int, int]] = []
    used = 0
    for start, end in reversed(groups):
        size = sum(message_tokens(m) for m in messages[start:end])
        if kept and used + size > budget:
            break
        kept.append((start, end))
        used += size
    if not kept:
        return [], 0
    first = kept[-1][0]
    return [without_thinking(m) for m in messages[first:]], len(groups) - len(kept)
