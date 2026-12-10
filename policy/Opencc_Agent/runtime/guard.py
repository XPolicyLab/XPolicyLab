"""Context guard for the Opencc agent.

Two context modes:

* ``C0`` (default, deploy.yml ``mode: C0``): de-identify the forwarded task text.
  The public ``## Scoring`` section of ``extra_info.detailed_instruction`` is
  stripped so the agent only sees the task Description. Forbidden evaluation
  fields are removed from the metadata that reaches the model.
* ``C3``: keep the text intact but mark the observation/result with the context
  mode and policy revision for provenance.

This module never reads simulator state or scores, and never mutates the input
observation (images/arrays are shared, metadata dicts are copied).
"""

from __future__ import annotations

import copy
import os
import re

MODES = ("C0", "C3")

# Fields that must never enter the agent's context. Matched case-insensitively.
FORBIDDEN_FIELDS = frozenset(
    {
        "rubric",
        "verifier",
        "reward",
        "rewards",
        "scoring_result",
        "ground_truth_reward",
        # Defense in depth: evaluator outputs that must not reach the model in
        # any context mode (C0 in particular).
        "score",
        "scores",
        "success",
        "success_rate",
        "total_score",
        "eval_result",
    }
)

_SCORING_HEADING = re.compile(r"(?im)^[ \t]*#{1,6}[ \t]*scoring\b[^\n]*$")


def current_mode(default="C0"):
    """Return the active context mode from OPENCC_MODE or ``default``."""
    value = os.environ.get("OPENCC_MODE", default)
    return value if value in MODES else default


def policy_rev():
    """Return the adapter revision tag for provenance (never a score)."""
    return os.environ.get("OPENCC_POLICY_REV") or "Opencc_Agent@uncommitted"


def strip_scoring(text):
    """Drop the ``## Scoring`` section, keeping the task Description."""
    if not isinstance(text, str) or not text:
        return text
    match = _SCORING_HEADING.search(text)
    if match is None:
        return text
    return text[: match.start()].rstrip()


def sanitize_detailed_instruction(text, mode="C0", drop_detailed=False):
    """Apply the C0/C3 policy to ``detailed_instruction``."""
    if drop_detailed:
        return None
    if not isinstance(text, str):
        return text
    if mode == "C0":
        return strip_scoring(text)
    return text  # C3 keeps the text; provenance is tagged separately.


def prune_forbidden(value):
    """Recursively remove forbidden fields from a metadata structure."""
    if isinstance(value, dict):
        return {
            key: prune_forbidden(val)
            for key, val in value.items()
            if str(key).lower() not in FORBIDDEN_FIELDS
        }
    if isinstance(value, list):
        return [prune_forbidden(item) for item in value]
    return value


def sanitize_observation(obs, mode="C0", drop_detailed=False):
    """Return a guarded copy of ``obs`` for model consumption.

    Only metadata dictionaries are copied/edited; ``vision``/``state`` payloads
    are passed through by reference so large arrays are not duplicated.
    """
    guarded = dict(obs)
    extra = guarded.get("extra_info")
    if isinstance(extra, dict):
        extra = copy.deepcopy(extra)
        if "detailed_instruction" in extra:
            sanitized = sanitize_detailed_instruction(
                extra["detailed_instruction"], mode=mode, drop_detailed=drop_detailed
            )
            if sanitized is None:
                extra.pop("detailed_instruction", None)
            else:
                extra["detailed_instruction"] = sanitized
        extra = prune_forbidden(extra)
        extra["context_mode"] = mode
        guarded["extra_info"] = extra
    additional = guarded.get("additional_info")
    if isinstance(additional, dict):
        guarded["additional_info"] = prune_forbidden(copy.deepcopy(additional))
    return guarded


def tag_c3(obs):
    """Mark an observation as C3 provenance without altering its text."""
    tagged = dict(obs)
    extra = dict(tagged.get("extra_info") or {})
    extra["context_mode"] = "C3"
    extra["scoring_visible"] = True
    tagged["extra_info"] = extra
    return tagged


def tag_result(result=None, mode=None, policy_rev_=None):
    """Attach mode/policy revision to a lifecycle/log result.

    Scoring/grading fields are stripped so this can be logged alongside an
    evaluator without leaking them back into the agent context.
    """
    tag = {
        "mode": mode or current_mode(),
        "policy_rev": policy_rev_ or policy_rev(),
    }
    if isinstance(result, dict):
        tag.update(prune_forbidden(result))
    return tag
