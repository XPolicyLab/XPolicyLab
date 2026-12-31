# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License; see LICENSE.
"""Supported WAXMemory attention modes, shared with artifact validation."""

from wax.model.modules.mot_model.mot import InteractionRule

WAX_MODES = ("base_vmem", "joint_idm_vmem", "joint_vmem", "base", "joint_idm", "joint")
WAX_BASE_MODES = frozenset(("base_vmem", "base"))
WAX_VIDEO_MEMORY_MODES = frozenset(("base_vmem", "joint_idm_vmem", "joint_vmem"))
WAX_JOINT_MODES = frozenset(("joint_vmem", "joint"))


def validate_wax_memory_mode(mode: str, interaction=None) -> None:
    if mode not in WAX_MODES:
        raise ValueError(f"WAXMemory framework.variant must be one of {WAX_MODES}, got {mode!r}")
    if interaction is not None:
        raise ValueError("WAXMemory mode is selected only by framework.variant; remove framework.mot.interaction")


def wax_memory_rules(mode: str, interaction=None) -> list[InteractionRule]:
    validate_wax_memory_mode(mode, interaction)
    visible = {
        "history": ("history", "current"),
        "current": ("history", "current"),
        "future": ("history", "current", "future"),
    }
    rules = [InteractionRule(f"video.{q}", f"video.{k}", "full") for q, keys in visible.items() for k in keys]
    rules += [
        InteractionRule("action.action", "video.video", "key_first_frame" if mode in WAX_BASE_MODES else "full"),
        InteractionRule("action.action", "action.action", "full"),
    ]
    if mode not in WAX_VIDEO_MEMORY_MODES:
        rules.append(InteractionRule("action.action", "video.history", "full"))
    if mode in WAX_JOINT_MODES:
        # Observed history/current remain causal; only generated future video
        # exchanges information with the generated action chunk in both directions.
        rules.append(InteractionRule("video.future", "action.action", "full"))
    return rules
