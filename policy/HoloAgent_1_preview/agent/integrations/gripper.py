"""Compose Direct gripper tools with independent scene and hybrid providers."""
from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Any
from urllib.parse import urlsplit

from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.base import IntegrationSpec
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.composition import ToolModule
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.episode_tools import CLEAN_SCENE_MODULE, EPISODE_MODULE, SCENE_MODULE, SKILLS_MODULE
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.hybrid import (
    HYBRID_MODULE, HybridOptions, add_hybrid_cli_args, validate_hybrid_cli,
)
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.prepared_episode import PreparedEpisodeSession
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.gripper.provider import GripperTools
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.gripper import provider as gripper


class GripperOptions(HybridOptions):
    run_id: str | None = None
    task: str | None = None


def add_gripper_cli_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Gripper episode")
    group.add_argument("--run-id", help="Optional expected episode identity")
    group.add_argument("--task", help="Optional expected native task identity")
    add_hybrid_cli_args(parser)


def validate_gripper_cli(args: Any) -> None:
    validate_hybrid_cli(args)
    if "scene" in args.tool_modules and not args.no_sam3 and not args.sam3_url:
        raise ValueError("Set --sam3-url or explicitly use --no-sam3")
    if args.sam3_url:
        address = urlsplit(args.sam3_url)
        if address.scheme not in {"http", "https"} or not address.hostname or address.query or address.fragment:
            raise ValueError("Perception endpoint must be an absolute HTTP(S) base URL")


GRIPPER_MODULE = ToolModule("gripper", lambda session: GripperTools(session.episode,
    enable_home=getattr(session.args, "interaction_mode", None) == "code-as-policy-subtask-planner",
    contact_preflight=getattr(session.args, "interaction_mode", None) == "code-as-policy-subtask-planner",
    settle_close=getattr(session.args, "interaction_mode", None) == "code-as-policy-subtask-planner"), gripper.tool_policies())

MINIMAL_GRIPPER_MODULE = ToolModule("minimal_gripper",
    lambda session: GripperTools(session.episode, names=("move", "hold")),
    {name: policy for name, policy in gripper.tool_policies().items() if name in {"move", "hold"}})
MINIMAL_TOOLS = (MINIMAL_GRIPPER_MODULE, EPISODE_MODULE)
CLEAN_ACTOR_MODULE = replace(HYBRID_MODULE, enabled=lambda args: bool(args.action_model_url),
                             runtime_prompts=("cells_clean_actor.md",))
CLEAN_TOOLS = (MINIMAL_GRIPPER_MODULE, CLEAN_SCENE_MODULE, CLEAN_ACTOR_MODULE, EPISODE_MODULE)

DIRECT_TOOLS = (SKILLS_MODULE, SCENE_MODULE, GRIPPER_MODULE, EPISODE_MODULE)
HYBRID_TOOLS = (SKILLS_MODULE, SCENE_MODULE, GRIPPER_MODULE, HYBRID_MODULE, EPISODE_MODULE)
WAM_ONLY_TOOLS = (HYBRID_MODULE, EPISODE_MODULE)


def create_session(context, *, binding_factory=None):
    return PreparedEpisodeSession(context, binding_factory=binding_factory)


def build_gripper_spec(*, name, create_session, tool_profiles,
                       add_cli_args=add_gripper_cli_args,
                       validate_cli=validate_gripper_cli, config_model=GripperOptions):
    return IntegrationSpec(name=name, create_session=create_session,
        add_cli_args=add_cli_args, tool_profiles=tool_profiles,
        debug_modules=(HYBRID_MODULE,), validate_cli=validate_cli, config_model=config_model)
