"""Shared actor configuration and lifecycle assembly for any tool family."""
from __future__ import annotations

import argparse
import re
from argparse import BooleanOptionalAction
from dataclasses import replace
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field

from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.base import IntegrationOptions
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.composition import ToolModule
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.registry import list_provider_profiles, validate_provider_profile
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.client import ActorClient
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.hybrid.provider import HybridTools, unavailable_tools, tool_policies
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.hybrid.reviewer import ChunkReviewer
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.hybrid.runner import actor_action_limits


class HybridOptions(IntegrationOptions):
    action_profile: Literal["direct", "hybrid"] | None = None
    action_model_binding: str | None = None
    action_model_checkpoint_sha256: str | None = None
    actor_max_chunks: int | None = Field(default=None, ge=1)
    actor_actions_per_chunk: int | None = Field(default=None, ge=1, strict=True)
    vla_review: bool | None = None
    vla_review_model: str | None = None
    vla_review_base_url: str | None = None
    vla_review_adapter: str | None = None
    vla_review_api_key: str | None = Field(default=None, exclude=True, repr=False)


def add_hybrid_cli_args(parser: argparse.ArgumentParser) -> None:
    """Configure actor execution independently of the environment embodiment."""
    group = parser.add_argument_group("Hybrid actor")
    group.add_argument("--action-profile", choices=("direct", "hybrid"),
                       help="Compatibility alias for --tool-profile")
    group.add_argument("--action-model-binding",
                       help="Explicit actor binding; defaults to the environment's binding")
    group.add_argument("--actor-max-chunks", type=int,
                       help="Default max_chunks for actor_act; explicit tool arguments override it")
    group.add_argument("--actor-actions-per-chunk", type=int,
                       help="Default executed actions per chunk (25 in subtask_plan; binding default otherwise)")
    group.add_argument("--action-model-checkpoint-sha256",
        dest="action_model_checkpoint_sha256",
    )
    group.add_argument("--vla-review",
        dest="vla_review",
        action=BooleanOptionalAction,
        default=None,
    )
    group.add_argument("--vla-review-model")
    group.add_argument("--vla-review-base-url")
    group.add_argument("--vla-review-adapter", choices=list_provider_profiles(client_protocol="responses"))
    group.add_argument("--vla-review-api-key", dest="_vla_review_api_key")


def validate_wam_only_cli(args: Any) -> None:
    """Validate the WAM-only capability profile without changing its composition."""
    if args.interaction_mode != "subtask_plan":
        raise ValueError("wam_only currently requires --interaction-mode subtask_plan")
    if tuple(args.tool_modules) != ("hybrid", "episode"):
        raise ValueError("wam_only must declare exactly the actor and episode modules")
    if args.skill_writing or args.tool_debug or args.tools or args.observation_profile != "none":
        raise ValueError("wam_only prohibits skill writing, tool debugging/selection and observation sidecars")
    if args.sam3_url:
        raise ValueError("wam_only prohibits perception services")
    args.no_sam3 = True
    if args.vla_review is None:
        args.vla_review = False


def validate_hybrid_cli(args: Any) -> None:
    """Validate actor and reviewer settings without opening a service."""
    binding = getattr(args, "action_model_binding", None)
    chunks = getattr(args, "actor_max_chunks", None)
    actions = getattr(args, "actor_actions_per_chunk", None)
    if actions is not None:
        if isinstance(actions, bool) or not isinstance(actions, int) or actions < 1:
            raise ValueError("--actor-actions-per-chunk must be a positive integer")
        if "hybrid" not in args.tool_modules:
            raise ValueError("--actor-actions-per-chunk requires the hybrid action profile")
    if chunks is not None:
        if chunks < 1:
            raise ValueError("--actor-max-chunks must be positive")
        if "hybrid" not in args.tool_modules:
            raise ValueError("--actor-max-chunks requires the hybrid action profile")
    if binding and "hybrid" not in args.tool_modules:
        raise ValueError("--action-model-binding requires the hybrid action profile")
    if args.vla_review and "hybrid" not in args.tool_modules:
        raise ValueError("--vla-review requires the hybrid action profile")
    args.vla_review_model = args.vla_review_model or args.model
    # A separate reviewer endpoint/profile is resolved when the action binding
    # decides whether review is enabled. Messages endpoints cannot be inherited
    # merely because their bodies are passed through unchanged.
    if args.provider_profile in list_provider_profiles(client_protocol="responses"):
        args.vla_review_base_url = args.vla_review_base_url or args.provider_url
        args.vla_review_adapter = args.vla_review_adapter or args.provider_profile
    if args.vla_review_adapter:
        validate_provider_profile(args.vla_review_adapter, client_protocol="responses")
    if "hybrid" in args.tool_modules and args.vla_review is True:
        _validate_reviewer_endpoint(args)
    if args.vla_review_base_url:
        address = urlsplit(args.vla_review_base_url)
        if address.scheme not in {"http", "https"} or not address.hostname:
            raise ValueError("Reviewer endpoint must be an absolute HTTP(S) URL")
    if "hybrid" in args.tool_modules and not args.action_model_url:
        raise ValueError("Hybrid requires --action-model-url")
    checkpoint = getattr(args, "action_model_checkpoint_sha256", None)
    if "hybrid" in args.tool_modules and (not checkpoint or re.fullmatch(r"[0-9a-f]{64}", checkpoint) is None):
        raise ValueError("Hybrid requires --action-model-checkpoint-sha256 with 64 lowercase hex characters")
    if args.action_model_url:
        address = urlsplit(args.action_model_url)
        if (address.scheme not in {"http", "https"} or not address.hostname
                or address.query or address.fragment):
            raise ValueError("Actor endpoint must be an absolute HTTP(S) base URL")


def _validate_reviewer_endpoint(args):
    if not args.vla_review_model:
        raise ValueError("An enabled reviewer requires --vla-review-model or an agent model")
    if not args.vla_review_adapter or not args.vla_review_base_url:
        raise ValueError("An enabled reviewer requires a Responses-compatible "
                         "--vla-review-adapter and --vla-review-base-url; "
                         "a Messages planner endpoint cannot be inherited")
    validate_provider_profile(args.vla_review_adapter, client_protocol="responses")


def configure_hybrid(session):
    """Own services here; bindings only translate between declared contracts."""
    args, episode = session.args, session.episode
    binding_factory = session.binding_factory
    if binding_factory is None:
        raise ValueError("This integration has no hybrid binding factory")
    checkpoint = args.action_model_checkpoint_sha256
    if not checkpoint:
        raise ValueError("Hybrid requires --action-model-checkpoint-sha256")
    actor = session.own(ActorClient(args.action_model_url,
        checkpoint_sha256=checkpoint, tracer=session.context.tracer))
    wam_only = args.tool_profile == "wam_only"
    if wam_only and actor.info.runtime not in {"hwm_ws", "xpolicylab_hwm0"}:
        raise ValueError(f"wam_only requires an HWM/FastWAM actor (hwm_ws or xpolicylab_hwm0); got {actor.info.runtime!r}")
    name = args.action_model_binding or getattr(episode.description.environment, "action_binding", None)
    binding = binding_factory(name, args, episode.description, actor.info)
    if args.actor_max_chunks is not None:
        binding.capabilities = replace(binding.capabilities, default_max_chunks=args.actor_max_chunks)
    actions = args.actor_actions_per_chunk
    if actions is not None:
        _, maximum = actor_action_limits(binding)
        if actions > maximum:
            raise ValueError(f"--actor-actions-per-chunk must not exceed {maximum} for the selected binding and model")
        binding.capabilities = replace(binding.capabilities, default_actions=actions)
    enabled = binding.reviewer_supported if args.vla_review is None else args.vla_review
    if enabled and not binding.reviewer_supported:
        raise ValueError("The selected binding does not support actor review")
    if enabled:
        _validate_reviewer_endpoint(args)
    reviewer = session.own(ChunkReviewer(enabled=enabled,
        model=args.vla_review_model, base_url=args.vla_review_base_url,
        api_key=args._vla_review_api_key, adapter=args.vla_review_adapter,
        prompt_path=binding.reviewer_prompt, validator=binding.validate_decision,
        tracer=session.context.tracer))
    session.action_model_name = actor.info.model
    return HybridTools(episode, actor=actor, binding=binding, reviewer=reviewer)


HYBRID_MODULE = ToolModule("hybrid", configure_hybrid, tool_policies(),
    runtime_prompts=("hybrid.md",),
    declare_unavailable=lambda session: unavailable_tools(session.episode))
