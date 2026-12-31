"""RoboDojo entrypoints and environment-specific task requirements."""

from dataclasses import replace


def validate_cli(args):
    from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.gripper import validate_gripper_cli

    if args.vla_review is None:
        args.vla_review = "hybrid" in args.tool_modules
    if args.tool_profile == "hwm_first" and args.interaction_mode != "code-as-policy-subtask-planner":
        raise ValueError("hwm_first requires --interaction-mode code-as-policy-subtask-planner")
    if (args.tool_profile in {"hybrid", "hwm_first"} and args.interaction_mode == "code-as-policy-subtask-planner"
            and args.skill_writing):
        raise ValueError("RoboDojo planned Hybrid does not support --skill-writing")
    if args.tool_profile == "clean":
        if args.sam3_url:
            raise ValueError("clean does not use SAM3; remove --sam3-url")
        if getattr(args, "deploy", None) == "local" and getattr(args, "depth", None) is not False:
            raise ValueError("clean requires --no-depth for local deployment")
    validate_gripper_cli(args)


def create_session(context):
    from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.gripper import create_session as build

    from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.robodojo.action_binding import create_binding

    return build(context, binding_factory=create_binding)


def get_integration_spec():
    from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.gripper import (
        CLEAN_TOOLS, MINIMAL_TOOLS, DIRECT_TOOLS, HYBRID_TOOLS, WAM_ONLY_TOOLS, build_gripper_spec,
    )

    hybrid_tools = tuple(replace(module, enabled=lambda args: getattr(args, "interaction_mode", None)
                                 != "code-as-policy-subtask-planner") if module.name == "skills" else module
                         for module in HYBRID_TOOLS)
    spec = build_gripper_spec(name="robodojo", create_session=create_session,
                              tool_profiles={"clean": CLEAN_TOOLS, "minimal": MINIMAL_TOOLS, "direct": DIRECT_TOOLS,
                                             "hybrid": hybrid_tools, "hwm_first": hybrid_tools, "wam_only": WAM_ONLY_TOOLS},
                              validate_cli=validate_cli)
    return spec


def create_observation_profile(episode, session_dir):
    from XPolicyLab.policy.HoloAgent_1_preview.agent.context.prompt import get_prompts_dir
    from XPolicyLab.policy.HoloAgent_1_preview.agent.observation.episode import create_observation_profile as build

    return build(episode, session_dir,
                 extra_guides=(get_prompts_dir() / "observer/robodojo_main.md",))
