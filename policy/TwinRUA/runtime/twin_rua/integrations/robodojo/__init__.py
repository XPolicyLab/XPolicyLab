"""RoboDojo entrypoints."""

from argparse import BooleanOptionalAction

from twin_rua.integrations.gripper import GripperOptions


class RobodojoOptions(GripperOptions):
    perception: str = "sam3"
    include_extra_task_requirements: bool = False


def add_cli_args(parser):
    from twin_rua.integrations.gripper import add_gripper_cli_args

    add_gripper_cli_args(parser)
    group = parser.add_argument_group("RoboDojo task instructions")
    group.add_argument("--perception", choices=("sam3", "twin"), default="sam3")
    group.add_argument(
        "--include-extra-task-requirements",
        action=BooleanOptionalAction,
        default=False,
        help="Compatibility option only. No extra task requirements are added.",
    )


def validate_cli(args):
    from twin_rua.integrations.gripper import validate_gripper_cli

    if args.vla_review is None:
        args.vla_review = "hybrid" in args.tool_modules
    if args.perception == "twin" and args.tool_profile != "direct":
        raise ValueError("Twin requires the direct profile")
    validate_gripper_cli(args)


def create_session(context):
    from twin_rua.integrations.gripper import create_session as build
    from twin_rua.integrations.robodojo.action_binding import create_binding

    return build(context, binding_factory=create_binding)


def get_integration_spec():
    from twin_rua.integrations.gripper import CLEAN_TOOLS, DIRECT_TOOLS, HYBRID_TOOLS, build_gripper_spec

    spec = build_gripper_spec(name="robodojo", create_session=create_session,
                              tool_profiles={"clean": CLEAN_TOOLS, "direct": DIRECT_TOOLS, "hybrid": HYBRID_TOOLS},
                              add_cli_args=add_cli_args, validate_cli=validate_cli, config_model=RobodojoOptions)
    spec.deployment_module = "twin_rua.integrations.robodojo.deployment"
    return spec


def create_observation_profile(episode, session_dir):
    from twin_rua.context.prompt import get_prompts_dir
    from twin_rua.observation.episode import create_observation_profile as build

    return build(episode, session_dir,
                 extra_guides=(get_prompts_dir() / "observer/robodojo_main.md",))
