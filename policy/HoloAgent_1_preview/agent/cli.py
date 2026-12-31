"""Command parsing, process supervision, and exit status."""

from __future__ import annotations

import argparse
import os
import sys
import signal
from pathlib import Path

from XPolicyLab.policy.HoloAgent_1_preview.agent import __version__
from XPolicyLab.policy.HoloAgent_1_preview.agent.config import (
    _nonnegative,
    _positive,
    public_config,
    resolve_config,
)
from XPolicyLab.policy.HoloAgent_1_preview.agent.agents import get_agent_backend, list_agent_backends
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations import load_integration


def _probe_integration_name(argv: list[str] | None = None) -> str | None:
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("command", nargs="?")
    probe.add_argument("--integration", dest="integration")
    return probe.parse_known_args(argv)[0].integration


def build_parser(integration_spec=None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="holoagent-1-preview",
        description="holoagent-1-preview — A robot agent built on Codex and Claude Code", allow_abbrev=False
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    agent = common.add_argument_group("Agent")
    agent.add_argument(
        "--integration",
        dest="integration",
        required=True,
        help="Required environment integration, such as robodojo or robouse",
    )
    agent.add_argument("--agent",
        dest="agent_backend",
        choices=list_agent_backends(),
        default="codex",
    )
    agent.add_argument("--model", required=True, help="Explicit provider model ID")
    agent.add_argument(
        "--max-turns",
        type=_nonnegative,
        default=0,
        help="Agent turn limit; 0 disables (use --episode-timeout-s for wall time)",
    )
    agent.add_argument(
        "--skill-writing", action=argparse.BooleanOptionalAction, default=False,
        help="Enable writing Markdown experience within the episode skill namespace",
    )
    common.add_argument("--tool-profile",
        choices=tuple(integration_spec.tool_profiles) if integration_spec else None,
        help="Integration tool composition; defaults to its declared default profile")
    visibility = common.add_argument_group("Tool visibility debugging")
    visibility.add_argument(
        "--tool-debug", action="store_true",
        help="Select the exact agent tool set with --tools; preserve modes, prompts and scheduling",
    )
    visibility.add_argument(
        "--tools", nargs="*", default=[], metavar="SELECTOR",
        help="Debug only: tool names or @skills, @scene, @motion, @workspace, @observation, @jobs; empty exposes none",
    )
    execution = common.add_argument_group("Execution and observation")
    execution.add_argument(
        "--interaction-mode", choices=("tool_calling", "code_as_policy", "code-as-policy-subtask-planner", "subtask_plan"), default="tool_calling",
        help="Direct tools, shell programs, persistent Python cells, or tool-free subtask planning",
    )
    execution.add_argument("--subtask-max-checks", type=_positive, default=8,
                           help="Maximum execution windows per planned subtask (default: 8)")
    execution.add_argument(
        "--tool-return-mode", choices=("immediate", "background"), default="background",
    )
    execution.add_argument(
        "--resource-scheduling", choices=("per-resource", "global-serial"), default="per-resource",
    )
    execution.add_argument(
        "--observation-profile",
        default="none",
        help="Environment observation sidecar; requires per-resource scheduling",
    )
    images = execution.add_mutually_exclusive_group()
    images.add_argument(
        "--image-size", nargs=2, type=_positive, metavar=("WIDTH", "HEIGHT"),
        default=(480, 360), help="Resize planner images to WIDTH HEIGHT (default: 480 360)",
    )
    images.add_argument(
        "--native-image-size", dest="image_size", action="store_const", const=None,
        help="Keep planner images at their native resolution",
    )
    execution.add_argument(
        "--image-layout", choices=("horizontal", "separate"), default="horizontal",
        help="Join planner views horizontally or attach them separately (default: horizontal)",
    )
    services = common.add_argument_group("Services")
    for name in ("env-url", "sam3-url"):
        services.add_argument("--" + name, "--" + name.replace("-", "_"))
    services.add_argument("--env-timeout-s", type=_positive, default=450,
                          help="Environment HTTP request timeout in seconds (default: 450)")
    services.add_argument("--action-model-url", "--action_model_url", dest="action_model_url"
    )
    services.add_argument(
        "--no-sam3", action="store_true", help="Explicitly disable SAM3"
    )
    from XPolicyLab.policy.HoloAgent_1_preview.agent.agents.runtime import add_model_arguments
    add_model_arguments(common)
    parser.agent_options = {}
    for backend in list_agent_backends():
        before = set(common._option_string_actions)
        get_agent_backend(backend).add_cli_arguments(common)
        parser.agent_options[backend] = set(common._option_string_actions) - before
    output = common.add_argument_group("Output and diagnostics")
    output.add_argument("--output-dir")
    output.add_argument(
        "--save-exchanges", action=argparse.BooleanOptionalAction, default=True,
        help="Archive model requests/responses; disabling releases temporary inputs after successful training export, retaining images and diagnostics",
    )
    output.add_argument(
        "--telemetry", choices=("off", "standard", "debug"), default="standard"
    )
    output.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO"
    )
    output.add_argument(
        "--print-config",
        action="store_true",
        help="Print resolved non-secret configuration, without connecting",
    )
    output.add_argument(
        "--validate-config",
        action="store_true",
        help="Validate offline, without connecting or resetting",
    )
    if integration_spec is not None:
        integration_spec.add_cli_args(common)
    run = subparsers.add_parser(
        "run", parents=[common], allow_abbrev=False, help="Run the agent on one robot task"
    )
    run.add_argument(
        "--instruction", help="Override the environment's task instruction"
    )
    run.add_argument(
        "--episode-timeout-s",
        type=_nonnegative,
        default=10800,
        help="Agent episode wall clock budget; excludes managed environment startup; 0 disables",
    )
    run.set_defaults(deploy=None, monitor=False)
    return parser


def main(argv=None, *, _supervised=False) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    integration_name = _probe_integration_name(argv)
    try:
        integration_spec = (
            load_integration(integration_name).get_integration_spec()
            if integration_name
            else None
        )
    except ValueError as error:
        build_parser().error(str(error))
    parser = build_parser(integration_spec)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        raise SystemExit(1)
    resolve_config(args, parser, integration_spec, argv)
    if args.print_config or args.validate_config:
        import json

        print(
            json.dumps(public_config(args), ensure_ascii=False, indent=2)
            if args.print_config
            else "Configuration valid"
        )
        return
    if args.command == "run" and args.episode_timeout_s and not _supervised:
        import shutil

        timeout = shutil.which("timeout")
        command = [
            sys.executable,
            "-c",
            "from XPolicyLab.policy.HoloAgent_1_preview.agent.cli import main; main(_supervised=True)",
            *argv,
        ]
        if timeout is not None:
            # GNU timeout supervises the process group: INT first, then KILL after 30s.
            # Mark the child through a function argument, not a public flag or inherited variable.
            os.execv(timeout, [timeout, "--signal=INT", "--kill-after=30s",
                               str(args.episode_timeout_s), *command])
        # macOS images do not ship GNU timeout. Keep the same signal/exit contract
        # with Python's process supervisor instead of rejecting an otherwise valid run.
        import subprocess
        child = subprocess.Popen(command)
        try:
            raise_code = child.wait(timeout=args.episode_timeout_s)
        except subprocess.TimeoutExpired:
            child.send_signal(getattr(signal, "SIGINT", 2))
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise SystemExit(124)
        raise SystemExit(raise_code)
    from XPolicyLab.policy.HoloAgent_1_preview.agent.telemetry.logging import configure_logging

    configure_logging(args.log_level)
    from XPolicyLab.policy.HoloAgent_1_preview.agent.session import run
    run(args)


if __name__ == "__main__":
    main()
