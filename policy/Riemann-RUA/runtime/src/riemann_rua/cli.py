"""CLI for static verification and batch evidence reporting."""
from __future__ import annotations

import argparse
import json
import sys


def _json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def check() -> dict:
    """Verify RoboDojo prompts, clean pure-RGB proxy, and XPolicyLab adapter imports."""
    from riemann_rua.adapters.robodojo.clean import host, proxy, scene, state
    from riemann_rua.adapters.robodojo.xpl import adapter, session
    from riemann_rua.harness import prompts

    prompt = prompts.system_prompt("robodojo")
    checks = {
        "prompts_loaded": all(f"# {n}. " in prompt for n in range(1, 7)),
        "clean_proxy_ready": hasattr(proxy, "Robot") and not hasattr(proxy.Robot, "depth"),
        "clean_host_ready": hasattr(host, "RobotHost"),
        "clean_scene_ready": hasattr(scene, "Scene"),
        "clean_state_ready": hasattr(state, "parse_obs"),
        "xpl_adapter_ready": hasattr(adapter, "PolicyHost"),
        "xpl_session_ready": hasattr(session, "RoboDojoSession"),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _parser():
    parser = argparse.ArgumentParser(prog="riemann-rua", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Run static RoboDojo submission readiness checks")
    report = commands.add_parser("report", help="Read all cases from one fixed batch without running episodes")
    report.add_argument("--batch", required=True, help="Batch JSON or directory containing batch-result.json")
    report.add_argument("--json", action="store_true", help="Print the complete evidence report as JSON")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "check":
            res = check()
            _json(res)
            return 0 if res["passed"] else 1
        from riemann_rua.harness.evaluation import format_report, report_batch

        report = report_batch(args.batch)
        _json(report) if args.json else print(format_report(report))
        return 0 if report["evidence_complete"] else 1
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Riemann-RUA: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
