"""Local, read-only preflight. No policy episode, model request or simulator."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import yaml

from XPolicyLab.policy.BetaHarness.model import Model
from XPolicyLab.policy.BetaHarness.release_check import policy_cli
from XPolicyLab.policy.BetaHarness.episode_runtime import public_folder
from betaharness.demo_reference import Demo
from betaharness.v2.flags import MODEL, EFFORT


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("entry", help="public task entry, used only to locate its published demonstration")
    cli.add_argument("--allow-missing", action="store_true", help="also exercise the no-example fallback")
    args = cli.parse_args()
    config = yaml.safe_load(Path(__file__).with_name("deploy.yml").read_text("utf-8"))
    config["task_name"] = args.entry
    model = Model(config)
    try:
        subprocess.run([policy_cli(), "--version"], check=True)
        print("Profile", MODEL, EFFORT, "single-environment joint control")
        print("Preview v2 native renderer and asset hashes OK")
        demo = Demo(public_folder(args.entry))
        try:
            if not demo.info.get("loaded"):
                if not args.allow_missing:
                    raise SystemExit("No valid official MP4 triplet. Check the data directory.")
                print("No valid triplet, live-only evidence")
            else:
                print("Demo boards", {name: value.shape[:2] for name, value in demo.boards.items()})
        finally:
            demo.close()
        print("Review transport configured. No live model or service availability test was made.")
    finally:
        model.reset()


if __name__ == "__main__":
    main()
