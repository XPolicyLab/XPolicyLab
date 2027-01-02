"""Run the MoraVLA server alone or with the official Mind2Act client."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .episode import run_scene
from .profiles import HERE, load_yaml, resolve


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", nargs="?", help="Mind2Act (case insensitive)")
    parser.add_argument("--bench-name", "--bench_name")
    parser.add_argument("--config", type=Path, default=HERE / "deploy.yml")
    parser.add_argument("--dry-run", action="store_true", help="Show settings without loading a checkpoint")
    parser.add_argument("--checkpoint", dest="ckpt_name")
    parser.add_argument("--gpu-id")
    parser.add_argument("--env-gpu-id")
    mind = parser.add_argument_group("Mind2Act")
    for option in (
        "backbone-config",
        "run-dir",
        "client-source-root",
        "model-id",
        "source-commit",
        "advertised-url",
        "spec",
        "asset-root",
        "sim-python",
        "host",
    ):
        mind.add_argument("--" + option)
    mind.add_argument("--port", type=int)
    mind.add_argument("--pitch", choices=("auto", "30", "35"))
    args = parser.parse_args(argv)
    if args.benchmark and args.bench_name:
        parser.error("Specify the benchmark only once")
    config = load_yaml(args.config)
    name = args.benchmark or args.bench_name or config.get("bench_name", "Mind2Act")
    reserved = {"benchmark", "bench_name", "config", "dry_run"}
    config["bench_name"] = name
    config.update({k: v for k, v in vars(args).items() if k not in reserved and v is not None})
    return args, resolve(config)


def mind2act_command(cfg):
    command = ["bash", str(HERE / "setup_eval_policy_server.sh"), "--checkpoint", str(cfg["ckpt_name"])]
    for key in (
        "backbone_config",
        "run_dir",
        "client_source_root",
        "model_id",
        "source_commit",
        "advertised_url",
        "host",
        "port",
        "pitch",
    ):
        if cfg.get(key) is not None:
            command += ["--" + key.replace("_", "-"), str(cfg[key])]
    return command


def main(argv=None):
    args, cfg = parse(argv)
    env = os.environ.copy()
    scene = [bool(cfg.get(key)) for key in ("spec", "asset_root", "sim_python")]
    if any(scene) and not all(scene):
        raise ValueError("Set spec, asset_root and sim_python together for a local Mind2Act run")
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    if not cfg.get("ckpt_name") or not cfg.get("backbone_config"):
        raise ValueError("Set Mind2Act ckpt_name and backbone_config in the profile or on the CLI")
    if not cfg["run_dir"]:
        cfg["run_dir"] = Path(tempfile.mkdtemp(prefix="moravla-")) / "run"
    cfg["run_dir"] = Path(cfg["run_dir"]).expanduser().resolve()
    command = mind2act_command(cfg)
    if cfg.get("gpu_id") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu_id"])
    env["MORA_PYTHON"] = sys.executable
    if all(scene) or os.getenv("EVAL_ENV_TYPE") == "debug":
        run_scene(cfg, command, env)
    else:
        os.execvpe("bash", command, env)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
