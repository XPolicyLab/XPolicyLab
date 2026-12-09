from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.eval_fleet_runner import SOURCE_SHA256, prepare
from noe_robotwin.config import load_config


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ssh(host: str, command: list[str]) -> str:
    result = subprocess.run(
        [
            "ssh",
            "-n",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            host,
            shlex.join(command),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def plan(hosts: list[str], gpu_ids: list[int], seed: int, window: int) -> list[dict]:
    base = 100000 * (1 + seed)
    return [
        {
            "host": host,
            "gpu": gpu,
            "start": base + index * window,
            "stop": base + (index + 1) * window,
            "port": 48300 + gpu,
        }
        for index, (host, gpu) in enumerate(
            (host, gpu) for host in hosts for gpu in gpu_ids
        )
    ]


def launch(args: argparse.Namespace) -> None:
    hosts = args.hosts.split(",")
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", args.gpu_ids):
        raise ValueError("Provide comma-separated GPU IDs")
    gpu_ids = [int(gpu) for gpu in args.gpu_ids.split(",")]
    if not hosts or not all(re.fullmatch(r"[A-Za-z0-9._@-]+", host) for host in hosts):
        raise ValueError("Provide comma-separated SSH hosts without shell syntax")
    if (
        len(set(hosts)) != len(hosts)
        or len(set(gpu_ids)) != len(gpu_ids)
        or not all(0 <= gpu <= 7 for gpu in gpu_ids)
    ):
        raise ValueError("Duplicate hosts/GPUs or GPU ID outside 0..7")
    if (
        args.seed < 0
        or args.window < 1
        or args.port_base < 1024
        or args.port_base + max(gpu_ids) > 65535
    ):
        raise ValueError("Invalid seed, candidate window or port range")
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.task):
        raise ValueError("Invalid task name")
    shard_plan = plan(hosts, gpu_ids, args.seed, args.window)
    for shard in shard_plan:
        shard["port"] = args.port_base + shard["gpu"]
    if args.dry_run:
        print(json.dumps({"shards": shard_plan, "test_num": 100}, indent=2))
        return
    root = args.root.resolve()
    policy = args.policy.resolve()
    checkpoint = args.checkpoint.resolve()
    config = args.config.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    evaluator = root / "scripts/eval_policy_xpolicylab.py"
    if not all(
        path.is_file()
        for path in (evaluator, config, policy / "tools/eval_fleet_worker.sh")
    ):
        raise FileNotFoundError(
            "RoboTwin evaluator, selected YAML or NOE fleet worker missing"
        )
    if digest(evaluator) != SOURCE_SHA256:
        raise ValueError(f"Unreviewed RoboTwin evaluator version: {evaluator}")
    for host in hosts:
        ssh(host, ["test", "-f", str(evaluator)])
        ssh(host, ["test", "-f", str(policy / "tools/eval_fleet_worker.sh")])
    output.mkdir(parents=True)
    prepare(evaluator, output / "eval_policy_xpolicylab.py")
    resolved = load_config(config)
    frozen_config = output / "config.resolved.yaml"
    frozen_config.write_text(yaml.safe_dump(resolved, sort_keys=False))
    manifest = {
        "task": args.task,
        "setting": args.setting,
        "seed": args.seed,
        "test_num": 100,
        "checkpoint": str(checkpoint),
        "config": str(config),
        "config_sha256": digest(config),
        "resolved_config_sha256": digest(frozen_config),
        "stats": str(args.stats),
        "stats_sha256": digest(args.stats),
        "evaluator_sha256": digest(evaluator),
        "shards": shard_plan,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    worker = policy / "tools/eval_fleet_worker.sh"
    for shard in shard_plan:
        job = output / f"host-{hosts.index(shard['host']):02d}-gpu-{shard['gpu']}"
        job.mkdir()
        label = f"noe-{output.name}-h{hosts.index(shard['host'])}-g{shard['gpu']}"
        command = [
            "bash",
            str(worker),
            str(root),
            str(policy),
            str(output),
            args.task,
            args.setting,
            str(checkpoint),
            str(frozen_config),
            str(args.policy_env),
            str(args.eval_env),
            str(shard["gpu"]),
            str(shard["port"]),
            str(args.seed),
            str(shard["start"]),
            str(shard["stop"]),
            label,
            args.extra_pythonpath,
        ]
        script = (
            "nohup setsid timeout --signal=TERM --kill-after=30s 10800 "
            + shlex.join(command)
            + " > "
            + shlex.quote(str(job / "launcher.log"))
            + " 2>&1 < /dev/null & echo $!"
        )
        try:
            pid = ssh(shard["host"], ["bash", "-lc", script])
            if not pid.isdigit():
                raise RuntimeError(f"No launcher PID on {shard['host']}: {pid}")
            (job / "launcher.pid").write_text(pid + "\n")
            print(
                f"START {shard['host']} GPU {shard['gpu']} seeds [{shard['start']}, {shard['stop']}) pid {pid}",
                flush=True,
            )
        except Exception:
            print(
                f"Dispatch failed; inspect already started workers under {output}",
                flush=True,
            )
            raise


def summarize(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text())
    records: dict[int, bool] = {}
    errors = []
    finished = 0
    for index, shard in enumerate(manifest["shards"]):
        job = (
            output
            / f"host-{index // len({item['gpu'] for item in manifest['shards']}):02d}-gpu-{shard['gpu']}"
        )
        log_path = job / "launcher.log"
        if not log_path.is_file():
            errors.append(f"Missing worker log: {job}")
            continue
        text = re.sub(r"\x1b\[[0-9;]*[mK]", "", log_path.read_text(errors="replace"))
        if "[MAIN] eval finished" in text:
            finished += 1
        if (
            "Traceback" in text
            or "Policy rollout error:" in text
            or "out of memory" in text.lower()
        ):
            errors.append(f"Worker failure: {job}")
        successes = 0
        count = 0
        for found in re.finditer(
            r"Success rate:\s*(\d+)/(\d+).*?current seed:\s*(\d+)", text
        ):
            current_successes, current_count, seed = map(int, found.groups())
            if (
                not shard["start"] <= seed < shard["stop"]
                or current_count != count + 1
                or current_successes - successes not in (0, 1)
                or seed in records
            ):
                errors.append(f"Invalid or duplicate episode at {job}: {seed}")
                continue
            records[seed] = bool(current_successes - successes)
            successes, count = current_successes, current_count
    selected = sorted(records.items())[: manifest["test_num"]]
    valid = (
        finished == len(manifest["shards"])
        and len(selected) == manifest["test_num"]
        and not errors
    )
    return {
        "status": "PASS" if valid else "INCOMPLETE",
        "setting": manifest["setting"],
        "task": manifest["task"],
        "finished_workers": finished,
        "expected_workers": len(manifest["shards"]),
        "valid_episodes": len(records),
        "first_100_successes": sum(success for _, success in selected)
        if valid
        else None,
        "first_100_last_seed": selected[-1][0] if valid else None,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("launch", "summary"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--policy-env", type=Path)
    parser.add_argument("--eval-env", type=Path)
    parser.add_argument("--hosts")
    parser.add_argument("--gpu-ids")
    parser.add_argument("--task")
    parser.add_argument("--setting", choices=("clean", "random"), default="clean")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int)
    parser.add_argument("--port-base", type=int, default=48300)
    parser.add_argument("--extra-pythonpath", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "summary":
        report = summarize(args.output)
        print(json.dumps(report, indent=2))
        if report["status"] != "PASS":
            raise SystemExit(1)
        return
    required = (
        "root",
        "policy",
        "checkpoint",
        "config",
        "stats",
        "policy_env",
        "eval_env",
        "hosts",
        "gpu_ids",
        "task",
    )
    if any(getattr(args, name) is None for name in required):
        parser.error(
            "launch requires root, policy, checkpoint, config, stats, envs, hosts, GPUs and task"
        )
    slots = len(args.hosts.split(",")) * len(args.gpu_ids.split(","))
    args.window = args.window or max(2, math.ceil(128 / slots))
    launch(args)


if __name__ == "__main__":
    main()
