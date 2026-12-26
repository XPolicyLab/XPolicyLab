"""Run and summarize exactly three complete, explicitly selected evaluation runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from .audit import DIMENSIONS
from ..robodojo import evaluation_settings


def load_configs(paths):
    configs = [json.loads(Path(path).read_text()) for path in paths]
    if len(configs) != 3:
        raise ValueError("Exactly three evaluation configs are required")
    for config in configs:
        evaluation_settings(config)
    if {c["seed"] for c in configs} != {0, 1, 2}:
        raise ValueError("Expected distinct evaluation seeds 0, 1, 2")
    if len({c["run_id"] for c in configs}) != 3 or len({str(Path(c["output_root"]).resolve()) for c in configs}) != 3:
        raise ValueError("Each seed needs a distinct run ID and output directory")
    keys = ("checkpoint_step", "ckpt_name", "action_type", "policy_name", "env_cfg")
    reference = configs[0]
    for config in configs[1:]:
        if any(config.get(k) != reference.get(k) for k in keys):
            raise ValueError("Checkpoint, embodiment, policy and action type must match")
        if evaluation_settings(config) != evaluation_settings(reference):
            raise ValueError("Inference settings must match across evaluation seeds")
        if Path(config["robodojo_root"]).resolve() != Path(reference["robodojo_root"]).resolve():
            raise ValueError("Simulator roots must match")
        for key in ("tasks_file", "official_tasks_file"):
            if Path(config[key]).read_bytes() != Path(reference[key]).read_bytes():
                raise ValueError("Task inventories must match")
    return configs


def distribution(values):
    return dict(mean=statistics.mean(values), std=statistics.pstdev(values), per_seed=values)


def summarize(paths):
    configs = sorted(load_configs(paths), key=lambda c: c["seed"])
    reports, inputs = [], []
    bases = {task for tasks in DIMENSIONS.values() for task in tasks}
    for config in configs:
        path = Path(config["output_root"]) / "audit.json"
        payload = path.read_bytes()
        report = json.loads(payload)
        for key, expected in (("seed", config["seed"]), ("run_id", config["run_id"]),
                              ("checkpoint_name", config["ckpt_name"]), ("policy", config["policy_name"]),
                              ("embodiment", config["env_cfg"]), ("action_type", config["action_type"])):
            if report.get(key) != expected:
                raise ValueError(f"Audit identity mismatch: {path}: {key}")
        if (report.get("status") != "complete" or report.get("issues") != []
                or report.get("episodes") != 2100 or report.get("expected_episodes") != 2100
                or report.get("runnable_tasks") != 54 or report.get("official_cells") != 42
                or report.get("runner_summary_all_pass") is not True):
            raise ValueError(f"Incomplete or unaudited evaluation: {path}")
        if set(report["cells"]) != bases:
            raise ValueError(f"Invalid 42-cell inventory: {path}")
        for name, cell in report["cells"].items():
            if cell["episodes"] != 50:
                raise ValueError(f"Invalid episode count: {path}: {name}")
            for metric in ("score", "success_rate"):
                value = cell[metric]
                if not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError(f"Invalid {metric}: {path}: {name}")
        for metric, overall in (("score", "official_mean_score"), ("success_rate", "official_mean_success_rate")):
            dimension_values = []
            for name, tasks in DIMENSIONS.items():
                value = statistics.mean(report["cells"][task][metric] for task in tasks)
                if not math.isclose(value, report["dimensions"][name][metric], abs_tol=1e-8):
                    raise ValueError(f"Incorrect dimension aggregation: {path}: {name}")
                dimension_values.append(value)
            if not math.isclose(statistics.mean(dimension_values), report[overall], abs_tol=1e-8):
                raise ValueError(f"Incorrect five-dimension aggregation: {path}")
        reports.append(report)
        inputs.append(dict(seed=config["seed"], run_id=config["run_id"], audit=str(path.resolve()),
                           sha256=hashlib.sha256(payload).hexdigest()))
    result = dict(status="complete", episodes=6300, eval_seeds=[0, 1, 2],
                  checkpoint_name=configs[0]["ckpt_name"], checkpoint_step=configs[0]["checkpoint_step"],
                  inference=evaluation_settings(configs[0]), standard_deviation="population", inputs=inputs,
                  score=distribution([r["official_mean_score"] for r in reports]),
                  success_rate=distribution([r["official_mean_success_rate"] for r in reports]))
    for group in ("dimensions", "cells"):
        result[group] = {
            name: {metric: distribution([r[group][name][metric] for r in reports])
                   for metric in ("score", "success_rate")}
            for name in reports[0][group]
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs=3, required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run", action="store_true", help="Run the three evaluations before aggregation; start the policy server separately")
    args = parser.parse_args()
    load_configs(args.configs)
    if args.run:
        for path in args.configs:
            subprocess.run([sys.executable, "-m", "xx_wam_mem.cli", "eval", "--config", str(path.resolve())], check=True)
    report = summarize(args.configs)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# RoboDojo three-seed evaluation", "", "6300 episodes; seeds 0/1/2; population standard deviation.", "",
             "| Dimension | Score (mean ± std) | SR % (mean ± std) |", "|---|---:|---:|"]
    for name, values in {"Overall": report, **report["dimensions"]}.items():
        score, sr = values["score"], values["success_rate"]
        lines.append(f"| {name} | {score['mean']:.2f} ± {score['std']:.2f} | {sr['mean']:.2f} ± {sr['std']:.2f} |")
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "episodes", "score", "success_rate")}, indent=2))


if __name__ == "__main__":
    main()
