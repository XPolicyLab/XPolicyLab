"""Restore historical result JSONs, validate digests and rerun the RoboDojo summary."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def restore(root):
    with (HERE / "run_headers.csv").open() as stream:
        runs = {r["source_sha256"]: dict(success_rate=float(r["success_rate"]),
                eval_time=int(r["eval_time"]), score=float(r["score"]), details={})
                for r in csv.DictReader(stream)}
    groups = {}
    layouts = set()
    with (HERE / "local_episodes.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = row["source_sha256"]
            task, seed = row["task"], int(row["seed"])
            layout = int(row["layout_id"])
            if not re.fullmatch("[a-zA-Z0-9_]+", task) or seed not in range(3):
                raise ValueError("Invalid task or seed")
            run = groups.setdefault((task, seed), dict(runs[key], details={}, digest=key))
            if run["digest"] != key:
                raise ValueError("Inconsistent run")
            details = run["details"]
            if row["episode"] in details or (task, seed, layout) in layouts:
                raise ValueError("Duplicate episode or layout")
            layouts.add((task, seed, layout))
            detail = dict(layout_id=layout,
                success={"True": True, "False": False}[row["success"]], score=float(row["score"]))
            if row.get("error"):
                detail["error"] = row["error"]
            details[row["episode"]] = detail
    if len(layouts) != 6300 or len(groups) != 162:
        raise ValueError("Unexpected coverage")
    for (task, seed), run in groups.items():
        key = run.pop("digest")
        data = (json.dumps(run, indent=2) + "\n").encode()
        if sha256(data).hexdigest() != key:
            raise ValueError(f"Result hash mismatch for {task}, seed {seed}")
        folder = root / task / "VLA_Delta_local_source" / "arx_x5" / f"{seed}_ckpt_name=local,action_type=ee" / "record"
        folder.mkdir(parents=True)
        (folder / "_result.json").write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robodojo", type=Path)
    script = parser.parse_args().robodojo.resolve() / "scripts/internal/summarize_result.py"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        restore(root)
        subprocess.run([sys.executable, str(script)], check=True, cwd=script.parents[2],
                       env=dict(os.environ, ROBODOJO_EVAL_ROOT=temp))
        if (root / "_summary.md").read_bytes() != (HERE / "local_summary.md").read_bytes():
            raise ValueError("Summary differs")
        print("Verified 162 original JSON digests and the summary.")


if __name__ == "__main__":
    main()
