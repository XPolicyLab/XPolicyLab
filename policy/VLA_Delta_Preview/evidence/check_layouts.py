"""Validate layout fingerprints using RoboDojo's ARX5 evaluation assets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def key(row):
    return row["task"], row["seed"], row["layout_id"]


def audit(assets):
    root = assets / "Eval_Layout/RoboDojo/arx_x5"
    canonical = {}
    for row in read("layouts.csv"):
        task, seed, layout = item = key(row)
        content = (root / seed / f"{task}_{layout}.json").read_bytes()
        compact = json.dumps(json.loads(content), sort_keys=True, separators=(",", ":"))
        canonical[item] = hashlib.sha256(compact.encode()).hexdigest()
        if canonical[item] != row["layout_sha256"]:
            raise ValueError(f"Asset mismatch at {item}")
    scored = set()
    for row in read("local_episodes.csv"):
        item = key(row)
        if canonical[item] != row["layout_sha256"]:
            raise ValueError(f"Episode layout mismatch at {item}")
        scored.add(item)
    counts = (len(canonical), len(scored))
    if counts != (8070, 6300):
        raise ValueError(f"Unexpected coverage {counts}")
    print("Verified layouts and scored IDs:", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    audit(parser.parse_args().assets)
