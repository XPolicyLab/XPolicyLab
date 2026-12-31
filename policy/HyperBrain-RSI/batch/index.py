"""Index a batch of episodes: `python batch/index.py RUNS_BATCH_DIR` writes RUNS_BATCH_DIR/index.csv
and the evaluator's score of each episode into its meta.json."""
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

FIELDS = ("task", "layout", "run_dir", "status", "success", "score", "steps", "step_lim", "executor", "model", "turns",
          "cost_usd", "prompt_tokens", "completion_tokens", "end_reason", "wall_s", "started", "repo_version",
          "errors")
EPISODE_DIR = re.compile(r"(?:L(.+)_)?(\d{8}-\d{6})(?:-\d+)?")


def read_json(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def episode_dirs(root):
    """Episode dirs <root>/<task>/[L<layout>_]<YYYYmmdd-HHMMSS>[-k], sorted by task, layout and start."""
    found = [d for task in Path(root).iterdir() if task.is_dir() and not task.is_symlink()
             for d in task.iterdir() if d.is_dir() and EPISODE_DIR.fullmatch(d.name) and (d / "meta.json").is_file()]
    return sorted(found, key=sort_key)


def sort_key(d):
    layout, stamp = EPISODE_DIR.fullmatch(d.name).groups()
    if layout is None:
        return d.parent.name, (2, 0, ""), stamp, d.name
    return d.parent.name, (0, int(layout), "") if layout.isdigit() else (1, 0, layout), stamp, d.name


def official_entries(task_dir):
    details = read_json(Path(task_dir) / "official_result.json").get("details")
    if not isinstance(details, dict):
        return []
    items = [(int(k) if str(k).isdigit() else 10**9, str(k), v) for k, v in details.items() if isinstance(v, dict)]
    return [v for _, _, v in sorted(items)]


def match_official(d, meta, order_index):
    """Match episode dir d to its entry in <task>/official_result.json (by layout_id, else chronological index)."""
    entries = official_entries(d.parent)
    if not entries:
        return None
    layout = meta.get("layout")
    if layout is None:
        m = EPISODE_DIR.fullmatch(d.name)
        layout = m.group(1) if m else None
    if layout is not None:
        found = [e for e in entries if str(e.get("layout_id")) == str(layout)]
        if found:
            return found[-1]
    if 0 <= order_index < len(entries):
        return entries[order_index]
    return None


def wall_s(meta):
    try:
        return (datetime.fromisoformat(meta["ended"]) - datetime.fromisoformat(meta["started"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


def count_lines(path):
    try:
        with open(path, errors="replace") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def record_official(d, meta, entry):
    """Write evaluator layout, score (0-100) and success into meta.json (post-run indexing only)."""
    if not entry or not meta:
        return meta.get("layout"), meta.get("score"), meta.get("success")
    changed = False
    layout = meta.get("layout")
    if layout is None and entry.get("layout_id") is not None:
        layout = entry["layout_id"]
        meta["layout"] = layout
        changed = True
    score = meta.get("score")
    if entry.get("score") is not None:
        sc = round(100 * float(entry["score"]), 2)
        if score != sc:
            score = sc
            meta["score"] = score
            changed = True
    success = meta.get("success")
    if entry.get("success") is not None:
        su = bool(entry["success"])
        if success != su:
            success = su
            meta["success"] = success
            changed = True
    if changed:
        (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return layout, score, success


def row(root, d, order_index=0):
    meta = read_json(d / "meta.json")
    agent = meta.get("agent") if isinstance(meta.get("agent"), dict) else read_json(d / "agent" / "summary.json")
    entry = match_official(d, meta, order_index)
    layout, score, success = record_official(d, meta, entry)
    if layout is None:
        m = EPISODE_DIR.fullmatch(d.name)
        layout = m.group(1) if m and m.group(1) is not None else order_index
    values = {"task": meta.get("task") or d.parent.name,
              "layout": layout,
              "run_dir": d.relative_to(root).as_posix(),
              "status": meta.get("status"), "success": None if success is None else int(bool(success)),
              "score": score,
              "steps": meta.get("steps"), "step_lim": meta.get("step_lim"), "executor": meta.get("executor"),
              "model": meta.get("model") or agent.get("model"), "wall_s": wall_s(meta),
              "started": meta.get("started"), "repo_version": meta.get("repo_version"),
              "errors": count_lines(d / "errors.log")}
    for key in ("turns", "cost_usd", "prompt_tokens", "completion_tokens", "end_reason"):
        values[key] = agent.get(key)
    return {k: "" if values[k] is None else values[k] for k in FIELDS}


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def summary(rows):
    tasks = {}
    for r in rows:
        tasks.setdefault(r["task"], []).append(r)
    if len(tasks) > 1:
        tasks["ALL"] = rows
    print(f"{'task':<32} {'episodes':>8} {'successes':>9} {'mean_score':>10} {'mean_steps':>10} {'cost_usd':>9}")
    for task, rs in tasks.items():
        steps = [s for s in (number(r["steps"]) for r in rs) if s is not None]
        cost = sum(c for c in (number(r["cost_usd"]) for r in rs) if c is not None)
        scores = [s for s in (number(r["score"]) for r in rs) if s is not None]
        mean = f"{sum(steps) / len(steps):.1f}" if steps else "-"
        mean_score = f"{sum(scores) / len(scores):.2f}" if scores else "-"
        wins = sum(1 for r in rs if r["success"] == 1)
        print(f"{task:<32} {len(rs):>8} {wins:>9} {mean_score:>10} {mean:>10} {cost:>9.4f}")


def main(argv):
    if len(argv) != 1 or not Path(argv[0]).is_dir():
        print("usage: python batch/index.py RUNS_BATCH_DIR", file=sys.stderr)
        return 2
    root = Path(argv[0])
    counts = {}
    rows = []
    for d in episode_dirs(root):
        idx = counts.get(d.parent, 0)
        counts[d.parent] = idx + 1
        rows.append(row(root, d, idx))
    out = root / "index.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[index] {len(rows)} episode(s) -> {out}")
    if rows:
        summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
