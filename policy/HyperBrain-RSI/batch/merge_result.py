"""Merge an evaluator _result.json into a batch's official_result.json, per layout (the newer wins).

python batch/merge_result.py NEW_RESULT_JSON BATCH_OFFICIAL_RESULT_JSON
"""
import json
import sys
from pathlib import Path


def layouts(result):
    return {int(v["layout_id"]): v for v in (result.get("details") or {}).values()
            if isinstance(v, dict) and "layout_id" in v}


def main(src, dst):
    new = json.loads(Path(src).read_text())
    old = json.loads(Path(dst).read_text()) if Path(dst).exists() else {}
    merged = {**layouts(old), **layouts(new)}
    rows = [merged[k] for k in sorted(merged)]
    n, wins = len(rows), sum(1 for v in rows if v.get("success"))
    out = {"success_rate": wins / n if n else 0.0, "eval_time": n,
           "score": 100 * sum(float(v.get("score") or 0) for v in rows) / n if n else 0.0,
           "details": {str(i): v for i, v in enumerate(rows)}}
    Path(dst).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
