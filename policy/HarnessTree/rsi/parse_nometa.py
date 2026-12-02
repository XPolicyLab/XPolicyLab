"""Read seed-0 n=1 verdicts from workspace evaluator and policy artifacts."""

import json
import os
import re
from pathlib import Path

from .rsi_tool import TASKS


STATE_HOME = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
ROOT = Path(os.environ.get("HARNESS_RSI_RUN_DIR") or STATE_HOME / "xpolicylab" / "harness-rsi")


def summarize(task):
    log = ROOT / f"nometa_{task}_sim_n1.log"
    if not log.exists():
        return {"task": task, "status": "not started"}
    text = log.read_text(errors="replace")
    tag_match = re.search(r"\[NOMETA\] task=\S+ seed=0 EVAL_ENV_TYPE=sim EVAL_NUM=1 sim_gpu=\S+ tag=(\S+)", text)
    if not tag_match:
        raise ValueError(f"missing n=1 invocation header: {log.name}")
    tag = tag_match[1]
    footer = re.search(r"\[NOMETA\] exit=(\d+) wall_s=(\d+)", text)
    row = {"task": task, "run": tag, "log": log.name, "status": "running"}
    if footer:
        row.update(status="no evaluator verdict", exit_code=int(footer[1]), wall_s=int(footer[2]))
    scene_line = next((line for line in text.splitlines() if line.startswith("[RSI] scene ")), None)
    if scene_line:
        scene = json.loads(scene_line.removeprefix("[RSI] scene "))
        row["executed_wrist_looks"] = sum(bool(look.get("executed")) for look in scene["active_look_log"])
    row["geometry_bound"] = "[RSI] geometry " in text
    overlay = ROOT / "runs" / tag / "overlay" / f"{task}.py"
    if overlay.is_file():
        row["overlay"] = str(overlay.relative_to(ROOT))
    policy = list((ROOT / "runs" / tag / "policy").glob("*/result.json"))
    if len(policy) == 1:
        result = json.loads(policy[0].read_text())
        row.update(policy_result=str(policy[0].relative_to(ROOT)), policy_status=result["status"],
                   policy_error=result["error"], policy_elapsed_s=result["elapsed_s"],
                   policy_success=result["environment_success"], motion_receipts=len(result["motion_receipts"]))
    evaluator = list((ROOT / "eval_result").glob(f"*/{task}/HarnessTree/arx_x5/*/{tag}/_result.json"))
    if len(evaluator) == 1:
        result = json.loads(evaluator[0].read_text())
        details = list(result["details"].values())
        if result["eval_time"] != 1 or len(details) != 1 or details[0]["layout_id"] != 0:
            raise ValueError(f"{task}: not one completed seed-0 trial")
        success = details[0]["success"]
        if ("policy_success" in row and success != row["policy_success"]) or result["success_rate"] != float(success):
            raise ValueError(f"{task}: contradictory success flags")
        row.update(status="n=1 complete", evaluator_result=str(evaluator[0].relative_to(ROOT)),
                   success_rate=result["success_rate"], score=result["score"], success=success)
    return row


if __name__ == "__main__":
    print(json.dumps([summarize(task) for task in TASKS], indent=2))
