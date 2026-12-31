"""Run local GPU workers for the pinned RoboTwin evaluation loop."""
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

import yaml


def main():
    output, policy_env, sim_env, seed, policy_gpu, env_gpu = sys.argv[1:]
    root = Path(output).resolve()
    schedule = yaml.safe_load((root / "schedule.yaml").read_text())
    tasks = schedule["tasks"]
    gpus = schedule["gpu_ids"]
    if policy_gpu or env_gpu:
        gpus = [policy_gpu or 0]
    (root / "episodes").mkdir()
    database = root / "seeds.sqlite"
    first = 100000 * (int(seed) + 1)
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE tasks(task TEXT PRIMARY KEY,next_seed INTEGER,frontier INTEGER,valid INTEGER,finished INTEGER)")
        db.execute("CREATE TABLE results(task TEXT,seed INTEGER,win INTEGER,PRIMARY KEY(task,seed))")
        db.executemany("INSERT INTO tasks VALUES (?,?,?,0,0)", [(t, first, first) for t in tasks])
    adapter = Path(__file__).resolve().parents[1]
    processes = []
    try:
        for gpu in gpus:
            args = ["bash", str(adapter / "eval.sh"), "RoboTwin", tasks[0], root.name,
                    "aloha_agilex", "ee", seed, str(gpu), str(env_gpu or gpu), policy_env, sim_env]
            with (root / f"gpu_{gpu}.log").open("w") as log:
                processes.append(subprocess.Popen(args, env=dict(os.environ, NOE_SEED_DATABASE=str(database)),
                                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        while any(p.poll() is None for p in processes):
            if any(p.returncode not in (None, 0) for p in processes):
                raise RuntimeError(f"Worker failed; see GPU logs under {root}")
            time.sleep(1)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError(f"Worker failed; see GPU logs under {root}")
    finally:
        for proc in processes:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
    with sqlite3.connect(database) as db:
        rows = db.execute("SELECT t.task,COUNT(r.win),SUM(r.win) FROM tasks t LEFT JOIN results r "
                          "ON t.task=r.task AND r.seed<t.frontier GROUP BY t.task").fetchall()
    if any(n != 100 for _, n, _ in rows):
        raise RuntimeError("Incomplete seed coverage")
    wins = sum(w for _, _, w in rows)
    summary = dict(episodes=100*len(tasks), successes=wins, by_task={t:w for t, _, w in rows})
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
