"""Distribute disjoint candidate seed ranges; use RoboTwin's pinned episode loop."""
import gc
import json
import os
import sys
import sqlite3
from pathlib import Path
root = Path.cwd()
sys.path.insert(0,str(root/'script'))
import eval_policy as native
from test_render import Sapien_TEST
import native_6e75b8b as policy

class RangeFinished(BaseException):
    pass

def atomic(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value))
    tmp.replace(path)

def run_job(job, destination, args):
    episodes=[]
    old_loop=native.eval_policy
    old_factory=native.class_decorator
    def factory(task):
        env=old_factory(task)
        setup=env.setup_demo
        render=env._update_render
        obs=env.get_obs
        env._reading=False
        def update():
            if env._reading or env.crazy_random_light:
                render()
        def observe():
            env._reading=True
            try: return obs()
            finally: env._reading=False
        setup_calls = {}
        def start(**kwargs):
            seed=int(kwargs['seed'])
            if seed>=job['end']:
                raise RangeFinished()
            setup_calls[seed] = setup_calls.get(seed, 0) + 1
            if setup_calls[seed] == 1:
                return setup(**kwargs)
            try:
                return setup(**kwargs)
            except native.UnStableError as exc:
                print(f"SKIP_UNSTABLE_EVAL_SETUP seed={seed}: {exc}", flush=True)
                env.close_env()
                job['skip_reason']='unstable_eval_setup'
                raise RangeFinished()
        env.setup_demo=start
        env.get_obs=observe
        env._update_render=update
        return env
    def loop(task,env,config,model,st_seed,**kw):
        # All per-task selections use the same 100-trial instruction population as the serial run.
        config['eval_video_log']=False
        config.pop('eval_video_save_dir',None)
        old_eval=policy.eval
        def rollout(obj,client,observation):
            import torch
            seed=int(torch.initial_seed())
            old_eval(obj,client,observation)
            if obj.eval_success or obj.take_action_cnt>=obj.step_lim:
                episodes.append(dict(seed=seed,success=bool(obj.eval_success),steps=int(obj.take_action_cnt),instruction=obj.get_instruction()))
        policy.eval=rollout
        try: return old_loop(task,env,config,model,job['start'],**kw)
        finally: policy.eval=old_eval
    native.class_decorator=factory;native.eval_policy=loop
    args=dict(args,task_name=job['task'],task_config=args['task_config'])
    try:
        native.main(args)
        raise RuntimeError('Range did not terminate at the configured candidate boundary')
    except RangeFinished:
        atomic(destination,dict(job=job,episodes=episodes))
    finally:
        native.eval_policy=old_loop; native.class_decorator=old_factory
        gc.collect()

def main():
    args = native.parse_args_and_config()
    Sapien_TEST()
    model = policy.get_model(args)
    policy.get_model = lambda config: model
    database = Path(os.environ["NOE_SEED_DATABASE"])
    results = database.parent / "episodes"
    try:
        with sqlite3.connect(database, timeout=60) as db:
            while True:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT task,next_seed FROM tasks WHERE finished=0 "
                                 "ORDER BY next_seed,task LIMIT 1").fetchone()
                if row is None:
                    db.commit()
                    break
                task, seed = row
                db.execute("UPDATE tasks SET next_seed=next_seed+1 WHERE task=?", (task,))
                db.commit()
                job = dict(task=task, start=seed, end=seed+1)
                path = results / f"{task}_{seed}.json"
                run_job(job, path, args)
                episodes = json.loads(path.read_text())["episodes"]
                outcome = int(episodes[0]["success"]) if episodes else None
                if episodes and (len(episodes) != 1 or episodes[0]["seed"] != seed):
                    raise RuntimeError(f"Invalid seed receipt: {path}")
                db.execute("BEGIN IMMEDIATE")
                db.execute("INSERT INTO results VALUES (?,?,?)", (task, seed, outcome))
                frontier, count = db.execute("SELECT frontier,valid FROM tasks WHERE task=?",
                                             (task,)).fetchone()
                for current, value in db.execute("SELECT seed,win FROM results WHERE task=? "
                                                 "AND seed>=? ORDER BY seed", (task, frontier)):
                    if count == 100 or current != frontier:
                        break
                    frontier += 1
                    count += int(value is not None)
                db.execute("UPDATE tasks SET frontier=?,valid=?,finished=? WHERE task=?",
                           (frontier, count, int(count == 100), task))
                db.commit()
    finally:
        model.close()


if __name__ == "__main__":
    main()
