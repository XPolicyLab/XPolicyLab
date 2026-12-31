import inspect
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))

from robo import motion  # noqa: E402

ARMS = ("left", "right")
STEP_S = 0.04
MAX_JOINT_STEP = motion.MAX_JOINT_STEP
GRIPPER_STEPS = 10
GRIPPER_MIN_STEPS = 3
GRIPPER_STILL = 0.004
GRIPPER_TAIL = 2
WAIT_S = 20.0
SETTLE_STEPS = 2
MAX_EXTRA_SETTLE = 8
JOINT_SETTLE_TOL = 0.01
MOVE_POS_TOL = 0.01
MOVE_ROT_TOL = math.radians(5)
SAM3_WEIGHTS = str(REPO / "checkpoints" / "sam3")
CAMERA_NAMES = {"cam_head": "head", "cam_left_wrist": "left", "cam_right_wrist": "right"}


class RoboError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def compact(x):
    if isinstance(x, dict):
        return {str(k): compact(v) for k, v in x.items() if not (isinstance(v, np.ndarray) and v.size > 64)}
    if isinstance(x, (list, tuple)):
        return [compact(v) for v in x]
    if isinstance(x, np.ndarray):
        return compact(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if x is None or isinstance(x, (str, int, bool)):
        return x
    return str(x)


def executor_kind(cfg):
    return cfg.get("executor", "api")


def git_version():
    try:
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return None


def overlay_digest():
    path = os.environ.get("HPP_OVERLAY")
    if not path:
        return None
    try:
        return json.loads((Path(path) / "OVERLAY.json").read_text()).get("digest")
    except (OSError, ValueError):
        return "unreadable"


def read_summary(ep):
    try:
        return json.loads((ep.dir / "agent" / "summary.json").read_text())
    except (OSError, ValueError):
        return {}


class Episode:

    def __init__(self, cfg, info, url, version):
        task = info.get("task_name") or cfg.get("task_name") or "unknown"
        batch = os.environ.get("HPP_BATCH", "adhoc")
        root = Path(os.environ.get("HPP_RUNS") or cfg.get("runs_dir") or REPO.parents[1] / "runs" / REPO.name)
        base = root / batch / task / f"{datetime.now():%Y%m%d-%H%M%S}"
        for suffix in range(10000):
            self.dir = Path(f"{base}-{suffix}") if suffix else base
            try:
                self.dir.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError(f"no free episode directory at {base}")
        (self.dir / "obs").mkdir()
        (self.dir / "agent").mkdir()
        self.step = 0
        self.step_lim = int(info.get("step_lim") or 0)
        self.obs = None
        self.home_joints = None
        self.grip = None
        self.pending = None
        self.call_lock = threading.RLock()
        self.event_lock = threading.Lock()
        self.done = False
        self.ended = False
        self.active_call = None
        self.subgoal = None
        self.n_obs = 0
        self.events = open(self.dir / "events.jsonl", "a")
        self.meta = {"task": task, "instruction": None, "detailed_instruction": None, "batch": batch,
                     "repo_version": version, "overlay": overlay_digest(), "executor": executor_kind(cfg),
                     "started": datetime.now().isoformat(timespec="seconds"), "step_lim": self.step_lim}
        self.write_meta()

    def write_meta(self):
        (self.dir / "meta.json").write_text(json.dumps(jsonable(self.meta), indent=1))

    def event(self, record):
        with self.event_lock:
            if self.events.closed:
                return
            record = {"t": round(time.time(), 3), **record}
            self.events.write(json.dumps(jsonable(record), default=str) + "\n")
            self.events.flush()

    def error(self, text):
        with open(self.dir / "errors.log", "a") as f:
            f.write(f"[server {datetime.now():%H:%M:%S}] {text}\n")

    def close(self, result):
        self.ended = True
        self.meta.update(result or {})
        if self.active_call is not None:
            call = dict(self.active_call)
            call.update({"kind": "call", "interrupted": True, "ok": True, "step_after": self.step,
                         "result": {"interrupted": True, "episode_ended": True}})
            self.event(call)
        self.meta["ended"] = datetime.now().isoformat(timespec="seconds")
        self.write_meta()
        with self.event_lock:
            self.events.close()


class RoboService:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cond = threading.Condition()
        self.version = git_version()
        self.ep = None
        self.executor = None
        self.lock = threading.Lock()
        self.planner = None
        self.seg = None
        if cfg.get("sam3_preload"):
            threading.Thread(target=self.preload, daemon=True).start()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


    def reset(self):
        self.end_episode({"status": "reset"})

    def begin_episode(self, info):
        self.end_episode({"status": "replaced"})
        with self.cond:
            self.ep = Episode(self.cfg, info, self.url, self.version)
        return {"run_dir": str(self.ep.dir)}

    def on_obs(self, obs):
        with self.cond:
            ep = self.ep
            if ep is None or ep.ended:
                return
            first = ep.obs is None
            if first:
                ep.home_joints = {a: np.asarray(obs["state"][f"{a}_arm_joint_state"], np.float32).copy() for a in ARMS}
                ep.grip = {a: gripper_value(obs["state"], a) for a in ARMS}
            ep.obs = obs
            ep.step = int(obs.get("hpp_step", ep.step))
            ep.step_lim = int(obs.get("hpp_step_lim", ep.step_lim))
            meta_changed = False
            if ep.meta["instruction"] is None and obs.get("instruction") is not None:
                ep.meta["instruction"] = obs["instruction"]
                meta_changed = True
            extra = obs.get("extra_info")
            detailed = extra.get("detailed_instruction") if isinstance(extra, dict) else None
            if ep.meta.get("detailed_instruction") is None and isinstance(detailed, str) and detailed.strip():
                ep.meta["detailed_instruction"] = detailed
                meta_changed = True
            if meta_changed:
                ep.write_meta()
            self.cond.notify_all()
        if first:
            self.start_executor(ep)

    def next_actions(self):
        deadline = time.monotonic() + WAIT_S
        with self.cond:
            while True:
                ep = self.ep
                if ep is not None and not ep.ended:
                    if ep.pending is not None:
                        chunk, ep.pending = ep.pending, None
                        return chunk
                    if ep.done:
                        return {"done": True}
                left = deadline - time.monotonic()
                if left <= 0:
                    return {"wait": True}
                self.cond.wait(left)

    def end_episode(self, result):
        with self.cond:
            ep = self.ep
            closing = ep is not None and not ep.ended
            if closing:
                if result and result.get("steps") is not None:
                    ep.step = max(ep.step, int(result["steps"]))
                summary = read_summary(ep)
                reason = summary.get("end_reason")
                if ep.done:
                    reason = reason or "done"
                elif result and result.get("status") in ("reset", "replaced"):
                    reason = result["status"]
                elif result and result.get("status") == "completed":
                    reason = "ended_by_env"
                elif self.executor is not None and self.executor.poll() is not None:
                    reason = reason or "executor_exit"
                ep.close({**(result or {}), "end_reason": reason or "ended_by_env"})
                self.cond.notify_all()
        self.stop_executor()
        summary = ep.dir / "agent" / "summary.json" if closing else None
        if summary is not None and summary.exists():
            try:
                ep.meta["agent"] = json.loads(summary.read_text())
                ep.write_meta()
            except (OSError, ValueError):
                ep.error(traceback.format_exc())


    def start_executor(self, ep):
        kind = executor_kind(self.cfg)
        if kind == "none":
            return
        agent_dir = ep.dir / "agent"
        work = agent_dir / "work"
        work.mkdir(exist_ok=True)
        env = {k: v for k, v in os.environ.items() if "KEY" not in k.upper() and "TOKEN" not in k.upper()}
        env.update({"PYTHONPATH": str(REPO), "ROBO_URL": self.url, "ROBO_SESSION": str(agent_dir / "session.sock"),
                    "HPP_RUN_DIR": str(ep.dir), "TMPDIR": str(work)})
        if kind == "test":
            cmd, cwd = [sys.executable, "-m", "robo.testdrive"], REPO
        elif kind == "api":
            cfg = self.cfg
            config = {"task": ep.meta["task"], "instruction": ep.meta["instruction"],
                      "detailed_instruction": ep.meta.get("detailed_instruction"), "run_dir": str(ep.dir),
                      "work_dir": str(work), "session": env["ROBO_SESSION"], "robo_url": self.url,
                      "api": os.environ.get("HPP_API") or cfg.get("executor_api") or "anthropic",
                      "model": os.environ.get("HPP_MODEL") or cfg.get("executor_model"),
                      "base_url": os.environ.get("HPP_API_BASE_URL") or cfg.get("executor_base_url"),
                      "key_file": os.environ.get("HPP_API_KEY_FILE") or cfg.get("key_file"),
                      "proxy": os.environ.get("HPP_API_PROXY") or cfg.get("executor_proxy"),
                      "max_turns": int(os.environ.get("HPP_MAX_TURNS") or cfg.get("max_turns", 100)), "max_wall_s": float(cfg.get("max_wall_s", 3600)),
                      "max_cost_usd": float(cfg.get("max_cost_usd", 2.0)),
                      "max_text_replies": int(cfg.get("max_text_replies", 20)),
                      "tool_timeout_s": float(cfg.get("tool_timeout_s", 900)),
                      "cache": bool(cfg.get("executor_cache", False)),
                      "reasoning_effort": os.environ.get("HPP_EFFORT") or cfg.get("executor_reasoning_effort")}
            (agent_dir / "config.json").write_text(json.dumps(config, indent=1))
            ep.meta["model"] = config["model"]
            ep.meta["reasoning_effort"] = config["reasoning_effort"]
            ep.write_meta()
            cmd, cwd = [sys.executable, "-m", "robo.agent", str(agent_dir / "config.json")], work
        else:
            ep.error(f"unknown executor {kind!r}")
            return
        log = open(agent_dir / "executor.log", "a")
        try:
            self.executor = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            log.close()

    def stop_executor(self):
        proc, self.executor = self.executor, None
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


    def curobo(self, ep):
        with self.lock:
            if self.planner is None:
                self.planner = False
                if self.cfg.get("curobo", True):
                    try:
                        from robo.ik_curobo import CuroboIK
                        root = self.cfg.get("robodojo_root")
                        self.planner = CuroboIK(robodojo=root) if root else CuroboIK()
                    except Exception:
                        ep.error("cuRobo unavailable, moves plan with numpy only:\n" + traceback.format_exc())
            return self.planner or None

    def preload(self):
        try:
            seg = self.segmenter()
            with seg.lock:
                seg.load()
        except Exception:
            traceback.print_exc()

    def segmenter(self):
        with self.lock:
            if self.seg is None:
                from robo.segment import Segmenter
                self.seg = Segmenter(self.cfg.get("sam3_weights") or SAM3_WEIGHTS)
            return self.seg


    def call(self, fn, args, kwargs, exec_number=None):
        ep = self.ep
        if ep is None:
            return {"ok": False, "fn": fn, "error": {"code": "no_episode", "message": "no episode is running"}}
        with ep.call_lock:
            return self._call_locked(ep, fn, args, kwargs, exec_number)

    def _call_locked(self, ep, fn, args, kwargs, exec_number=None):
        prim = PRIMITIVES.get(fn)
        before = ep.step
        ep.active_call = {"fn": fn, "args": args, "kwargs": kwargs, "exec": exec_number,
                          "step_before": before, "subgoal": ep.subgoal}
        result, error = None, None
        if prim is None:
            error = {"code": "unknown_function", "message": f"robo has no function {fn!r}; available: {sorted(PRIMITIVES)}"}
        else:
            try:
                inspect.signature(prim).bind(self, ep, *args, **kwargs)
            except TypeError as exc:
                error = {"code": "bad_arguments", "message": f"{fn}{inspect.signature(prim)}: {exc}".replace("(service, ep, ", "(")}
            if error is None:
                try:
                    result = prim(self, ep, *args, **kwargs)
                except RoboError as exc:
                    error = {"code": exc.code, "message": str(exc)}
                except Exception:
                    ep.error(traceback.format_exc())
                    error = {"code": "internal", "message": "internal error; see errors.log"}
        reply = {"ok": error is None, "fn": fn, "result": result, "error": error, **self.steps(ep)}
        ep.event({"kind": "call", "fn": fn, "args": args, "kwargs": kwargs, "ok": reply["ok"], "error": error,
                  "result": result, "step_before": before, "step_after": ep.step, "subgoal": ep.subgoal,
                  "exec": exec_number})
        ep.active_call = None
        return jsonable(reply)

    def steps(self, ep):
        with self.cond:
            left = max(ep.step_lim - ep.step, 0)
            return {"steps_used": ep.step, "steps_left": left, "sim_s_left": round(left * STEP_S, 2),
                    "done": ep.done, "ended": ep.ended}

    def log_exec(self, record):
        ep = self.ep
        if ep is not None and not ep.ended:
            with ep.call_lock:
                ep.event({"kind": "exec", **record, "subgoal": ep.subgoal})

    def execute(self, ep, actions, wanted=None):
        with self.cond:
            if ep.ended:
                raise RoboError("episode_ended", "the episode has ended")
            if ep.done:
                raise RoboError("done", "done() was already called")
            room = ep.step_lim - ep.step
            if room <= 0:
                raise RoboError("no_steps_left", "the step limit is reached")
            wanted = len(actions) if wanted is None else wanted
            actions = actions[:room]
            start = ep.step
            target = start + len(actions)
            ep.pending = actions
            self.cond.notify_all()
            while ep.step < target and not ep.ended:
                self.cond.wait(1.0)
            ran = min(max(ep.step - start, 0), len(actions))
            ended = ep.ended
        return {"steps": ran, "truncated": len(actions) < wanted,
                "interrupted": ended and ran < len(actions), "episode_ended": ended}


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/call":
                reply = service.call(body.get("fn"), body.get("args") or [], body.get("kwargs") or {}, body.get("exec"))
            elif self.path == "/peek":
                reply = service.steps(service.ep) if service.ep else {}
            elif self.path == "/log":
                service.log_exec(body)
                reply = {"ok": True}
            else:
                self.send_error(404)
                return
            data = json.dumps(reply, default=str).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    return Handler


def current(ep):
    if ep.obs is None:
        raise RoboError("no_observation", "no observation has arrived yet")
    return ep.obs["state"]


GRIPPER_LEAD = 0.2


def gripper_value(state, arm):
    return float(np.asarray(state[f"{arm}_ee_joint_state"]).reshape(-1)[0])


def gripper_real(ep, state, arm):
    g = gripper_value(state, arm)
    cmd = None if ep.grip is None else ep.grip.get(arm)
    if cmd is None or abs(g - cmd) < 1e-3:
        return g
    return float(np.clip(g + GRIPPER_LEAD if g > cmd else g - GRIPPER_LEAD, 0.0, 1.0))


def joints(state, arm):
    return np.asarray(state[f"{arm}_arm_joint_state"], float).reshape(-1)


def finger(ep, state, arm):
    return motion.finger_from_command(gripper_real(ep, state, arm))


def hold_action(ep):
    s = current(ep)
    action = {}
    for arm in ARMS:
        action[f"{arm}_arm_joint_state"] = np.asarray(s[f"{arm}_arm_joint_state"], np.float32).copy()
        value = gripper_value(s, arm) if ep.grip is None else ep.grip[arm]
        action[f"{arm}_ee_joint_state"] = np.array([value], np.float32)
    return action


def arm_state(ep):
    s = current(ep)
    out = {}
    for arm in ARMS:
        q, g = joints(s, arm), gripper_real(ep, s, arm)
        out[arm] = {"tcp": motion.tcp_state(arm, q), "gripper": round(g, 3),
                    "gripper_target": round(gripper_value(s, arm), 3),
                    "gripper_cmd": None if ep.grip is None else round(ep.grip[arm], 3),
                    "gap": round(2 * motion.finger_from_command(g), 4), "joints": np.round(q, 4),
                    "ee_pose": np.round(np.asarray(s.get(f"{arm}_ee_pose"), float), 4)}
    return out


def tcp_age(ep):
    observed = int(ep.obs.get("hpp_step", ep.step)) if ep.obs is not None else ep.step
    return {"tcp_stale": bool(ep.ended and observed < ep.step), "tcp_observed_step": observed}


def steps_room(ep):
    if ep.ended:
        raise RoboError("episode_ended", "the episode has ended")
    if ep.done:
        raise RoboError("done", "done() was already called")
    room = ep.step_lim - ep.step
    if room <= 0:
        raise RoboError("no_steps_left", "the step limit is reached")
    return room


def joint_path(ep, goals, gripper=None, limit=None):
    start = hold_action(ep)
    if gripper:
        for arm, value in gripper.items():
            start[f"{arm}_ee_joint_state"] = np.array([value], np.float32)
    span = max(float(np.abs(goals[a] - start[f"{a}_arm_joint_state"]).max()) for a in goals) if goals else 0.0
    total = max(1.0, span / MAX_JOINT_STEP)
    marks = motion.step_marks(total, motion.cruise_factor(1.0))
    n = len(marks)
    path = []
    for s in marks[:n if limit is None else limit]:
        action = {k: v.copy() for k, v in start.items()}
        for arm, goal in goals.items():
            key = f"{arm}_arm_joint_state"
            action[key] = start[key] + (goal - start[key]) * min(1.0, float(s) / total)
        path.append(action)
    return path, n


def settle_steps(service):
    return max(int(service.cfg.get("settle_steps", SETTLE_STEPS) or 0), 0)


def run_paths(service, ep, paths):
    hold = hold_action(ep)
    n = max(len(p) for p in paths.values())
    settle = settle_steps(service)
    count = min(n + settle, steps_room(ep))
    actions = []
    for i in range(min(n, count)):
        action = {k: v.copy() for k, v in hold.items()}
        for arm, path in paths.items():
            action[f"{arm}_arm_joint_state"] = np.asarray(path[min(i, len(path) - 1)], np.float32)
        actions.append(action)
    actions += [{k: v.copy() for k, v in actions[-1].items()} for _ in range(count - len(actions))]
    out = service.execute(ep, actions, wanted=n + settle)
    settled = max(0, out["steps"] - n)
    extra = 0
    while (extra < MAX_EXTRA_SETTLE and not (out["truncated"] or out["interrupted"] or ep.ended)
           and ep.step < ep.step_lim):
        lag = max(float(np.abs(joints(current(ep), arm) - actions[-1][f"{arm}_arm_joint_state"]).max())
                  for arm in paths)
        if not math.isfinite(lag) or lag <= JOINT_SETTLE_TOL:
            break
        batch = min(2, MAX_EXTRA_SETTLE - extra, ep.step_lim - ep.step)
        more = service.execute(ep, [{k: v.copy() for k, v in actions[-1].items()} for _ in range(batch)])
        out["steps"] += more["steps"]
        for key in ("truncated", "interrupted", "episode_ended"):
            out[key] |= more[key]
        extra += more["steps"]
        settled += more["steps"]
        if more["steps"] < batch or ep.ended:
            break
        new_lag = max(float(np.abs(joints(current(ep), arm) - actions[-1][f"{arm}_arm_joint_state"]).max())
                      for arm in paths)
        if new_lag >= lag - 0.001:
            break
    return {"steps_planned": n, "settle": settled, **out}


def move_errors(ep, targets):
    errors = {}
    for arm, target in targets.items():
        T = motion.kin.tcp_pose(arm, joints(current(ep), arm))
        pos = np.asarray(target["xyz"], float)
        R = motion.rpy_matrix(target["rpy"]) @ motion.R_NEUTRAL
        errors[arm] = (float(np.linalg.norm(T[:3, 3] - pos) * 1000),
                       float(np.degrees(np.linalg.norm(motion.kin.rotvec(R @ T[:3, :3].T)))))
    return errors


def off_target(ep, targets, out):
    if out.get("truncated") or out.get("interrupted") or tcp_age(ep)["tcp_stale"]:
        return {}
    off = {}
    for arm, (mm, deg) in move_errors(ep, targets).items():
        if not (math.isfinite(mm) and math.isfinite(deg)) or mm > MOVE_POS_TOL * 1000 or deg > math.degrees(MOVE_ROT_TOL):
            off[arm] = {"mm": round(mm, 1), "deg": round(deg, 1)}
    return off


def check_arm(arm):
    if arm not in ARMS:
        raise RoboError("bad_arguments", f"arm must be 'left' or 'right', not {arm!r}")


def check_speed(speed):
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        speed = float("nan")
    if not 0.05 <= speed <= 5.0:
        raise RoboError("bad_arguments", "speed must be a number from 0.05 to 5")
    return speed


def check_target(arm, target):
    if target is not None and (not isinstance(target, dict) or set(target) - {"xyz", "rpy", "relative", "path"}
                               or target.get("path", "auto") not in ("auto", "line")):
        raise RoboError("bad_arguments", f"{arm} must be None or a dict with keys xyz, rpy, relative, path "
                        f"('auto' or 'line'), not {target!r}")
    return target


def uv_pair(uv, name):
    try:
        u, v = (float(c) for c in uv)
    except (TypeError, ValueError):
        raise RoboError("bad_arguments", f"{name} must be a pixel (u, v): column, row, not {uv!r}")
    return u, v


def snapshot(ep):
    current(ep)
    obs = ep.obs
    return {CAMERA_NAMES.get(cam, cam): np.asarray(f["color"], np.uint8) for cam, f in obs["vision"].items()}, obs["state"]


def p_obs(service, ep):
    current(ep)
    ep.n_obs += 1
    images = {}
    for cam, frame in ep.obs["vision"].items():
        name = CAMERA_NAMES.get(cam, cam)
        path = ep.dir / "obs" / f"{ep.n_obs:04d}_{name}.png"
        Image.fromarray(np.asarray(frame["color"], np.uint8)).save(path)
        images[name] = str(path)
    return {"images": images, "arms": arm_state(ep)}


def p_status(service, ep):
    return {"arms": arm_state(ep)}


def p_subgoal(service, ep, id, note=""):
    ep.subgoal = str(id)
    return {"subgoal": ep.subgoal}


def p_check(service, ep, item, passed, note=""):
    return {"item": str(item), "passed": bool(passed)}


def p_done(service, ep, note=""):
    with service.cond:
        ep.done = True
        service.cond.notify_all()
    return {"done": True}


def p_home(service, ep, open_grippers=True):
    if not isinstance(open_grippers, bool):
        raise RoboError("bad_arguments", "open_grippers must be a boolean")
    if ep.home_joints is None:
        raise RoboError("no_observation", "start pose not recorded yet")
    grip = {a: 1.0 for a in ARMS} if open_grippers else None
    path, wanted = joint_path(ep, dict(ep.home_joints), grip, steps_room(ep))
    ep.grip.update(grip or {})
    return service.execute(ep, path, wanted=wanted)


def p_wait(service, ep, steps):
    try:
        number = float(steps)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if isinstance(steps, (str, bytes, bool)) or not math.isfinite(number) or not number.is_integer() or not 1 <= number <= 1_000_000:
        raise RoboError("bad_arguments", "steps must be a finite integer from 1 to 1000000")
    wanted = int(number)
    return service.execute(ep, [hold_action(ep) for _ in range(min(wanted, steps_room(ep)))], wanted=wanted)


def p_gripper(service, ep, arm, value):
    if arm != "both":
        check_arm(arm)
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise RoboError("bad_arguments", "gripper value must be finite")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise RoboError("bad_arguments", "gripper value must be finite and between 0 and 1")
    count = min(GRIPPER_STEPS, steps_room(ep))
    action = hold_action(ep)
    arms = ARMS if arm == "both" else (arm,)
    for a in arms:
        ep.grip[a] = value
        action[f"{a}_ee_joint_state"] = np.array([value], np.float32)
    out = {"steps": 0, "truncated": False, "interrupted": False, "episode_ended": False}
    prev, reached, still = None, {}, False
    while out["steps"] < count and not still:
        more = service.execute(ep, [{k: v.copy() for k, v in action.items()}])
        out["steps"] += more["steps"]
        for key in ("interrupted", "episode_ended"):
            out[key] |= more[key]
        if more["steps"] < 1 or ep.ended:
            return out
        cur = {a: gripper_value(current(ep), a) for a in arms}
        for a in arms:
            if a not in reached and abs(cur[a] - value) < 1e-3:
                reached[a] = out["steps"]
        still = out["steps"] >= GRIPPER_MIN_STEPS and all(
            out["steps"] - reached[a] >= GRIPPER_TAIL if a in reached
            else prev is not None and abs(cur[a] - prev[a]) < GRIPPER_STILL for a in arms)
        prev = cur
    out["truncated"] = not still and count < GRIPPER_STEPS
    return out


def p_move_joints(service, ep, arm, joints):
    check_arm(arm)
    try:
        goal = np.asarray(joints, np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        raise RoboError("bad_arguments", "joints must be six finite angles in radians")
    if goal.shape != (6,):
        raise RoboError("bad_arguments", "joints must be six angles in radians")
    limits = motion.kin.LIMITS
    if not np.isfinite(goal).all() or np.any(goal < limits[:, 0]) or np.any(goal > limits[:, 1]):
        raise RoboError("bad_arguments", "joints must be finite and within the joint limits")
    path, wanted = joint_path(ep, {arm: goal.astype(np.float32)}, limit=steps_room(ep))
    return service.execute(ep, path, wanted=wanted)


def p_move(service, ep, arm, xyz=None, rpy=None, relative=False, speed=1.0, path="auto", dry_run=False,
           steady=False):
    check_arm(arm)
    if path not in ("auto", "line"):
        raise RoboError("bad_arguments", "path must be 'auto' or 'line'")
    if not isinstance(dry_run, bool):
        raise RoboError("bad_arguments", "dry_run must be a boolean")
    if not isinstance(steady, bool):
        raise RoboError("bad_arguments", "steady must be a boolean")
    speed = check_speed(speed)
    s = current(ep)
    o = motion.other_arm(arm)
    q, q_o, f, f_o = joints(s, arm), joints(s, o), finger(ep, s, arm), finger(ep, s, o)
    relative = bool(relative)
    plan = motion.plan_move(arm, q, xyz, rpy, relative, finger=f, q_other=q_o, finger_other=f_o, speed=speed,
                            line_only=path == "line", steady=steady)
    if (not plan["ok"] and plan["error"]["code"] == "collision" and path != "line"
            and motion.goal_clear(arm, q, xyz, rpy, relative, finger=f, q_other=q_o, finger_other=f_o)):
        planner = service.curobo(ep)
        if planner is not None:
            around = motion.plan_curobo(arm, q, planner, xyz, rpy, relative, f, q_o, f_o, speed=speed, steady=steady)
            if around["ok"]:
                plan = around
            else:
                plan["error"]["message"] += "; no path around the obstacle was found either"
    if not plan["ok"]:
        message = plan["error"]["message"]
        if plan["error"]["code"] == "unreachable":
            instead = motion.reachable_instead(arm, q, xyz, rpy, relative, finger=f, q_other=q_o, finger_other=f_o)
            message += ("; reachable instead (absolute targets): "
                        + ("; ".join(i["what"] for i in instead) if instead else "nothing close"))
        raise RoboError(plan["error"]["code"], message)
    xyz = (plan.get("target") or {}).get("xyz")
    offset = None if xyz is None else round(motion.path_offset(arm, q, plan["path"], xyz), 3)
    if dry_run:
        return {"dry_run": True, "mode": plan["mode"], "target": plan["target"], "max_offset_m": offset,
                "steps": len(plan["path"]) + settle_steps(service),
                "arm_gap_m": round(motion.arm_gap(arm, q, plan["path"], f, (o, q_o, f_o)), 3)}
    out = run_paths(service, ep, {arm: plan["path"]})
    off = off_target(ep, {arm: plan["target"]}, out) if plan["target"].get("xyz") is not None else {}
    return {"mode": plan["mode"], "target": plan["target"], "tcp": motion.tcp_state(arm, joints(current(ep), arm)),
            "max_offset_m": offset, "off_target": off.get(arm), **tcp_age(ep), **out}


def p_move_both(service, ep, left=None, right=None, speed=1.0, dry_run=False, steady=False):
    speed = check_speed(speed)
    if not isinstance(steady, bool):
        raise RoboError("bad_arguments", "steady must be a boolean")
    if not isinstance(dry_run, bool):
        raise RoboError("bad_arguments", "dry_run must be a boolean")
    targets = {a: t for a, t in (("left", check_target("left", left)), ("right", check_target("right", right)))
               if t is not None}
    if not targets:
        raise RoboError("bad_arguments", "give a target for left, right or both")
    if len(targets) == 1:
        (arm, t), = targets.items()
        r = p_move(service, ep, arm, t.get("xyz"), t.get("rpy"), t.get("relative", False), speed, t.get("path", "auto"),
                   dry_run, steady)
        o = motion.other_arm(arm)
        if dry_run:
            return {"dry_run": True, "steps": r["steps"],
                    arm: {k: r[k] for k in ("mode", "target", "max_offset_m")},
                    o: {"mode": "hold", "target": None, "max_offset_m": 0.0}}
        arms = {arm: {k: r.pop(k) for k in ("mode", "target", "tcp", "max_offset_m", "off_target")},
                o: {"mode": "hold", "target": None, "tcp": motion.tcp_state(o, joints(current(ep), o)), "max_offset_m": 0.0,
                    "off_target": None}}
        return {a: arms[a] for a in ARMS} | r
    s = current(ep)
    plan = motion.plan_move_both({a: joints(s, a) for a in ARMS}, targets, finger={a: finger(ep, s, a) for a in ARMS},
                                 speed=speed, steady=steady)
    if not plan["ok"]:
        e = plan["error"]
        hint = "; move the arms one at a time" if e["code"] == "collision" and "one at a time" not in e["message"] else ""
        raise RoboError(e["code"], e["message"] + hint)
    offsets = {a: round(motion.path_offset(a, joints(s, a), plan["paths"][a], plan["targets"][a]["xyz"]), 3)
               for a in ARMS}
    if dry_run:
        return {"dry_run": True, "steps": plan["steps"] + settle_steps(service)} | {
            a: {"mode": plan["modes"][a], "target": plan["targets"][a], "max_offset_m": offsets[a]} for a in ARMS}
    out = run_paths(service, ep, plan["paths"])
    off = off_target(ep, {a: plan["targets"][a] for a in targets}, out)
    s = current(ep)
    return {a: {"mode": plan["modes"][a], "target": plan["targets"][a], "tcp": motion.tcp_state(a, joints(s, a)),
                "max_offset_m": offsets[a], "off_target": off.get(a)} for a in ARMS} | tcp_age(ep) | out


def p_locate(service, ep, text, hint=None, height=None):
    if hint is not None:
        hint = uv_pair(hint, "hint")
    if height is not None:
        try:
            height = float(height)
        except (TypeError, ValueError):
            raise RoboError("bad_arguments", f"height must be a number in metres, not {height!r}")
    from robo import locate
    images, state = snapshot(ep)
    ep.n_obs += 1
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-")[:40] or "object"
    result = compact(locate.locate(images, state, str(text), hint=hint, segmenter=service.segmenter(), height=height,
                                   overlay_path=ep.dir / "obs" / f"{ep.n_obs:04d}_locate_{slug}.png"))
    ep.last_locate = result
    return result


def p_point_at(service, ep, camera, u, v, z=None):
    if camera not in CAMERA_NAMES.values():
        raise RoboError("bad_arguments", f"camera must be 'head', 'left' or 'right', not {camera!r}")
    uv = uv_pair((u, v), "u, v")
    try:
        z = None if z is None else float(z)
    except (TypeError, ValueError):
        z = float("nan")
    if z is not None and not math.isfinite(z):
        raise RoboError("bad_arguments", "z must be a height in metres")
    from robo import locate
    images, state = snapshot(ep)
    r = compact(locate.point_at(images, state, camera, uv, z=z))
    if z is not None and (r.get("xyz") is None or None in r["xyz"]):
        raise RoboError("bad_arguments", f"the ray through pixel {uv} of the {camera} camera does not meet the "
                        f"plane z={z}")
    return r


def p_table_plane(service, ep):
    from robo import locate
    images, state = snapshot(ep)
    return compact(locate.table_plane(images, state))


def world_point(x, name, sizes=(2, 3)):
    try:
        pt = [float(c) for c in x]
    except (TypeError, ValueError):
        pt = []
    if len(pt) not in sizes:
        raise RoboError("bad_arguments", f"{name} must be a point [x, y] or [x, y, z] in metres, not {x!r}")
    return pt


def p_look_at(service, ep, point=None, arm=None, segment=None):
    if arm is not None:
        check_arm(arm)
    if point is None:
        last = getattr(ep, "last_locate", None) or {}
        point = last.get("approx_xy") or last.get("center_xyz")
        segment = segment if segment is not None else last.get("approx_xy_range")
        if point is None:
            raise RoboError("bad_arguments", "give a point: no earlier locate result to look at")
    point = world_point(point, "point")
    if segment is not None:
        if not isinstance(segment, (list, tuple)) or len(segment) != 2:
            raise RoboError("bad_arguments", f"segment must be two points, not {segment!r}")
        segment = [world_point(q, "segment point") for q in segment]
    from robo import look
    view = look.best_view(current(ep), point, arm, segment=segment)
    if view is None:
        raise RoboError("unreachable", "no reachable wrist camera view of that point; try the other arm or a point nearer the robot")
    out = run_paths(service, ep, {view["arm"]: view["path"]})
    keep = ("arm", "xyz", "rpy", "uv", "distance", "angle_to_head_deg")
    return compact({k: view[k] for k in keep} | {"tcp": motion.tcp_state(view["arm"], joints(current(ep), view["arm"]))}
                   | tcp_age(ep) | out)


ALIGN_ITERATIONS = 8


def p_align(service, ep, arm, target, mode="grasp_point", z=None, near=None, hint=None, above=0.0, tol_mm=2.0):
    check_arm(arm)
    if not isinstance(target, str):
        target = world_point(target, "target", (3,))
    if mode not in ("grasp_point", "over_point"):
        raise RoboError("bad_arguments", f"mode must be 'grasp_point' or 'over_point', not {mode!r}")
    try:
        z = None if z is None else float(z)
        above, tol = float(above), float(tol_mm) / 1000
    except (TypeError, ValueError):
        raise RoboError("bad_arguments", "z, above and tol_mm must be numbers")
    near = None if near is None else world_point(near, "near", (3,))
    hint = None if hint is None else uv_pair(hint, "hint")
    from robo import align
    prev, history, steps = None, [], 0
    for i in range(ALIGN_ITERATIONS):
        images, state = snapshot(ep)
        m = align.measure(images, state, arm, target, segmenter=service.segmenter(), mode=mode, z=z, near=near,
                          hint=hint if i == 0 else None, prev=prev, above=above)
        nxt = align.next_step(m, tol=tol)
        history.append(None if nxt["error_m"] is None else round(nxt["error_m"] * 1000, 2))
        summary = {"iterations": i + 1, "error_mm": history, "steps": steps,
                   "measurement": compact({k: m.get(k) for k in ("target_xyz", "goal_xyz", "tcp_xyz", "dyaw_deg",
                                                                   "depth", "quality")}) if m.get("ok") else None}
        if nxt["done"]:
            return {"ok": True, "reason": nxt["reason"], "tcp": motion.tcp_state(arm, joints(current(ep), arm))} | summary
        if nxt["move"] is None:
            code = (m.get("error") or {}).get("code") or "low_quality"
            return {"ok": False, "error": {"code": code, "message": nxt["reason"]}} | summary
        if len(history) >= 3 and None not in history[-3:] and history[-1] > history[-3]:
            return {"ok": False, "error": {"code": "diverging", "message": "the error grew over two corrections"}} | summary
        try:
            r = p_move(service, ep, arm, nxt["move"]["xyz"], nxt["move"]["rpy"], True)
        except RoboError as e:
            return {"ok": False, "error": {"code": e.code, "message": str(e)}} | summary
        steps += int(r.get("steps") or 0)
        prev = m
        if near is not None and m.get("target_xyz") is not None:
            near = list(m["target_xyz"])
    return {"ok": False, "error": {"code": "not_converged", "message": f"not within {tol_mm} mm after "
                                   f"{ALIGN_ITERATIONS} corrections"}, "iterations": ALIGN_ITERATIONS,
            "error_mm": history, "steps": steps}


PRIMITIVES = {"obs": p_obs, "status": p_status, "subgoal": p_subgoal, "check": p_check, "done": p_done,
              "home": p_home, "wait": p_wait, "gripper": p_gripper, "move_joints": p_move_joints,
              "move": p_move, "move_both": p_move_both, "locate": p_locate, "point_at": p_point_at,
              "table_plane": p_table_plane, "look_at": p_look_at, "align": p_align}
