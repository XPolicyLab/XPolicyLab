"""Digest logged episodes and batches into a compact, truthful account for the outer loop (step 6).

Interface (outer/loop.py relies on these names and keys):
  digest_episode(run_dir) -> dict      one episode dir runs/<batch>/[s<seed>/]<task>/L<layout>_<stamp>
  episode_markdown(ep) -> str          Markdown rendering of a digest_episode dict
  digest_batch(batch_dir) -> dict      every episode dir at any depth below batch_dir ("latest" skipped)
  batch_markdown(b) -> str
  compare_batches(a, b) -> dict        a = baseline, b = candidate (dirs or digest_batch dicts), paired by
                                       (task, seed, layout); "win" means b did better on that layout
  compare_markdown(c) -> str
  official_score(task, success, score_count) -> float | None   the evaluator's per-episode score, 0-100
CLI: python -m outer.digest PATH [--md] [--episodes] [--compare BASELINE] [--out DIR]
  PATH is an episode dir (holds meta.json), a task dir (<batch>/s<seed>/<task>), a seed dir or a whole
  batch: everything that is not an episode dir is digested as a batch of the episode dirs below it.
  Without --out: JSON on stdout, or Markdown with --md. With --out DIR: writes DIR/digest.json (the dict)
  and DIR/digest.md (Markdown; a batch digest then includes every episode's digest). With --compare,
  PATH is the candidate and the output is the paired comparison (same --md / --out handling).
  Batch dict: {batch_dir, tasks {task: stats + patterns}, table [per-episode row], episodes [episode dicts]};
  every episode dict also carries top-level layout, seed, success, score, ref (path relative to PATH).

Episode dict, top-level keys:
  id, run_dir, task, layout, seed, batch, executor, model
  outcome   status (completed | crashed | running | ...), success, score (official, None if unknown),
            level (score_count reached), levels (score tiers of the task), stages_total, stages_left,
            steps, step_lim, steps_exhausted, end_reason, turns, text_replies, cost_usd, prompt_tokens,
            completion_tokens, cached_tokens, cache_hit, wall_s
  progress  [] (reserved for step-level progress events when available)
  stall     None
  subgoals  [{id, note, start_step, end_step, steps, turns, n_turns, cost_usd, calls, failures {fn:code: n},
            retries, gains}] one entry per subgoal() call, in order ("-" before the first one)
  calls     {total, by_fn, errors {fn:code: n}, retries, truncated_moves}
  checks    [{item, passed, note, step, turn}] executor check() calls
  execs     {n, exceptions, exception_types, refusals {what: n}, violations}
  done      {called, by (model | harness | script | None), note, step} ; end_reason ; last_words
  frames    [{why, step, path}] 2-4 obs images (paths relative to run_dir)
  notes     caveats about missing or unreliable logs
"""
import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

EPISODE_DIR = re.compile(r"(?:L(.+)_)?(\d{8}-\d{6})(?:-\d+)?")
SEED_DIR = re.compile(r"s(\d+)")
EXEC_NAME = re.compile(r"turn (\d+) call (\d+)")
REFUSAL = re.compile(r"robo session: ([^\n]+?) is not allowed")

# Public score tiers per task (from the official RoboDojo task cards).
# Tasks not listed use 100 on success, else 0.
LEVELS = {"stack_bowls": [15, 100], "build_tower": [10, 30, 100], "put_bottles_into_dustbin": [10, 25, 40, 100],
          "pour_by_language": [20, 50, 100]}
SKIP_IN_RETRIES = {"obs", "status", "subgoal", "check", "done"}
# end_reason values that are not the executor stopping on its own: robo/server.py writes done, ended_by_env,
# reset, replaced (or the agent's own reason); robo/agent.py ends with done, ended, terminated.
# executor_exit, max_* and "error: ..." are executor stops.
NORMAL_END = {"done", "ended", "terminated", "ended_by_env", "reset", "replaced"}
MAX_REFS = 6


# ---------------------------------------------------------------- small helpers

def read_json(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_jsonl(path):
    out = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        pass
    return out


def official_score(task, success, score_count, levels=None):
    if success is None:
        return None
    if success:
        return 100.0
    levels = LEVELS.get(task, []) if levels is None else levels
    n = min(int(score_count or 0), len(levels))
    if n == 0:
        return 0.0
    if levels[n - 1] == 100:  # the top tier needs success
        return float(levels[n - 2]) if n >= 2 else 0.0
    return float(levels[n - 1])


def level_name(task, k, levels=None):
    levels = LEVELS.get(task, []) if levels is None else levels
    return f"L{k}({levels[k - 1]})" if 0 < k <= len(levels) else f"L{k}"


def gain_label(task, g, levels=None):
    """A progress entry; a level carries the gated score then (a 100 tier counts only with success)."""
    if g["kind"] == "level":
        score = g.get("score_now")
        return level_name(task, g["level"], levels) + ("" if score is None else f" score {score:g}")
    return "success" if g["kind"] == "success" else f"stage ({g['stages_left']} left)"


def stats(values):
    v = [float(x) for x in values if isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None
    return {"n": len(v), "mean": round(statistics.fmean(v), 4), "median": round(statistics.median(v), 4),
            "min": round(min(v), 4), "max": round(max(v), 4), "sum": round(sum(v), 4)}


def short(text, n=300):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 3] + "..."


def rel_image(path, run_dir):
    """Image path relative to run_dir (logs hold absolute paths of where the episode ran)."""
    p = str(path)
    i = p.rfind("/obs/")
    return p[i + 1:] if i >= 0 else p


def episode_key(name):
    m = EPISODE_DIR.fullmatch(name)
    return m.groups() if m else (None, None)


def seed_of(run_dir, meta):
    for part in reversed(str(meta.get("batch") or "").split("/")):
        if SEED_DIR.fullmatch(part):
            return int(part[1:])
    for part in reversed(Path(run_dir).parts[:-2]):
        if SEED_DIR.fullmatch(part):
            return int(part[1:])
    return None


def error_code(e):
    err = e.get("error")
    return (err.get("code") if isinstance(err, dict) else str(err)) or "error"


# ---------------------------------------------------------------- episode

def digest_episode(run_dir):
    d = Path(run_dir)
    meta = read_json(d / "meta.json")
    # agent/summary.json is rewritten after meta.json copies it, so it is the fuller one (end_reason)
    summary = {**(meta.get("agent") if isinstance(meta.get("agent"), dict) else {}),
               **{k: v for k, v in read_json(d / "agent" / "summary.json").items() if v is not None}}
    task = meta.get("task") or d.parent.name
    layout = meta.get("layout")
    if layout is None:
        layout = episode_key(d.name)[0]
    notes = []
    status = meta.get("status") or ("running" if not meta.get("ended") else "unknown")
    if status == "running":
        notes.append("episode still running or killed before end_episode: no final status")

    # events -> calls with turn numbers
    events = read_jsonl(d / "events.jsonl")
    calls, execs, pending = [], [], []
    for pos, e in enumerate(events):
        e["_i"] = pos
        if e.get("kind") == "call":
            c = dict(e)
            c["turn"] = None
            c["in_exec"] = c.get("exec") is not None
            calls.append(c)
            if c.get("exec") is None:
                pending.append(c)
        elif e.get("kind") == "exec":
            m = EXEC_NAME.search(str(e.get("name") or ""))
            for c in pending:
                c["turn"] = int(m.group(1)) if m else None
                c["in_exec"] = True
            pending = []
            execs.append(e)
    transcript = read_jsonl(d / "agent" / "transcript.jsonl")
    # Calls after the last logged exec: robo.done(reason) from the agent harness after its loop stopped, or
    # the code of a turn still running when the episode ended (its exec record is never written).
    logged_turns = max([t.get("turn") or 0 for t in transcript] + [0])
    in_flight = summary.get("turns") if (summary.get("turns") or 0) > logged_turns else None
    for c in pending:
        args, kw = c.get("args") or [], c.get("kwargs") or {}
        note = args[0] if args else kw.get("note")
        if c.get("fn") == "done" and transcript and note == summary.get("end_reason"):
            continue  # the harness's own done()
        if in_flight is not None:
            c["turn"], c["in_exec"] = in_flight, True
    if in_flight is not None and pending:
        notes.append(f"turn {in_flight} was still running when the episode ended; untagged calls may belong to it")
    exec_turn = {}
    for t in transcript:
        for tool in t.get("tools") or []:
            reply = tool.get("reply") if isinstance(tool, dict) else None
            if isinstance(reply, dict) and reply.get("exec") is not None:
                exec_turn[reply["exec"]] = t.get("turn")
    for e in execs:
        m = EXEC_NAME.search(str(e.get("name") or ""))
        e["turn"] = int(m.group(1)) if m else exec_turn.get(e.get("n"))
        exec_turn[e.get("n")] = e["turn"]
    for c in calls:
        if c.get("exec") is not None:
            c["turn"] = exec_turn.get(c["exec"], in_flight)
    if any(c.get("interrupted") for c in calls):
        notes.append("one or more robo calls were interrupted by the episode ending")

    steps = meta.get("steps")
    if steps is None:
        steps = max([c.get("step_after") or 0 for c in calls] + [0])
    step_lim = meta.get("step_lim")

    # outcome
    success = meta.get("success")
    levels = LEVELS.get(task, [])
    turns = summary.get("turns")
    prompt_tokens = summary.get("prompt_tokens")
    cached = summary.get("cached_tokens")
    outcome = {
        "status": status, "success": success,
        "score": 100.0 if success else None,
        "level": None, "levels": levels, "stages_total": None,
        "stages_left": None,
        "steps": steps, "step_lim": step_lim,
        "steps_exhausted": None,  # set below: steps spent acting, not holding after done()
        "end_reason": meta.get("end_reason") or summary.get("end_reason"), "turns": turns,
        "text_replies": summary.get("text_replies"),
        "cost_usd": summary.get("cost_usd"), "prompt_tokens": prompt_tokens,
        "completion_tokens": summary.get("completion_tokens"), "cached_tokens": cached,
        "cache_hit": round(cached / prompt_tokens, 3) if cached is not None and prompt_tokens else None,
        "wall_s": summary.get("wall_s"),
    }
    # the evaluator's own result (batch/run.sh copies it next to the episodes): the score of record
    details = read_json(d.parent / "official_result.json").get("details")
    entries = [v for _, _, v in sorted(
        ((int(k) if str(k).isdigit() else 10**9, str(k), v) for k, v in (details.items() if isinstance(details, dict) else [])
         if isinstance(v, dict)))]
    if layout is None and entries:
        siblings = sorted(p for p in d.parent.iterdir() if p.is_dir() and EPISODE_DIR.fullmatch(p.name) and (p / "meta.json").is_file())
        if d in siblings:
            idx = siblings.index(d)
            if idx < len(entries) and entries[idx].get("layout_id") is not None:
                layout = entries[idx]["layout_id"]
    official = [e for e in entries if layout is not None and str(e.get("layout_id")) == str(layout)]
    outcome["official_score"] = round(100 * float(official[-1]["score"]), 2) if official and official[-1].get("score") is not None else None
    if outcome["success"] is None and official and official[-1].get("success") is not None:
        outcome["success"] = bool(official[-1]["success"])
    if outcome["score"] is None:
        if outcome["official_score"] is not None:
            outcome["score"] = outcome["official_score"]
        elif meta.get("score") is not None:
            outcome["score"] = float(meta["score"])
        elif outcome["success"]:
            outcome["score"] = 100.0

    # subgoal of each call; segments
    segments, seg = [], None

    def open_seg(sid, note, step, pos):
        return {"id": sid, "note": note, "start_step": step, "end_step": None, "turns": set(), "calls": 0,
                "failures": Counter(), "retries": 0, "gains": [], "_last": {}, "_pos": pos}

    seg = open_seg("-", "", 0, -1)
    for c in calls:
        fn = c.get("fn")
        if fn == "subgoal":
            seg["end_step"] = c.get("step_before")
            segments.append(seg)
            args, kw = c.get("args") or [], c.get("kwargs") or {}
            sid = str(args[0] if args else kw.get("id"))
            note = (args[1] if len(args) > 1 else kw.get("note")) or ""
            seg = open_seg(sid, note, c.get("step_before") or 0, c["_i"])
        if fn == "subgoal":
            continue
        seg["calls"] += 1
        if fn not in SKIP_IN_RETRIES:
            if seg["_last"].get(fn) is False:
                seg["retries"] += 1
                c["retry"] = True
            seg["_last"][fn] = bool(c.get("ok"))
        if not c.get("ok"):
            seg["failures"][f"{fn}:{error_code(c)}"] += 1
    seg["end_step"] = steps
    segments.append(seg)

    # each turn belongs to the segment of its first call (or of its exec record if it made no call);
    # turns without code (text replies) go with the turn before
    def seg_of_pos(pos):
        return max(k for k, s in enumerate(segments) if s["_pos"] <= pos)

    turn_seg = {}
    for item in sorted(calls + execs, key=lambda x: x["_i"]):
        if item.get("turn") is not None:
            turn_seg.setdefault(item["turn"], seg_of_pos(item["_i"]))
    prev = 0
    for t in sorted(set(t.get("turn") for t in transcript if t.get("turn")) | set(turn_seg)):
        prev = turn_seg.setdefault(t, prev)
    for t, k in turn_seg.items():
        segments[k]["turns"].add(t)
    if segments[0]["id"] == "-" and not segments[0]["calls"] and not segments[0]["turns"] and len(segments) > 1:
        segments.pop(0)

    # turns -> segment (via their execs) for cost per subgoal
    turn_cost = {t.get("turn"): float((t.get("usage") or {}).get("cost") or 0.0) for t in transcript}
    for s in segments:
        s["steps"] = (s["end_step"] or 0) - (s["start_step"] or 0)
        s["n_turns"] = len(s["turns"])
        s["cost_usd"] = round(sum(turn_cost.get(t, 0.0) for t in s["turns"]), 4) if transcript else None
        s["turns"] = [min(s["turns"]), max(s["turns"])] if s["turns"] else None
        s["failures"] = dict(s["failures"])
        del s["_last"], s["_pos"]

    def seg_index(step):
        cur = 0
        for k, s in enumerate(segments):
            if (s["start_step"] or 0) <= step:
                cur = k
        return cur

    def seg_at(step):
        return segments[seg_index(step)]["id"] if segments else "-"

    def turn_at(step):
        best = None
        for c in calls:
            if c.get("turn") is not None and (c.get("step_before") or 0) <= step:
                best = c["turn"]
        return best

    progress = []
    stall = None

    # calls summary
    by_fn = Counter(c.get("fn") for c in calls)
    errors = Counter(f"{c.get('fn')}:{error_code(c)}" for c in calls if not c.get("ok"))
    truncated = sum(1 for c in calls if isinstance(c.get("result"), dict) and c["result"].get("truncated"))
    grouped = defaultdict(list)
    for c in calls:
        if c.get("exec") is not None:
            grouped[str(c["exec"])].append(c.get("fn"))
    call_summary = {"total": len(calls), "by_fn": dict(by_fn.most_common()), "errors": dict(errors.most_common()),
                    "retries": sum(1 for c in calls if c.get("retry")), "truncated_moves": truncated,
                    "interrupted": sum(bool(c.get("interrupted")) for c in calls), "by_exec": dict(grouped)}

    # executor check() calls
    checks = []
    for c in calls:
        if c.get("fn") != "check":
            continue
        args, kw = c.get("args") or [], c.get("kwargs") or {}
        item = str(args[0] if args else kw.get("item"))
        passed = bool(args[1] if len(args) > 1 else kw.get("passed"))
        note = (args[2] if len(args) > 2 else kw.get("note")) or ""
        checks.append({"item": item, "passed": passed, "note": short(note, 160), "step": c.get("step_before"),
                       "turn": c.get("turn")})

    # execs: exceptions, refusals, violations
    exc_types, refused = Counter(), Counter()
    n_exc = 0
    for e in execs:
        err = str(e.get("error") or "")
        if err:
            n_exc += 1
            lines = [ln for ln in err.strip().splitlines() if ln.strip()]
            last = lines[-1].strip() if lines else ""
            exc_types[last.split(":")[0][:60] or "error"] += 1
        text = "\n".join(str(e.get(k) or "") for k in ("error", "stdout", "stderr"))
        for what in REFUSAL.findall(text):
            refused[short(what, 120)] += 1
    viol, prev = 0, 0
    for e in execs:
        v = e.get("violations")
        if isinstance(v, int):
            if v < prev:
                prev = 0
            viol, prev = viol + v - prev, v
    exec_summary = {"n": len(execs), "exceptions": n_exc, "exception_types": dict(exc_types.most_common()),
                    "refusals": dict(refused), "violations": viol}

    # done / last words
    done = {"called": False, "by": None, "note": None, "step": None}
    for c in calls:
        if c.get("fn") == "done":
            args, kw = c.get("args") or [], c.get("kwargs") or {}
            done = {"called": True, "note": short(args[0] if args else kw.get("note") or "", 300),
                    "step": c.get("step_before"),
                    "by": "model" if c.get("in_exec") else ("harness" if transcript or summary else "script")}
    active = done["step"] if done["called"] and done["step"] is not None else steps
    outcome["active_steps"] = active
    if segments and active is not None:
        segments[-1]["end_step"] = active
        segments[-1]["steps"] = active - (segments[-1]["start_step"] or 0)
    end_state = None
    outcome["steps_exhausted"] = bool(step_lim and active is not None and active >= step_lim)
    if stall and active is not None:
        stall["steps_since"] = active - stall["last_gain_step"]
    last_words = None
    for t in reversed(transcript):
        a = t.get("assistant") or {}
        if a.get("content"):
            last_words = {"turn": t.get("turn"), "content": short(a["content"], 500)}
            break
    if last_words is None and transcript:
        a = transcript[-1].get("assistant") or {}
        if a.get("reasoning"):
            last_words = {"turn": transcript[-1].get("turn"), "reasoning": short(a["reasoning"][-600:], 500)}

    # key frames
    images = []  # (step, kind, rel path)
    for c in calls:
        res = c.get("result") if isinstance(c.get("result"), dict) else {}
        if c.get("fn") == "obs" and isinstance(res.get("images"), dict):
            for cam, p in res["images"].items():
                images.append((c.get("step_after") or 0, cam, rel_image(p, d)))
        elif c.get("fn") == "locate" and res.get("overlay"):
            images.append((c.get("step_after") or 0, "locate", rel_image(res["overlay"], d)))
    frames = []
    heads = [im for im in images if im[1] == "head"]

    def add(why, im):
        if im and all(f["path"] != im[2] for f in frames):
            frames.append({"why": why, "step": im[0], "path": im[2]})

    pivot = stall["last_gain_step"] if stall else (progress[-1]["step"] if progress else None)
    if heads:
        if pivot:
            before = [im for im in heads if im[0] < pivot]
            after = [im for im in heads if im[0] >= pivot]
            add("last head image before the last official gain", before[-1] if before else None)
            add("first head image after the last official gain", after[0] if after else None)
        elif segments and not outcome["success"]:
            st = segments[-1]["start_step"] or 0
            after = [im for im in heads if im[0] >= st]
            add(f"first head image in the final subgoal {segments[-1]['id']}", after[0] if after else None)
        fails = [c for c in calls if not c.get("ok") and c.get("fn") not in SKIP_IN_RETRIES]
        if fails and not outcome["success"]:
            fs = fails[-1].get("step_before") or 0
            near = [im for im in heads if im[0] <= fs]
            add(f"head image before the last failed call ({fails[-1].get('fn')}:{error_code(fails[-1])})",
                near[-1] if near else None)
        add("last head image", heads[-1])
    frames = frames[:5]

    if meta.get("executor") == "api" and not transcript:
        notes.append("no agent/transcript.jsonl")
    if (d / "errors.log").exists():
        try:
            notes.append("errors.log: " + short((d / "errors.log").read_text(errors="replace"), 300))
        except OSError:
            pass

    return {
        "id": "/".join(d.parts[-2:]), "run_dir": str(d), "task": task, "layout": layout, "seed": seed_of(d, meta),
        "success": outcome["success"], "score": outcome["score"],  # copies of outcome.* for flat consumers
        "batch": meta.get("batch"), "started": meta.get("started"), "executor": meta.get("executor"),
        "executor_module": meta.get("executor_module"), "model": meta.get("model") or summary.get("model"),
        "outcome": outcome, "progress": progress, "stall": stall, "end_state": end_state, "subgoals": segments,
        "calls": call_summary,
        "checks": checks, "execs": exec_summary, "done": done, "last_words": last_words, "frames": frames,
        "notes": notes, "world": None,
    }


def episode_markdown(ep):
    o, task = ep["outcome"], ep["task"]
    head = "SUCCESS" if o["success"] else ("RUNNING" if o["status"] == "running" else "FAIL")
    score = "?" if o["score"] is None else f"{o['score']:g}"
    seed = "" if ep["seed"] is None else f" s{ep['seed']}"
    who = ep["model"] or ep.get("executor_module") or ep["executor"]
    lines = [f"### {task} L{ep['layout']}{seed}: {head}, score {score}", "",
             f"- run `{ep['id']}`, executor {ep['executor']} ({who}), status {o['status']}"]
    money = "" if o["cost_usd"] is None else f", ${o['cost_usd']:.3f}"
    tok = ("" if o["prompt_tokens"] is None else
           f", tokens {o['prompt_tokens'] / 1000:.0f}k in / {(o['completion_tokens'] or 0) / 1000:.1f}k out")
    cache = "" if o["cache_hit"] is None else f", cache hit {o['cache_hit']:.0%}"
    held = "" if o["active_steps"] == o["steps"] else f" (acting until {o['active_steps']}, then holding after done())"
    lines.append(f"- steps {o['steps']}/{o['step_lim']}{' (exhausted)' if o['steps_exhausted'] else ''}{held}, "
                 f"turns {o['turns'] if o['turns'] is not None else '-'}{money}{tok}{cache}, "
                 f"end_reason {o['end_reason']}")
    if ep["progress"]:
        parts = [gain_label(task, g, o["levels"]) + f" @{g['step']} [{g['subgoal']}, turn {g['turn']}]"
                 for g in ep["progress"]]
        lines.append("- official progress: " + " -> ".join(parts))
    elif o["level"] is not None:
        lines.append("- official progress: none")
    if ep["stall"]:
        s = ep["stall"]
        lines.append(f"- stalled: last gain {s['last_gain']} at step {s['last_gain_step']}, {s['steps_since']} steps "
                     f"since; subgoal then {s['subgoal_at_last_gain']}, at end {s['subgoal_at_end']}; next needed "
                     f"{s['next_needed']}")
    d = ep["done"]
    if d["called"]:
        lines.append(f"- done() by {d['by']} at step {d['step']}: \"{d['note']}\"")
    else:
        lines.append("- done() not called")
    if ep["last_words"]:
        lw = ep["last_words"]
        lines.append(f"- last words (turn {lw['turn']}): \"{lw.get('content') or lw.get('reasoning')}\"")
    if ep["subgoals"]:
        lines += ["", "| subgoal | steps | turns | $ | calls | failures | retries | official gains |",
                  "|---|---|---|---|---|---|---|---|"]
        for s in ep["subgoals"]:
            t = "-" if not s["turns"] else f"{s['n_turns']} ({s['turns'][0]}-{s['turns'][1]})"
            f = ", ".join(f"{k} x{v}" for k, v in s["failures"].items()) or "-"
            cost = "-" if s["cost_usd"] is None else f"{s['cost_usd']:.3f}"
            lines.append(f"| {s['id']} | {s['start_step']}-{s['end_step']} ({s['steps']}) | {t} | {cost} | {s['calls']} | "
                         f"{f} | {s['retries']} | {', '.join(s['gains']) or '-'} |")
    c = ep["calls"]
    lines += ["", f"- calls {c['total']}: " + ", ".join(f"{k} {v}" for k, v in c["by_fn"].items())]
    if c["errors"]:
        lines.append("- primitive errors: " + ", ".join(f"{k} x{v}" for k, v in c["errors"].items())
                     + f"; retries {c['retries']}")
    if c["truncated_moves"]:
        lines.append(f"- moves cut by the step limit: {c['truncated_moves']}")
    if c.get("interrupted"):
        lines.append(f"- calls interrupted at episode end: {c['interrupted']}")
    x = ep["execs"]
    if x["n"]:
        lines.append(f"- code runs {x['n']}, raised {x['exceptions']}"
                     + (": " + ", ".join(f"{k} x{v}" for k, v in x["exception_types"].items()) if x["exception_types"] else "")
                     + f"; sandbox refusals {sum(x['refusals'].values())} (session counter {x['violations']})")
        for what, n in x["refusals"].items():
            lines.append(f"  - refused x{n}: `{what}`")
    if ep["checks"]:
        lines += ["", "| check | claimed | step | note |", "|---|---|---|---|"]
        for k in ep["checks"]:
            lines.append(f"| {k['item']} | {k['passed']} | {k['step']} | {k.get('note') or '-'} |")
    if ep["frames"]:
        lines += ["", "Key frames:"]
        for f in ep["frames"]:
            lines.append(f"- step {f['step']}: `{f['path']}` ({f['why']})")
    if ep["notes"]:
        lines += ["", "Notes: " + "; ".join(ep["notes"])]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- batch

def episode_dirs(root):
    root = Path(root)
    found = []
    for meta in root.rglob("meta.json"):
        d = meta.parent
        if EPISODE_DIR.fullmatch(d.name) and "latest" not in d.relative_to(root).parts and not d.is_symlink():
            found.append(d)
    return sorted(found, key=lambda d: (d.parent.name, d.name))


def patterns(ep):
    """Failure-pattern tags of one episode (successes get tags only for waste)."""
    o, tags = ep["outcome"], []
    if o["status"] not in ("completed",):
        tags.append(f"status {o['status']}")
    if not o["success"]:
        if ep["subgoals"] and ep["subgoals"][-1]["id"] not in (None, "-"):
            tags.append(f"ended in subgoal {ep['subgoals'][-1]['id']}")
        if o["steps_exhausted"]:
            tags.append("step limit reached")
        if o["end_reason"] and o["end_reason"] not in NORMAL_END:
            tags.append(f"executor stopped: {o['end_reason']}")
        if ep["done"]["called"] and ep["done"]["by"] == "model":
            tags.append("model called done() without success")
    for k, v in ep["calls"]["errors"].items():
        if v >= 3:
            tags.append(f"repeated {k} (>=3)")
    if ep["execs"]["exceptions"] >= 3:
        tags.append("code raised >=3 times")
    if ep["execs"]["violations"] or ep["execs"]["refusals"]:
        tags.append("sandbox refusals")
    if ep["executor"] == "api" and (not ep["subgoals"] or all(s["id"] == "-" for s in ep["subgoals"])):
        tags.append("no subgoal() calls")
    return tags


def digest_batch(batch_dir, episodes=None):
    root = Path(batch_dir)
    eps = episodes if episodes is not None else [digest_episode(d) for d in episode_dirs(root)]
    for ep in eps:
        ep["ref"] = str(Path(ep["run_dir"]).relative_to(root)) if ep["run_dir"].startswith(str(root)) else ep["id"]
        ep["patterns"] = patterns(ep)
    tasks = defaultdict(list)
    for ep in eps:
        tasks[ep["task"]].append(ep)
    per_task = {}
    for task, group in sorted(tasks.items()):
        done = [e for e in group if e["outcome"]["status"] != "running"]
        scores = [e["outcome"]["score"] for e in done if e["outcome"]["score"] is not None]
        stall_dist, end_sub = Counter(), Counter()
        for e in done:
            if e["outcome"]["success"]:
                stall_dist["success"] += 1
            else:
                stall_dist["fail"] += 1
                if e["subgoals"]:
                    end_sub[str(e["subgoals"][-1]["id"])] += 1
        pats = defaultdict(list)
        for e in group:
            for p in e["patterns"]:
                pats[p].append(e["ref"])
        per_task[task] = {
            "episodes": len(group), "finished": len(done),
            "successes": sum(1 for e in done if e["outcome"]["success"]),
            "success_rate": round(sum(1 for e in done if e["outcome"]["success"]) / len(done), 3) if done else None,
            "mean_score": round(statistics.fmean(scores), 2) if scores else None,
            "stall_distribution": dict(stall_dist.most_common()),
            "subgoal_at_end_of_failures": dict(end_sub.most_common()),
            "patterns": [{"pattern": p, "count": len(r), "episodes": r[:MAX_REFS]}
                         for p, r in sorted(pats.items(), key=lambda kv: -len(kv[1]))],
            "cost_usd": stats([e["outcome"]["cost_usd"] for e in done]),
            "turns": stats([e["outcome"]["turns"] for e in done]),
            "active_steps": stats([e["outcome"]["active_steps"] for e in done]),
            "prompt_tokens": stats([e["outcome"]["prompt_tokens"] for e in done]),
            "completion_tokens": stats([e["outcome"]["completion_tokens"] for e in done]),
            "cache_hit": stats([e["outcome"]["cache_hit"] for e in done]),
            "primitive_errors": dict(sum((Counter(e["calls"]["errors"]) for e in group), Counter()).most_common()),
        }
    return {"batch_dir": str(root), "episodes": eps, "tasks": per_task,
            "table": [{"ref": e["ref"], "task": e["task"], "seed": e["seed"], "layout": e["layout"],
                       "status": e["outcome"]["status"], "success": e["outcome"]["success"],
                       "score": e["outcome"]["score"], "level": e["outcome"]["level"],
                       "steps": e["outcome"]["active_steps"],
                       "turns": e["outcome"]["turns"], "cost_usd": e["outcome"]["cost_usd"],
                       "stall": None, "patterns": e["patterns"]}
                      for e in eps]}


def fmt_stats(s, money=False, pct=False):
    if not s:
        return "-"
    f = (lambda v: f"${v:.3f}") if money else (lambda v: f"{v:.0%}") if pct else (lambda v: f"{v:g}")
    return f"mean {f(s['mean'])}, median {f(s['median'])}, range {f(s['min'])}-{f(s['max'])}" + (
        f", total {f(s['sum'])}" if money else "")


def batch_markdown(b, with_episodes=False):
    lines = [f"## Batch {b['batch_dir']}", "",
             "| task | episodes | finished | success | mean score | outcomes |", "|---|---|---|---|---|---|"]
    for task, t in b["tasks"].items():
        sr = "-" if t["success_rate"] is None else f"{t['successes']}/{t['finished']} ({t['success_rate']:.0%})"
        ms = "-" if t["mean_score"] is None else f"{t['mean_score']:g}"
        st = ", ".join(f"{k} x{v}" for k, v in t["stall_distribution"].items()) or "-"
        lines.append(f"| {task} | {t['episodes']} | {t['finished']} | {sr} | {ms} | {st} |")
    for task, t in b["tasks"].items():
        lines += ["", f"### {task}", "",
                  f"- cost: {fmt_stats(t['cost_usd'], money=True)}", f"- turns: {fmt_stats(t['turns'])}",
                  f"- steps acting (before done()): {fmt_stats(t['active_steps'])}",
                  f"- cache hit: {fmt_stats(t['cache_hit'], pct=True)}"]
        if t["subgoal_at_end_of_failures"]:
            lines.append("- failures ended in subgoal: " + ", ".join(f"{k} x{v}" for k, v in t["subgoal_at_end_of_failures"].items()))
        if t["primitive_errors"]:
            lines.append("- primitive errors: " + ", ".join(f"{k} x{v}" for k, v in t["primitive_errors"].items()))
        if t["patterns"]:
            lines.append("- patterns:")
            for p in t["patterns"]:
                lines.append(f"  - {p['pattern']} x{p['count']}: " + ", ".join(f"`{r}`" for r in p["episodes"]))
    lines += ["", "| episode | seed | layout | status | success | score | steps acting | turns | $ | stall |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in b["table"]:
        cost = "-" if r["cost_usd"] is None else f"{r['cost_usd']:.3f}"
        lines.append(f"| `{r['ref']}` | {r['seed']} | {r['layout']} | {r['status']} | {r['success']} | {r['score']} | "
                     f"{r['steps']} | {r['turns'] if r['turns'] is not None else '-'} | {cost} | {r['stall'] or '-'} |")
    if with_episodes:  # failures in full, successes in one line
        wins = [e for e in b["episodes"] if e["outcome"]["success"]]
        if wins:
            lines += ["", "Successes: " + "; ".join(
                f"`{e['ref']}` steps {e['outcome']['active_steps']}, turns {e['outcome']['turns']}, "
                + (f"${e['outcome']['cost_usd']:.3f}" if e['outcome']['cost_usd'] is not None else "$-")
                + ", gains " + " -> ".join(gain_label(e["task"], g, e["outcome"]["levels"])
                                          + f"@{g['step']}[{g['subgoal']}]" for g in e["progress"])
                for e in wins)]
        lines += [""] + [episode_markdown(e) for e in b["episodes"] if not e["outcome"]["success"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- paired comparison

def sign_test(wins, losses):
    """Two-sided exact sign test on the non-tied pairs."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, p), 4)


def _latest_by_key(b, use_seed=True):
    out = {}
    for e in b["episodes"]:
        if e["outcome"]["status"] == "running":
            continue
        key = (e["task"], e["seed"] if use_seed else None, str(e["layout"]))
        if key not in out or (e.get("started") or "") > (out[key].get("started") or ""):
            out[key] = e
    return out


def compare_batches(a, b):
    a = a if isinstance(a, dict) else digest_batch(a)
    b = b if isinstance(b, dict) else digest_batch(b)
    # a batch run without s<seed> dirs has no seed: then pair by (task, layout) only
    use_seed = all(e["seed"] is not None for e in a["episodes"] + b["episodes"])
    ka, kb = _latest_by_key(a, use_seed), _latest_by_key(b, use_seed)
    pairs, wl = [], {"success": Counter(), "score": Counter()}
    for key in sorted(set(ka) & set(kb), key=str):
        ea, eb = ka[key], kb[key]
        oa, ob = ea["outcome"], eb["outcome"]
        sa, sb = bool(oa["success"]), bool(ob["success"])
        ca, cb = oa["score"] or 0.0, ob["score"] or 0.0
        r_succ = "win" if sb > sa else "loss" if sb < sa else "tie"
        r_score = "win" if cb > ca else "loss" if cb < ca else "tie"
        wl["success"][r_succ] += 1
        wl["score"][r_score] += 1
        tok = lambda o: (o["prompt_tokens"] or 0) + (o["completion_tokens"] or 0) if o["prompt_tokens"] is not None else None
        ta, tb = tok(oa), tok(ob)
        pairs.append({"task": key[0], "seed": key[1], "layout": key[2], "a": ea["ref"], "b": eb["ref"],
                      "success_a": sa, "success_b": sb, "score_a": ca, "score_b": cb,
                      "success": r_succ, "score": r_score, "score_delta": cb - ca,
                      "tokens_delta": None if ta is None or tb is None else tb - ta,
                      "cost_delta": None if oa["cost_usd"] is None or ob["cost_usd"] is None
                      else round(ob["cost_usd"] - oa["cost_usd"], 4),
                      "steps_delta": None if oa["active_steps"] is None or ob["active_steps"] is None
                      else ob["active_steps"] - oa["active_steps"]})
    summ = {}
    for what in ("success", "score"):
        c = wl[what]
        summ[what] = {"win": c["win"], "loss": c["loss"], "tie": c["tie"], "sign_test_p": sign_test(c["win"], c["loss"])}
    deltas = lambda k: stats([p[k] for p in pairs if p[k] is not None])
    return {"a": a["batch_dir"], "b": b["batch_dir"], "paired_by": "task, seed, layout" if use_seed else "task, layout",
            "pairs": pairs, "n_pairs": len(pairs), "summary": summ,
            "score_delta": deltas("score_delta"), "tokens_delta": deltas("tokens_delta"),
            "cost_delta": deltas("cost_delta"), "steps_delta": deltas("steps_delta"),
            "only_in_a": [list(map(str, k)) for k in sorted(set(ka) - set(kb), key=str)],
            "only_in_b": [list(map(str, k)) for k in sorted(set(kb) - set(ka), key=str)]}


def compare_markdown(c):
    s = c["summary"]
    lines = [f"## Paired comparison: b = `{c['b']}` vs a = `{c['a']}` ({c['n_pairs']} pairs by {c['paired_by']})", "",
             f"- success: b wins {s['success']['win']}, loses {s['success']['loss']}, ties {s['success']['tie']} "
             f"(sign test p={s['success']['sign_test_p']})",
             f"- score: b wins {s['score']['win']}, loses {s['score']['loss']}, ties {s['score']['tie']} "
             f"(sign test p={s['score']['sign_test_p']})",
             f"- score delta (b - a): {fmt_stats(c['score_delta'])}",
             f"- tokens delta: {fmt_stats(c['tokens_delta'])}; cost delta: {fmt_stats(c['cost_delta'], money=True)}; "
             f"steps delta: {fmt_stats(c['steps_delta'])}"]
    if c["only_in_a"] or c["only_in_b"]:
        lines.append(f"- unpaired: only in a {c['only_in_a']}, only in b {c['only_in_b']}")
    lines += ["", "| task | seed | layout | success a/b | score a/b | result | tokens delta | $ delta |",
              "|---|---|---|---|---|---|---|---|"]
    for p in c["pairs"]:
        res = p["success"] if p["success"] != "tie" else p["score"]
        lines.append(f"| {p['task']} | {p['seed']} | {p['layout']} | {int(p['success_a'])}/{int(p['success_b'])} | "
                     f"{p['score_a']:g}/{p['score_b']:g} | {res} | {p['tokens_delta']} | {p['cost_delta']} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m outer.digest", description=__doc__.split("\n")[0])
    ap.add_argument("path", help="episode dir, task dir (.../<batch>/s<seed>/<task>) or batch dir")
    ap.add_argument("--md", action="store_true", help="print Markdown instead of JSON")
    ap.add_argument("--episodes", action="store_true", help="batch Markdown: append every episode digest "
                    "(always on with --out)")
    ap.add_argument("--compare", metavar="BASELINE", help="baseline batch dir; PATH is the candidate")
    ap.add_argument("--out", metavar="DIR", help="write DIR/digest.json and DIR/digest.md instead of printing")
    args = ap.parse_args(argv)
    path = Path(args.path)
    if not path.is_dir():
        ap.error(f"not a directory: {path}")
    if args.compare:
        res = compare_batches(args.compare, str(path))
        md = compare_markdown(res)
    elif (path / "meta.json").exists():
        res = digest_episode(path)
        md = episode_markdown(res)
    else:
        res = digest_batch(path)
        md = batch_markdown(res, args.episodes or bool(args.out))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "digest.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        (out / "digest.md").write_text(md)
        print(f"[digest] {out / 'digest.md'} and {out / 'digest.json'}")
        return 0
    text = md if args.md else json.dumps(res, indent=1, default=str)
    sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
