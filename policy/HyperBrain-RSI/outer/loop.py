"""The outer loop (plan.md step 6): one optimizer round per task, kept only if it wins a paired test.

Round state machine (per task; `python -m outer.loop step` advances it as far as it can):

  start ──> train ──> digest ──> propose ──> validate ──> decide ──> (next round)
              │                     │            │
              └─ waits for the      └─ guard     └─ waits for both
                 seed-0 batch          fails /      seed-1 batches
                                       no change ──> decide (verdict without validation)

  start     clone the repo (git clone --shared; the user's checkout is never touched) at the base
            commit, detached; snapshot the base overlay; read the server's checked-out commit.
  train     batch B0 = base version on the training layouts (seed 0, layouts 0-9).
  digest    pull B0's episodes of the task to the Mac (no videos; obs/ only for failed episodes),
            outer.digest.digest_batch + batch_markdown -> r<k>/inputs/digest.md, digest.json.
  propose   render the round message, run the driver in the clone (it may write only
            notes/tasks/<task>.md, optimizer/<task>/** and tools/<task>/**), then outer.guard.check;
            on problems the driver gets one repair pass; diff -> r<k>/diff.patch.
  validate  candidate overlay; batches V_old = base on seed 1 and V_new = candidate on seed 1
            (layouts 0-9 each), launched in parallel when two GPUs are free.
  decide    pull both, outer.digest.compare_batches, then the acceptance rule (plan.md step 6):
            accept iff >= min_pairs valid pairs AND mean score(new) > mean score(old)
            (min_score_gain 0). Successes and tokens are reported, not decided on.
            A pair is valid when both episodes completed and neither ended on a model API error. Every round appends one ledger line.
            Accepted: the clone commits the change on branch opt/<task>/r<k>; with --auto-merge the
            loop fetches that branch into the repo and merges it into the current branch, else it
            prints the two git commands. Rejected: the next round keeps the base and reuses B0 and
            V_old (batch names are content addressed, see below), so it costs one batch.
  stop      after `stop_after` (2) rounds in a row without an accepted change (guard failures and
            "no change" count as rounds without gain).

What the executor sees is (server checkout commit, overlay), where the overlay holds the handbook,
notes/tasks/<task>.md, tools/common/ and tools/<task>/ of a version, shipped under
$HPP_OVERLAYS/<sha256>/ and selected per batch with HPP_OVERLAY. Two versions
therefore run side by side on two GPUs from one server checkout, and the server checkout is never
switched or pushed to by the loop. Batch name = opt-<task>-<server commit 7>-<overlay 8>: the same
version on the same seed is never run twice. After each validation batch the loop checks that the
episodes' prompt.md contains the overlay's notes; if not, the batch did not use the overlay and the
round stops as "invalid" (this needs the robo/prompt.py + robo/session.py change for HPP_OVERLAY).

Where state lives (where the loop runs, outside the repo): $HPP_OUTER_STATE, default
<repo>/../outer-state/<task>/:
  state.json      current round and phase (resumable: every phase re-checks what is on disk)
  ledger.jsonl    one line per finished round (append-only): base, batches, driver usage, diff stat,
                  proposal, guard result, comparison, verdict, gain
  r<k>/           wt/ (the clone), inputs/ (digest.md, digest.json, history.md, target.md, runs/),
                  overlay_base/, overlay_new/, driver/ (transcript), proposal.md, proposal.json,
                  guard.json, diff.patch, val_old/, val_new/, compare.json, compare.md, verdict.json
The optimizer never sees validation episodes: history.md shows only their aggregate numbers. Seed 2
(test) is refused by outer/remote.py.

Sim runs on the server: from another machine over `ssh $HPP_SSH_HOST bash -c '...'`, or on the server
itself with HPP_SSH_HOST set empty (outer/remote.py; paths there: HPP_SERVER_REPO, HPP_RUNS, HPP_OVERLAYS); it runs
  cd <server repo> && (setsid nohup bash -c 'HPP_OVERLAY=<dir> SEED=<s> GPU=<g> bash batch/run.sh <batch> 0-9 <task>; echo EXIT=$?' > runs/<batch>/s<s>/batch.out &)
and the loop polls that file for EXIT=. Batches are named for people and found by their BATCH.json:
  runs/opt/<task>/INDEX.md                 one line per round (versions, batches, scores, verdict)
  runs/opt/<task>/ledger.jsonl             the ledger (the loop takes it from here, so any machine continues it)
  runs/opt/_shared/CANDIDATES.md           handbook candidates and physical events across tasks
  runs/opt/<task>/<version>/VERSION.json   v0, v1 ...: a base version; r<k>: round k's candidate
  runs/opt/<task>/<version>/<split>/s<seed>/   train (seed 0), val (seed 1); -2, -3 ... for a rerun of
                                           the same version and split with other code or a replicate
Before launching, the loop looks for a batch whose BATCH.json matches (task, code commit, overlay
digest, seed, layouts, executor turn limit, replicate) and reuses it. GPU choice: up to gpu_batches (2) running batches
per GPU, on GPUs with < 16 GB used (nvidia-smi); a batch waits when no slot is free. The loop launches only with --launch (standing permission from
the lead); without it, it prints the exact command and stops at "waiting".

Budgets per round (CONFIG, overridable with --set key=value):
  executor API spend: estimated as (episodes to launch) x (mean $/episode of the task's last digest,
  else $0.70, the opus-1 figure); refused above max_round_usd (default $25). Roughly: first round 3
  batches = 30 episodes (~$21, ~3 h with two GPUs: B0 alone, then V_old and V_new in parallel at
  ~10 min/episode); later rounds after a reject 1 batch, after an accept 3 batches.
  driver: api (OpenAI chat completions or Anthropic Messages API; effort xhigh, no turn or time limit,
  max_usd 3). One repair pass after a guard failure.

Dry run (`python -m outer.loop dry-run`): no simulator, no commits, no pushes, no money unless
you choose a paying driver. It pulls existing batches read-only (or takes --local-runs), digests
the training batch, runs the driver (default mock) in a clone, runs the guard, builds both
overlays, prints the launch commands it would run, and compares two existing batches standing in
for V_old / V_new (e.g. prim-1 vs opus-1). Its ledger goes to a separate state dir.

Commands:
  python -m outer.loop status  --task T
  python -m outer.loop step    --task T [--driver api|mock] [--launch] [--auto-merge] [--set k=v ...]
  python -m outer.loop run     --task T ... (repeats step; polls running batches every 5 min)
  python -m outer.loop eval    --task T --seed 1 (the current version on one seed, outside the round)
  python -m outer.loop dry-run --task T --train opus-1 [--val-old prim-1 --val-new opus-1] [--driver mock]
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from outer import digest as dg
from outer import shared
from outer import guard
from outer.drivers import DriverRequest, get_driver
from outer.remote import Remote, RemoteError

REPO = Path(__file__).resolve().parent.parent
PROJECT = REPO.parent
STATE = Path(os.environ.get("HPP_OUTER_STATE", PROJECT / "outer-state")).expanduser()
TARGETS = Path(os.environ.get("HPP_TARGETS", REPO / "outer" / "targets.md"))
INSTRUCTIONS = Path(__file__).resolve().parent / "instructions.md"
LEAD_HINT = "lead_hint.md"  # optional human note in a round's inputs/; the ledger records that it was there

CONFIG = {
    "layouts": "0-9", "train_seed": 0, "val_seed": 1, "gpus": [0, 1, 2, 3, 4, 5, 6, 7], "gpu_max_used_mib": 16000, "gpu_batches": 2,
    "driver": "api", "driver_model": None, "driver_effort": "high", "driver_max_turns": None, "driver_max_wall_s": None,
    "driver_max_usd": 5.0, "repair_passes": 1,
    "max_round_usd": 25.0, "default_episode_usd": 0.70, "episodes_per_batch": 10,
    "min_pairs": 8, "min_score_gain": 0.0, "stop_after": 2, "poll_s": 300,
    "executor_max_turns": None,  # set (e.g. 3) only to smoke-test the chain: HPP_MAX_TURNS for every batch
}


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def git(wd, *args, check=True):
    return subprocess.run(["git", "-C", str(wd), *args], capture_output=True, text=True, check=check).stdout.strip()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1, default=str) + "\n")


# ---------------------------------------------------------------- versions

def overlay_files(wd, task):
    """Repo-relative files that make up what the executor of task sees beyond the robo code."""
    wd = Path(wd)
    files = ["notes/handbook.md", f"notes/tasks/{task}.md", "tools/__init__.py"]  # package init, if the repo has one
    for sub in ("tools/common", f"tools/{task}"):
        if (wd / sub).is_dir():
            files += sorted(str(p.relative_to(wd)) for p in (wd / sub).rglob("*")
                            if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."))
    return [f for f in files if (wd / f).is_file()]


def build_overlay(wd, task, dest):
    """Copy the overlay files of checkout wd into dest; return the content digest."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    h = hashlib.sha256()
    files = overlay_files(wd, task)
    for rel in files:
        data = (Path(wd) / rel).read_bytes()
        h.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(data)
    digest = h.hexdigest()
    write_json(dest / "OVERLAY.json", {"digest": digest, "task": task, "files": files})
    return digest


SPLITS = {0: "train", 1: "val"}  # seed -> split name in the batch path
IDENTITY = ("task", "overlay", "seed", "layouts", "executor_max_turns", "replicate")  # not the code it ran on


def identity(task, code, overlay_digest, seed, layouts="0-9", max_turns=None, replicate=1):
    """What a batch is (BATCH.json). Batches equal on IDENTITY are the same batch and are reused: a version
    tested once on a seed's layouts keeps that score, whatever code ran then (code is recorded, not matched)."""
    return {"task": task, "code": code, "overlay": overlay_digest, "seed": int(seed), "layouts": layouts,
            "executor_max_turns": max_turns, "replicate": int(replicate)}


def same_batch(manifest, ident):
    return all(manifest.get(k, 1 if k == "replicate" else None) == ident[k] for k in IDENTITY)


def batch_path(task, version, seed, taken, replicate=1):
    """runs-relative path of a new batch: opt/<task>/<version>/<split>[-n] not yet used for this seed."""
    split = SPLITS.get(int(seed), f"seed{seed}") + (f"-rep{replicate}" if replicate > 1 else "")
    path, n = f"opt/{task}/{version}/{split}", 2
    while (path, int(seed)) in taken:
        path, n = f"opt/{task}/{version}/{split}-{n}", n + 1
    return path


def version_name(digest, versions, round_k=None):
    """Readable name of the overlay with this digest: its registered name, else the next number: r1, r2, ...
    for candidates (counted over all rounds), v0, v1, ... for bases."""
    for v in versions:
        if v.get("digest") == digest:
            return v["name"]
    prefix = "r" if round_k else "v"
    used = [int(v["name"][1:]) for v in versions if re.fullmatch(prefix + r"\d+", v["name"])]
    return f"{prefix}{max(used) + 1 if used else (1 if round_k else 0)}"


# ---------------------------------------------------------------- acceptance

def decide(cmp, old, new, cfg):
    """Apply plan.md step 6 to a digest.compare_batches result; old/new are the digest_batch dicts."""
    status = {}
    for side, b in (("a", old), ("b", new)):
        for e in b["episodes"]:
            o = e["outcome"]
            # an episode the executor left because the model API failed (credits, outages) says nothing about the notes
            failed_api = str(o.get("end_reason") or "").startswith("error")
            status[(side, e["ref"])] = "api_error" if failed_api else o["status"]
    tokens = {}
    for side, b in (("a", old), ("b", new)):
        for e in b["episodes"]:
            o = e["outcome"]
            tokens[(side, e["ref"])] = (o["prompt_tokens"] or 0) + (o["completion_tokens"] or 0)
    valid = [p for p in cmp["pairs"]
             if status.get(("a", p["a"])) == "completed" and status.get(("b", p["b"])) == "completed"]
    n = len(valid)
    out = {"pairs": cmp["n_pairs"], "valid_pairs": n,
           "invalid_pairs": [p["layout"] for p in cmp["pairs"] if p not in valid]}
    if n == 0:
        return {**out, "accept": False, "gain": False, "reason": "no valid pairs"}
    score_old = sum(p["score_a"] for p in valid) / n
    score_new = sum(p["score_b"] for p in valid) / n
    wins_old = sum(p["success_a"] for p in valid)
    wins_new = sum(p["success_b"] for p in valid)
    tok_old = sum(tokens.get(("a", p["a"]), 0) for p in valid)
    tok_new = sum(tokens.get(("b", p["b"]), 0) for p in valid)
    saving = (1 - tok_new / tok_old) if tok_old else 0.0
    out.update({"score_old": round(score_old, 2), "score_new": round(score_new, 2), "wins_old": wins_old,
                "wins_new": wins_new, "tokens_old": tok_old, "tokens_new": tok_new,
                "token_saving": round(saving, 3), "success_sign_test_p": cmp["summary"]["success"]["sign_test_p"],
                "score_sign_test_p": cmp["summary"]["score"]["sign_test_p"]})
    if n < cfg["min_pairs"]:
        return {**out, "accept": False, "gain": False, "invalid": True,
                "reason": f"only {n} valid pairs (< {cfg['min_pairs']}): rerun the missing layouts"}
    gain = score_new - score_old
    if gain > 0 and gain >= cfg["min_score_gain"]:
        return {**out, "accept": True, "gain": True, "reason": f"mean score {score_old:.1f} -> {score_new:.1f} (+{gain:.1f})"}
    return {**out, "accept": False, "gain": False,
            "reason": f"mean score {score_old:.1f} -> {score_new:.1f}: needs more than 0 and at least "
                      f"+{cfg['min_score_gain']:g}"}


# ---------------------------------------------------------------- inputs for the driver

def target_rows(task):
    try:
        lines = TARGETS.read_text().splitlines()
    except OSError:
        return "(target table not found)"
    out, header = [], None
    for i, line in enumerate(lines):
        if line.startswith("| 任务 |") or line.startswith("| task |"):
            header = lines[i:i + 2]
        if line.startswith(f"| {task} |") and header and not out:
            out = ["Source: targets table", "", *header, line]
    return "\n".join(out) or f"(no row for {task})"


VERDICTS = {"accept": "采纳", "reject": "不采纳", "invalid": "无效（需重跑）", "guard_fail": "guard 拒绝",
            "no_change": "没有改动", "driver_error": "驱动出错", "dry_run": "演练"}


def index_markdown(task, versions, ledger, state):
    """INDEX.md of runs/opt/<task>/ (Chinese: it is for the lead)."""
    def short(path):
        return (path or "-").split(f"opt/{task}/", 1)[-1]

    lines = [f"# {task}", "",
             "自动生成，不要手改。批次目录：<版本>/<用途>/s<种子>/，train = 训练布局（种子 0），val = 验证布局"
             "（种子 1）。每个批次里的 BATCH.json、每个版本里的 VERSION.json 是给程序看的。", "",
             "## 版本", "", "| 版本 | 来源 | 内容指纹 | 登记时间 |", "|---|---|---|---|"]
    for v in sorted(versions, key=lambda v: str(v.get("created"))):
        origin = v.get("origin") or ""
        origin = "起始版本" if origin == "base" else origin.replace("round ", "第 ").replace(" candidate", " 轮的改动")
        lines.append(f"| {v.get('name')} | {origin} | {str(v.get('digest'))[:8]} | {str(v.get('created'))[:16].replace('T', ' ')} |")
    lines += ["", "## 各轮", "",
              "| 轮 | 基线 → 候选 | 训练批 | 训练成绩 | 验证批（旧 / 新） | 验证平均分 旧 → 新 | 结论 |",
              "|---|---|---|---|---|---|---|"]
    rows = list(ledger)
    if state.get("phase") not in (None, "done"):
        rows.append({**state, "verdict": None})
    for r in rows:
        t = r.get("train_summary") or {}
        trained = f"{t['successes']}/{t['episodes']}，平均 {t['mean_score']:g}" if t.get("episodes") else "-"
        d = r.get("decision") or {}
        score = f"{d['score_old']:g} → {d['score_new']:g}" if d.get("score_old") is not None else "-"
        verdict = VERDICTS.get(r["verdict"], r["verdict"]) if r.get("verdict") else f"进行中（{r.get('phase')}）"
        lines.append(f"| {r.get('round')} | {r.get('base_version') or '-'} → {r.get('new_version') or '-'} | "
                     f"{short(r.get('train_batch'))} | {trained} | {short(r.get('val_old_batch'))} / "
                     f"{short(r.get('val_new_batch'))} | {score} | {verdict} |")
    return "\n".join(lines) + "\n"


def history_markdown(ledger):
    if not ledger:
        return "No earlier rounds.\n"
    lines = ["# Earlier rounds (validation shown only as aggregates)", ""]
    for r in ledger:
        v = r.get("decision") or {}
        lines.append(f"## Round {r['round']}: {r['verdict']}" + (" (dry run)" if r.get("dry_run") else ""))
        prop = r.get("proposal") or {}
        lines.append(f"- change: {prop.get('summary', '-')}")
        if r.get("lead_hint"):
            lines.append("- this round had a note from the lead (inputs/lead_hint.md)")
        for h in prop.get("hypotheses") or []:
            lines.append(f"- hypothesis {h.get('id')}: {h.get('change')} -> expect {h.get('expect')}")
        if v.get("score_old") is not None:
            lines.append(f"- validation: mean score {v['score_old']} -> {v['score_new']}, successes {v['wins_old']} -> "
                         f"{v['wins_new']} of {v['valid_pairs']}, tokens {v['token_saving']:+.0%} saved; {v.get('reason')}")
        elif v.get("reason"):
            lines.append(f"- {v['reason']}")
        if r.get("guard_problems"):
            lines.append(f"- guard: {len(r['guard_problems'])} problem(s), e.g. {r['guard_problems'][0]}")
        lines.append("")
    return "\n".join(lines)


def round_message(task, k, wd, inputs, cfg, writable):
    hint = ("\n- lead_hint.md: a note from the lead (the human who runs this project) for this round: a diagnosis"
            "\n  and directions. Read it first, weigh it against the logs, follow it unless they contradict it."
            if (Path(inputs) / LEAD_HINT).exists() else "")
    target_line = "\n- target.md: score targets for this task." if TARGETS.exists() else ""
    return f"""Task: {task}
Round: {k}

Your working copy of the repository is the current directory ({wd}); edit files there.
Round inputs (read only): {inputs}/
- digest.md: this round's training episodes (seed 0, layouts {cfg['layouts']}) with the current notes and tools.
  Episode refs in it are paths under {inputs}/runs/ (events.jsonl, agent/transcript.jsonl, prompt.md;
  obs/ images for failed episodes).
- history.md: earlier rounds of this task.{target_line}{hint}
Read in the repository: notes/handbook.md, notes/tasks/{task}.md (if present),
optimizer/{task}/open.md (if present), robo/client.py (the Robo docstring is the primitive reference),
tools/, and robo/prompt.py (the executor's fixed instructions).

You may write only: {', '.join(writable)}.
{'Budget: at most ' + str(cfg['driver_max_turns']) + ' turns. ' if cfg['driver_max_turns'] else ''}Follow the instructions, then end with the proposal.
"""


def parse_proposal(text):
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text or "", re.S)
    for block in reversed(blocks):
        try:
            return json.loads(block)
        except ValueError:
            continue
    return {"summary": "(no JSON block in the proposal)", "parse_error": True}


# ---------------------------------------------------------------- the round

class Round:
    def __init__(self, task, cfg, remote, driver="api", state_root=STATE, dry=False, launch=False,
                 auto_merge=False, local_runs=None, out=print):
        self.task, self.cfg, self.remote, self.driver = task, cfg, remote, driver
        self.root = Path(state_root) / task
        self.dry, self.launch_ok, self.auto_merge = dry, launch, auto_merge
        self.local_runs = Path(local_runs) if local_runs else None
        self.say = out
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = read_json(self.root / "state.json") or {}
        # the ledger lives on the server (runs/opt/<task>/ledger.jsonl): a loop on another machine continues it
        self.sync_from_server(f"opt/{task}/ledger.jsonl", self.root / "ledger.jsonl")

    # -- bookkeeping

    def sync_from_server(self, rel, local):
        """Take the server's runs/<rel> when it has at least as many lines as the local copy."""
        if self.dry or self.local_runs:
            return
        try:
            text = self.remote.read_text(rel)
        except RemoteError as exc:
            self.say(f"[loop] warning: could not read {rel} from the server: {exc}")
            return
        mine = Path(local).read_text() if Path(local).exists() else ""
        if text is not None and text != mine and len(text.splitlines()) >= len(mine.splitlines()):
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            Path(local).write_text(text)

    def sync_to_server(self, local, rel):
        if self.dry or self.local_runs or not Path(local).exists():
            return
        self.remote.write_file(rel, Path(local).read_text())

    @property
    def ledger(self):
        path = self.root / "ledger.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def save(self):
        write_json(self.root / "state.json", self.state)

    def rdir(self):
        return self.root / f"r{self.state['round']}"

    def stopped(self):
        """stop_after rounds in a row without gain; invalid runs do not count."""
        streak = 0
        for r in reversed(self.ledger):
            if r.get("gain"):
                break
            if r.get("verdict") in ("reject", "guard_fail", "no_change", "driver_error"):
                streak += 1
        return streak >= self.cfg["stop_after"]

    # -- phases

    def start(self, base=None, branch=None):
        k = len(self.ledger) + 1
        rd = self.root / f"r{k}"
        if rd.exists():
            shutil.rmtree(rd)
        rd.mkdir(parents=True)
        base = base or git(REPO, "rev-parse", "HEAD")
        wd = rd / "wt"
        subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", str(REPO), str(wd)], check=True)
        git(wd, "checkout", "--quiet", "--detach", base)
        server_head = self.remote.head() if not self.local_runs else "local00"
        base_digest = build_overlay(wd, self.task, rd / "overlay_base")
        self.state = {"round": k, "phase": "train", "started": now(), "base": base,
                      "layouts": self.cfg["layouts"],
                      "base_branch": branch or git(REPO, "rev-parse", "--abbrev-ref", "HEAD"),
                      "server_head": server_head, "base_overlay": base_digest,
                      "base_version": self.register_version(base_digest, rd / "overlay_base", None),
                      "train_batch": None, "val_old_batch": None, "val_new_batch": None}
        local_head = git(REPO, "rev-parse", "HEAD")
        if not self.local_runs and server_head != local_head:
            self.state["warning"] = (f"server checkout {server_head[:7]} != local HEAD {local_head[:7]}: the robo code "
                                     "that runs is the server's; push first if that is not intended")
            self.say("[loop] warning: " + self.state["warning"])
        self.save()
        self.say(f"[loop] {self.task} round {k}: base {base[:7]}, server {server_head[:7]}, "
                 f"version {self.state['base_version']} (overlay {base_digest[:8]})")

    # -- versions and batches (named for people, found by their manifests)

    def versions(self):
        if self.dry or self.local_runs:
            return read_json(self.root / "versions.json", [])
        return self.remote.versions(self.task)

    def register_version(self, digest, overlay_dir, round_k):
        """The readable name of this overlay (registering it the first time it is seen)."""
        known = self.versions()
        name = version_name(digest, known, round_k)
        if any(v["name"] == name for v in known):
            return name
        entry = {"name": name, "task": self.task, "digest": digest, "created": now(),
                 "origin": f"round {round_k} candidate" if round_k else "base",
                 "files": read_json(Path(overlay_dir) / "OVERLAY.json", {}).get("files")}
        if self.dry or self.local_runs:
            write_json(self.root / "versions.json", known + [entry])
        else:
            self.remote.write_file(f"opt/{self.task}/{name}/VERSION.json", json.dumps(entry, indent=1) + "\n")
        return name

    def write_index(self):
        """runs/opt/<task>/INDEX.md, for people: the versions and one line per round."""
        if self.dry or self.local_runs:
            return
        self.remote.write_file(f"opt/{self.task}/INDEX.md", index_markdown(self.task, self.versions(), self.ledger,
                                                                           self.state))

    def resolve_batch(self, role, seed, overlay_digest, version, replicate=1):
        """state[role]: an existing batch of this version on these layouts, else a new path."""
        code = self.remote.head()
        ident = identity(self.task, code, overlay_digest, seed, self.cfg["layouts"],
                         self.cfg["executor_max_turns"], replicate)
        known = self.remote.batches(self.task)
        found = [b["path"] for b in known if same_batch(b, ident)]
        path = found[0] if found else batch_path(self.task, version, seed, {(b["path"], b.get("seed")) for b in known},
                                                 replicate)
        self.state[role], self.state[role + "_identity"] = path, ident
        return path

    def ensure_batch(self, role, seed, overlay_dir, overlay_digest, version, gpu_pool, replicate=1):
        """Status of the batch in state[role], launching it when absent and allowed.
        Returns 'done', 'running', 'waiting' or 'failed:..'."""
        batch = self.state.get(role)
        st = self.remote.batch_status(batch, seed, self.task) if batch else "absent"
        if st != "absent":
            return st
        batch = self.resolve_batch(role, seed, overlay_digest, version, replicate)  # with the code it will run
        st = self.remote.batch_status(batch, seed, self.task)
        if st != "absent":
            return st
        target = self.remote.push_overlay(overlay_dir, overlay_digest) if self.launch_ok else \
            f"{self.remote.overlays}/{overlay_digest}"
        if not self.launch_ok:
            self.say(f"[loop] waiting: batch {batch} seed {seed} not run. To launch (needs --launch, which also "
                     f"copies {overlay_dir} to {target}):\n"
                     f"  HPP_OVERLAY={target} SEED={seed} GPU=<g> bash batch/run.sh {batch} {self.cfg['layouts']} {self.task}")
            return "waiting"
        if not gpu_pool:
            self.say(f"[loop] waiting: no free GPU for {batch} seed {seed}")
            return "waiting"
        gpu = gpu_pool.pop(0)
        self.remote.launch(batch, seed, self.task, gpu, target, self.cfg["layouts"], self.cfg["executor_max_turns"],
                           identity={**self.state[role + "_identity"], "round": self.state["round"], "role": role,
                                     "version": version, "launched": now()})
        self.say(f"[loop] launched {batch} seed {seed} on GPU {gpu}")
        self.write_index()
        return "running"

    def budget_ok(self, n_batches):
        per_ep = self.state.get("episode_usd") or self.cfg["default_episode_usd"]
        estimate = n_batches * self.cfg["episodes_per_batch"] * per_ep
        if estimate > self.cfg["max_round_usd"]:
            self.say(f"[loop] refused: {n_batches} batch(es) ~${estimate:.0f} > max_round_usd ${self.cfg['max_round_usd']}")
            return False
        return True

    def pull(self, batch, seed, dest):
        """Episodes of the task from batch/seed into dest (or from --local-runs); returns dest/<task> parent."""
        dest = Path(dest)
        if self.local_runs:
            src = self.local_runs / batch / f"s{seed}"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest, ignore=shutil.ignore_patterns("video_*.mp4", "*.sock"))
            return dest
        self.remote.pull_batch(batch, seed, self.task, dest)
        failed = []
        task_dir = dest / self.task
        if task_dir.is_dir():
            for ep_dir in dg.episode_dirs(task_dir):
                m = read_json(ep_dir / "meta.json", {})
                if not m.get("success"):
                    failed.append(f"{self.task}/{ep_dir.name}")
        if failed:
            self.remote.pull_batch(batch, seed, self.task, dest, obs_for=failed)
        return dest

    def phase_train(self):
        if self.local_runs:
            self.state["phase"] = "digest"
            return True
        if not self.budget_ok(1):
            return False
        pool = self.remote.free_gpus(self.cfg["gpus"], self.cfg["gpu_max_used_mib"], self.cfg["gpu_batches"]) if self.launch_ok else []
        st = self.ensure_batch("train_batch", self.cfg["train_seed"], self.rdir() / "overlay_base",
                               self.state["base_overlay"], self.state["base_version"], pool)
        if st == "done" or st.startswith("failed"):
            self.state["train_status"] = st
            self.state["phase"] = "digest"
            return True
        return False

    def phase_digest(self):
        rd = self.rdir()
        inputs = rd / "inputs"
        runs = self.pull(self.state["train_batch"], self.cfg["train_seed"], inputs / "runs")
        b = dg.digest_batch(runs)
        if not b["episodes"]:
            self.say(f"[loop] no episodes of {self.task} in {self.state['train_batch']}")
            return False
        write_json(inputs / "digest.json", b)
        (inputs / "digest.md").write_text(dg.batch_markdown(b, with_episodes=True))
        (inputs / "history.md").write_text(history_markdown(self.ledger))
        if TARGETS.exists():
            (inputs / "target.md").write_text(target_rows(self.task) + "\n")
        t = b["tasks"].get(self.task) or {}
        cost = (t.get("cost_usd") or {}).get("mean")
        if cost:
            self.state["episode_usd"] = cost
        self.state["train_summary"] = {k: t.get(k) for k in ("episodes", "successes", "mean_score")}
        self.state["phase"] = "propose"
        self.write_index()
        self.say(f"[loop] digest: {self.state['train_summary']}")
        return True

    def run_driver(self, message, log_name):
        rd, wd = self.rdir(), self.rdir() / "wt"
        req = DriverRequest(workdir=wd, system=INSTRUCTIONS.read_text(), prompt=message,
                            writable=guard.writable_patterns(self.task), read_dirs=[rd / "inputs"],
                            log_dir=rd / log_name, model=self.cfg["driver_model"], effort=self.cfg["driver_effort"],
                            max_turns=self.cfg["driver_max_turns"], max_wall_s=self.cfg["driver_max_wall_s"],
                            max_usd=self.cfg["driver_max_usd"])
        (rd / "prompt.md").write_text(message)
        res = get_driver(self.driver)(req)
        return res

    def phase_propose(self):
        rd, wd = self.rdir(), self.rdir() / "wt"
        writable = guard.writable_patterns(self.task)
        message = round_message(self.task, self.state["round"], wd, rd / "inputs", self.cfg, writable)
        self.state["lead_hint"] = (rd / "inputs" / LEAD_HINT).exists()
        res = self.run_driver(message, "driver")
        usage = [{"pass": 0, "driver": self.driver, "effort": self.cfg["driver_effort"], "ok": res.ok, "turns": res.turns, "wall_s": round(res.wall_s, 1),
                  "cost_usd": res.cost_usd, "stop": res.stop_reason, "error": res.error[:500]}]
        problems, changes = guard.check(wd, self.state["base"], self.task, REPO)
        passes = 0
        # edits outside the allowed paths end the round at once; content problems get a repair pass
        while (problems and passes < self.cfg["repair_passes"] and res.ok
               and not any(guard.PATH_PROBLEM in p for p in problems)):
            passes += 1
            fix = (message + "\n\nThe guard rejected your edits:\n" + "\n".join(f"- {p}" for p in problems) +
                   "\nFix exactly these problems (undo edits outside the allowed files), then end with the proposal again.")
            res = self.run_driver(fix, f"driver_repair{passes}")
            usage.append({"pass": passes, "driver": self.driver, "effort": self.cfg["driver_effort"], "ok": res.ok, "turns": res.turns,
                          "wall_s": round(res.wall_s, 1), "cost_usd": res.cost_usd, "stop": res.stop_reason,
                          "error": res.error[:500]})
            problems, changes = guard.check(wd, self.state["base"], self.task, REPO)
        proposal = parse_proposal(res.final_text)
        (rd / "proposal.md").write_text(res.final_text or "")
        write_json(rd / "proposal.json", proposal)
        diff = git(wd, "diff", "--cached", self.state["base"], check=False)
        (rd / "diff.patch").write_text(diff + "\n")
        write_json(rd / "guard.json", {"problems": problems, "changes": changes})
        self.state.update({"driver_usage": usage, "proposal": proposal, "changes": changes,
                           "diff_stat": git(wd, "diff", "--cached", "--stat", self.state["base"], check=False)})
        if not res.ok and not changes:
            return self.finish("driver_error", {"reason": usage[-1]["error"] or usage[-1]["stop"]})
        if problems:
            self.state["guard_problems"] = problems
            return self.finish("guard_fail", {"reason": f"{len(problems)} guard problem(s) after {passes} repair pass(es)"})
        if not changes:
            return self.finish("no_change", {"reason": proposal.get("summary", "no edits")})
        self.state["new_overlay"] = build_overlay(wd, self.task, rd / "overlay_new")
        self.state["val_new_batch"] = None
        if self.state["new_overlay"] == self.state["base_overlay"]:
            return self.finish("no_change", {"reason": "edits do not change what the executor sees (optimizer/ only)"})
        self.state["new_version"] = self.register_version(self.state["new_overlay"], rd / "overlay_new",
                                                          self.state["round"])
        self.state["phase"] = "validate"
        self.say(f"[loop] proposal ({self.state['new_version']}): {proposal.get('summary')}\n{self.state['diff_stat']}")
        return True

    def phase_validate(self):
        rd = self.rdir()
        if self.local_runs or self.dry:
            self.say("[loop] dry run: would launch (if absent):")
            for version, ov in ((self.state["base_version"], self.state["base_overlay"]),
                                (self.state.get("new_version"), self.state["new_overlay"])):
                batch = f"opt/{self.task}/{version}/{SPLITS[self.cfg['val_seed']]}"
                self.say(f"  HPP_OVERLAY={self.remote.overlays}/{ov} SEED={self.cfg['val_seed']} GPU=<g> "
                         f"bash batch/run.sh {batch} {self.cfg['layouts']} {self.task}")
            self.state["phase"] = "decide"
            return True
        pool = self.remote.free_gpus(self.cfg["gpus"], self.cfg["gpu_max_used_mib"], self.cfg["gpu_batches"]) if self.launch_ok else []
        todo = [b for b in (self.state.get("val_old_batch"), self.state.get("val_new_batch"))
                if not b or self.remote.batch_status(b, self.cfg["val_seed"], self.task) == "absent"]
        if todo and not self.budget_ok(len(todo)):
            return False
        st_old = self.ensure_batch("val_old_batch", self.cfg["val_seed"], rd / "overlay_base",
                                   self.state["base_overlay"], self.state["base_version"], pool)
        st_new = self.ensure_batch("val_new_batch", self.cfg["val_seed"], rd / "overlay_new",
                                   self.state["new_overlay"], self.state["new_version"], pool)
        done = lambda s: s == "done" or s.startswith("failed")
        if done(st_old) and done(st_new):
            self.state["phase"] = "decide"
            return True
        return False

    def overlay_applied(self, runs, overlay_dir):
        """True if episodes ran with overlay_dir (meta.json overlay hash matches, and any task notes appear in prompt.md)."""
        task_dir = Path(runs) / self.task
        eps = dg.episode_dirs(task_dir) if task_dir.is_dir() else []
        if not eps:
            return False
        expected = (read_json(Path(overlay_dir) / "OVERLAY.json") or {}).get("digest")
        if expected:
            metas = [read_json(d / "meta.json") or {} for d in eps]
            if not all(m.get("overlay") == expected for m in metas):
                return False
        notes = Path(overlay_dir) / "notes" / "tasks" / f"{self.task}.md"
        if notes.is_file():
            lines = [l.strip() for l in notes.read_text().splitlines() if l.strip() and not l.startswith("#")]
            prompts = [d / "prompt.md" for d in eps if (d / "prompt.md").is_file()]
            if not prompts or not all(all(l in p.read_text() for l in lines) for p in prompts):
                return False
        return True

    def phase_decide(self, val_old=None, val_new=None):
        rd = self.rdir()
        old_batch, new_batch = val_old or self.state["val_old_batch"], val_new or self.state["val_new_batch"]
        seed = self.state.get("val_seed_override", self.cfg["val_seed"])
        old_runs = self.pull(old_batch, seed, rd / "val_old")
        new_runs = self.pull(new_batch, seed, rd / "val_new")
        if not (self.dry or self.local_runs):
            for runs, ov in ((old_runs, rd / "overlay_base"), (new_runs, rd / "overlay_new")):
                if not self.overlay_applied(runs, ov):
                    return self.finish("invalid", {"reason": f"{runs.name}: episodes did not run with the overlay "
                                                             "(HPP_OVERLAY not honoured?)"})
        old, new = dg.digest_batch(old_runs), dg.digest_batch(new_runs)
        cmp = dg.compare_batches(old, new)
        write_json(rd / "compare.json", cmp)
        (rd / "compare.md").write_text(dg.compare_markdown(cmp))
        decision = decide(cmp, old, new, self.cfg)
        verdict = "accept" if decision["accept"] else "invalid" if decision.get("invalid") else "reject"
        return self.finish(verdict, decision)

    def finish(self, verdict, decision):
        rd, wd = self.rdir(), self.rdir() / "wt"
        self.state["phase"] = "done"
        keep = verdict == "accept" or (verdict == "no_change" and self.state.get("changes"))  # optimizer/ files only
        if keep and not self.dry:
            branch = f"opt/{self.task}/r{self.state['round']}"
            git(wd, "checkout", "--quiet", "-b", branch)
            git(wd, "-c", "user.name=hpp-optimizer", "-c", "user.email=", "commit", "--quiet", "-m",
                f"Optimizer {self.task} round {self.state['round']}: {self.state['proposal'].get('summary', '')}\n\n"
                f"{'Validation' if verdict == 'accept' else 'Not validated'}: {decision['reason']}")
            self.state["candidate_commit"] = git(wd, "rev-parse", "HEAD")
            merge = [["git", "-C", str(REPO), "fetch", "--quiet", str(wd), f"{branch}:{branch}"],
                     ["git", "-C", str(REPO), "merge", "--no-ff", "--no-edit", branch]]
            if self.auto_merge:
                for cmd in merge:
                    subprocess.run(cmd, check=True)
                self.state["merged"] = True
            else:
                self.say(f"[loop] {verdict}: commit {self.state['candidate_commit'][:7]} on {branch}; to merge:\n  "
                         + "\n  ".join(" ".join(c) for c in merge))
        record = {"round": self.state["round"], "task": self.task, "started": self.state.get("started"), "ended": now(),
                  "dry_run": self.dry, "driver": self.driver, "base": self.state.get("base"),
                  "server_head": self.state.get("server_head"), "base_overlay": self.state.get("base_overlay"),
                  "new_overlay": self.state.get("new_overlay"), "base_version": self.state.get("base_version"),
                  "new_version": self.state.get("new_version"), "train_batch": self.state.get("train_batch"),
                  "val_old_batch": self.state.get("val_old_batch"), "val_new_batch": self.state.get("val_new_batch"),
                  "train_summary": self.state.get("train_summary"), "driver_usage": self.state.get("driver_usage"),
                  "changes": self.state.get("changes"), "diff_stat": self.state.get("diff_stat"),
                  "proposal": self.state.get("proposal"), "guard_problems": self.state.get("guard_problems"), "lead_hint": self.state.get("lead_hint", False),
                  "decision": decision, "verdict": verdict, "gain": verdict == "accept",
                  "candidate_commit": self.state.get("candidate_commit"), "merged": self.state.get("merged", False)}
        write_json(rd / "verdict.json", record)
        with open(self.root / "ledger.jsonl", "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        self.sync_to_server(self.root / "ledger.jsonl", f"opt/{self.task}/ledger.jsonl")
        self.save()
        self.write_index()
        if not self.dry:  # handbook candidates and this round's physical events: runs/opt/_shared/ on the server
            local = shared.shared_dir(self.root.parent)
            self.sync_from_server(f"opt/_shared/{shared.CANDIDATES}", local / shared.CANDIDATES)
            shared.record_round(self.root.parent, self.task, self.state["round"], self.state.get("proposal") or {},
                                read_json(rd / "inputs" / "digest.json", {}))
            for name in (shared.CANDIDATES, shared.MARKDOWN):
                self.sync_to_server(local / name, f"opt/_shared/{name}")
        self.say(f"[loop] {self.task} round {self.state['round']}: {verdict} ({decision.get('reason')})")
        return False

    # -- driver of the phases

    def step(self):
        """Advance as far as possible; returns the phase it stopped in."""
        if self.state.get("phase") not in (None, "done") and self.state.get("layouts", "0-9") != self.cfg["layouts"]:
            raise SystemExit(f"round {self.state['round']} uses layouts={self.state.get('layouts', '0-9')}; "
                             f"cannot resume it with layouts={self.cfg['layouts']}")
        if self.state.get("phase") in (None, "done"):
            if self.stopped():
                self.say(f"[loop] {self.task}: stopped ({self.cfg['stop_after']} rounds without gain)")
                return "stopped"
            last = self.ledger[-1] if self.ledger else None
            base = None
            if last and not last.get("gain"):
                base = last.get("base")  # a rejected round keeps the base: B0 and V_old are reused
            elif last and last.get("candidate_commit") and not last.get("dry_run"):
                merged = subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor",
                                         last["candidate_commit"], "HEAD"]).returncode == 0
                if not merged:
                    self.say(f"[loop] round {last['round']} was accepted but {last['candidate_commit'][:7]} is not in "
                             f"HEAD yet: merge it (or run with --auto-merge) before the next round")
                    return "waiting_merge"
            self.start(base=base)
        phases = {"train": self.phase_train, "digest": self.phase_digest, "propose": self.phase_propose,
                  "validate": self.phase_validate, "decide": self.phase_decide}
        while self.state.get("phase") in phases:
            before = self.state["phase"]
            moved = phases[before]()
            self.save()
            if not moved or self.state["phase"] == before:
                break
        return self.state["phase"]


# ---------------------------------------------------------------- CLI

def parse_set(items):
    cfg = dict(CONFIG)
    for item in items or []:
        key, _, value = item.partition("=")
        if key not in cfg:
            raise SystemExit(f"unknown setting {key}")
        cfg[key] = value if key == "layouts" else json.loads(value) if value[:1] in "[{0123456789-tfn" else value
    layouts = cfg["layouts"]
    match = re.fullmatch(r"0(?:-([0-9]+))?", layouts) if isinstance(layouts, str) else None
    if not match:
        raise SystemExit(f"layouts must be 0 or a range starting at 0, like 0-9: {layouts!r}")
    n_layouts = int(match.group(1) or 0) + 1
    if not isinstance(cfg["min_pairs"], int) or cfg["min_pairs"] < 1:
        raise SystemExit("min_pairs must be a positive integer")
    if cfg["min_pairs"] > n_layouts:
        raise SystemExit(f"min_pairs={cfg['min_pairs']} exceeds {n_layouts} layouts in {layouts}")
    if cfg["executor_max_turns"] is not None and (not isinstance(cfg["executor_max_turns"], int)
                                                  or cfg["executor_max_turns"] < 1):
        raise SystemExit("executor_max_turns must be a positive integer")
    if not isinstance(cfg["episodes_per_batch"], int) or cfg["episodes_per_batch"] < n_layouts:
        raise SystemExit(f"episodes_per_batch must be at least {n_layouts} for layouts={layouts}")
    return cfg


def cmd_status(args):
    root = Path(args.state) / args.task
    state = read_json(root / "state.json", {})
    print(json.dumps({k: state.get(k) for k in ("round", "phase", "base", "train_batch", "val_old_batch",
                                                  "val_new_batch", "warning")}, indent=1))
    for line in (root / "ledger.jsonl").read_text().splitlines() if (root / "ledger.jsonl").exists() else []:
        r = json.loads(line)
        print(f"r{r['round']}: {r['verdict']} - {(r.get('decision') or {}).get('reason')}")


def cmd_step(args, repeat=False):
    cfg = parse_set(args.set)
    rnd = Round(args.task, cfg, Remote(), driver=args.driver or cfg["driver"], state_root=args.state,
                launch=args.launch, auto_merge=args.auto_merge)
    while True:
        phase = rnd.step()
        if not repeat or phase in ("stopped", "waiting_merge"):
            return
        if phase == "done":
            continue
        if not args.launch:
            return  # waiting for batches someone else has to launch
        time.sleep(cfg["poll_s"])


def cmd_eval(args):
    """Run the task's current version (this round's base) on one seed's layouts, outside the round:
    e.g. a task already at full score on the training layouts, measured on the validation seed."""
    cfg = parse_set(args.set)
    rnd = Round(args.task, cfg, Remote(), launch=True)
    if not rnd.state.get("base_overlay"):
        raise SystemExit(f"{args.task}: no round yet (run step first)")
    pool = rnd.remote.free_gpus(cfg["gpus"], cfg["gpu_max_used_mib"], cfg["gpu_batches"])
    role = f"eval_s{args.seed}"
    st = rnd.ensure_batch(role, args.seed, rnd.rdir() / "overlay_base", rnd.state["base_overlay"],
                          rnd.state["base_version"], pool)
    rnd.save()
    print(f"[loop] {args.task} {rnd.state['base_version']} on seed {args.seed}: {rnd.state.get(role)} {st}")


def cmd_dry_run(args):
    cfg = parse_set(args.set)
    state_root = Path(args.state if args.state != str(STATE) else STATE.parent / "outer-state-dry")
    rnd = Round(args.task, cfg, Remote(dry=True), driver=args.driver, state_root=state_root, dry=True,
                local_runs=args.local_runs)
    rnd.state = {}
    if args.train:
        seed = args.seed
        rnd.start()
        rnd.state.update({"train_batch": args.train, "phase": "digest"})
        rnd.cfg = dict(cfg, train_seed=seed, val_seed=seed)
        rnd.save()
    for phase in ("digest", "propose"):
        if rnd.state.get("phase") != phase:
            break
        getattr(rnd, f"phase_{phase}")()
        rnd.save()
    if rnd.state.get("phase") == "validate":
        rnd.phase_validate()
        if args.val_old and args.val_new:
            rnd.phase_decide(val_old=args.val_old, val_new=args.val_new)
        else:
            rnd.finish("dry_run", {"reason": "no stand-in validation batches given"})
    print(f"[loop] dry run state: {rnd.root}")
    print("[loop] remote commands that would run:\n  " + "\n  ".join(rnd.remote.log[-6:]))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m outer.loop", description="optimizer outer loop (plan.md step 6)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "step", "run", "eval", "dry-run"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True)
        p.add_argument("--state", default=str(STATE))
        p.add_argument("--set", action="append", help="override a CONFIG value, e.g. --set max_round_usd=40")
        if name == "eval":
            p.add_argument("--seed", type=int, required=True, help="layout seed (2, the test seed, is refused)")
        if name in ("step", "run"):
            p.add_argument("--driver", choices=["api", "mock"])
            p.add_argument("--launch", action="store_true", help="standing permission to launch simulator batches")
            p.add_argument("--auto-merge", action="store_true", help="merge accepted rounds into the current branch")
        if name == "dry-run":
            p.add_argument("--driver", choices=["api", "mock"], default="mock")
            p.add_argument("--train", required=True, help="existing batch to treat as the training batch")
            p.add_argument("--seed", type=int, default=0, help="seed dir of the existing batches (s0)")
            p.add_argument("--val-old")
            p.add_argument("--val-new")
            p.add_argument("--local-runs", help="read batches from this local dir instead of the server")
    args = ap.parse_args(argv)
    if args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "step":
        cmd_step(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "run":
        cmd_step(args, repeat=True)
    else:
        cmd_dry_run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
