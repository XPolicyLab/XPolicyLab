"""The server side of the loop: launch batches, watch them, ship overlays, pull episode logs.

Everything goes through Remote.sh(script): plain `bash -c <script>` locally (default, HPP_SSH_HOST empty),
or `ssh <host> bash -c <script>` when HPP_SSH_HOST is set to a remote host.

- Layout: an optimizer batch is runs/opt/<task>/<version>/<split>/s<seed>/ (e.g. opt/stack_bowls/v0/train/s0,
  opt/stack_bowls/r1/val/s1): names for people. What a batch is, for the loop, is its BATCH.json there
  (task, code commit, overlay digest, seed, layouts, executor turn limit, replicate); a version's
  VERSION.json (runs/opt/<task>/<version>/) holds its overlay digest. Manual batches live in runs/dev/.
- launch(): writes BATCH.json, then `setsid nohup bash -c 'HPP_OVERLAY=<dir> SEED=s GPU=g bash batch/run.sh
  <batch> 0-9 <task>; echo EXIT=$?' > runs/<batch>/s<seed>/batch.out` in the server checkout; the batch is
  finished when that file holds EXIT= (batch/run.sh writes index.csv and audit.md before it exits).
- free_gpus(): batch slots, up to per_gpu batches per GPU (counted from the running batch/run.sh
  commands), on GPUs whose memory use is under a threshold (nvidia-smi).
- push_overlay(): the candidate's notes and tools, copied to <OVERLAYS>/<hash>/ (content-addressed,
  never overwritten).
- pull_batch(): tar over ssh of runs/<batch>/s<seed>/<task>/ without videos, the
  session socket and the executor's work dir; camera images (obs/) only for failed episodes.
Seed 2 (test) is refused here: the loop never launches or reads it.
"""
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_RUNS = REPO.parents[1] / "runs" / REPO.name
HOST = os.environ.get("HPP_SSH_HOST", "")
SERVER_REPO = os.environ.get("HPP_SERVER_REPO", str(REPO))
RUNS = os.environ.get("HPP_RUNS", str(DEFAULT_RUNS))
OVERLAYS = os.environ.get("HPP_OVERLAYS", str(DEFAULT_RUNS / "overlays"))
TEST_SEED = 2
PULL_EXCLUDES = ("video_*.mp4", "obs", "work", "*.sock")


class RemoteError(Exception):
    pass


def no_test_seed(seed):
    if int(seed) == TEST_SEED:
        raise RemoteError("seed 2 is the test set: the optimizer loop never runs or reads it")


class Remote:
    def __init__(self, host=HOST, repo=SERVER_REPO, runs=RUNS, overlays=OVERLAYS, dry=False):
        self.host, self.repo, self.runs, self.overlays, self.dry = host, repo, runs, overlays, dry
        self.log = []  # scripts run (and, when dry, not run)

    def argv(self, script):
        if self.host:
            return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", self.host, "bash -c " + shlex.quote(script)]
        return ["bash", "-c", script]

    def sh(self, script, check=True, stdin=None, binary=False):
        self.log.append(script)
        p = subprocess.run(self.argv(script), capture_output=True, input=stdin, text=not binary)
        if check and p.returncode != 0:
            err = p.stderr if not binary else p.stderr.decode("utf-8", "replace")
            raise RemoteError(f"exit {p.returncode}: {script[:200]}\n{err[-1000:]}")
        return p.stdout

    # ---- state ----

    def head(self):
        return self.sh(f"git -C {shlex.quote(self.repo)} rev-parse HEAD").strip()

    def out_file(self, batch, seed):
        return f"{self.runs}/{batch}/s{seed}/batch.out"

    def batch_status(self, batch, seed, task):
        """'done' (EXIT=0 or an index.csv without a .out), 'failed:<code>', 'running' or 'absent'."""
        no_test_seed(seed)
        out, index = self.out_file(batch, seed), f"{self.runs}/{batch}/s{seed}/index.csv"
        task_dir = f"{self.runs}/{batch}/s{seed}/{task}"
        script = (f"if [ -f {out} ]; then grep -ao 'EXIT=[0-9]*' {out} | tail -1 | grep . || echo RUNNING; "
                  f"elif [ -f {index} ] && [ -d {task_dir} ]; then echo EXIT=0; else echo ABSENT; fi")
        text = self.sh(script).strip().splitlines()
        last = text[-1] if text else "ABSENT"
        if last.startswith("EXIT="):
            code = last[5:]
            # run.sh exits 1 when an eval process failed; episodes may still be there: the digest decides
            return "done" if code == "0" else f"failed:{code}"
        return "absent" if last == "ABSENT" else "running"

    def manifests(self, pattern):
        """[(path relative to runs, parsed json)] of the files matching pattern (a glob under runs)."""
        text = self.sh(f"cd {shlex.quote(self.runs)} 2>/dev/null && for f in {pattern}; do "
                       f"[ -f \"$f\" ] && printf '%s\\t' \"$f\" && tr -d '\\n' < \"$f\" && echo; done; true")
        out = []
        for line in text.splitlines():
            path, _, body = line.partition("\t")
            try:
                out.append((path, json.loads(body)))
            except ValueError:
                continue
        return out

    def batches(self, task):
        """Every optimizer batch of task: dicts of its BATCH.json plus path (runs-relative, without s<seed>)."""
        return [{**b, "path": f.rsplit("/", 2)[0]} for f, b in self.manifests(f"opt/{task}/*/*/s*/BATCH.json")]

    def versions(self, task):
        """Every registered notes+tools version of task: dicts of its VERSION.json."""
        return [v for _, v in self.manifests(f"opt/{task}/*/VERSION.json")]

    def read_text(self, rel):
        """runs/<rel> as text, or None when it does not exist."""
        path = shlex.quote(f"{self.runs}/{rel}")
        text = self.sh(f"[ -f {path} ] && cat {path} || printf '__HPP_MISSING__'")
        return None if text == "__HPP_MISSING__" else text

    def write_file(self, rel, text):
        """Write text to runs/<rel> (creating its folder)."""
        path = f"{self.runs}/{rel}"
        if self.dry:
            self.log.append(f"[dry] write {path}")
            return path
        self.sh(f"mkdir -p {shlex.quote(os.path.dirname(path))} && cat > {shlex.quote(path)}", stdin=text)
        return path

    def free_gpus(self, gpus=(0, 1), max_used_mib=16000, per_gpu=2):
        """Slots for new batches, emptiest GPU first (a GPU with two free slots appears twice). A GPU takes up to
        per_gpu batches, counted from the running `GPU=<g> bash batch/run.sh` commands whoever launched them, and
        only while its memory use is at most max_used_mib (someone else's job)."""
        text = self.sh("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits; echo ---; ps -eo args")
        smi, _, ps = text.partition("---")
        used = {int(i): int(u) for i, u in (line.split(",") for line in smi.split("\n") if line.strip())}
        running = {g: 0 for g in gpus}
        for g in re.findall(r"\bGPU=(\d+) bash batch/run\.sh", ps):
            running[int(g)] = running.get(int(g), 0) + 1
        order = sorted(gpus, key=lambda g: (running[g], g))
        return [g for level in range(per_gpu) for g in order
                if running[g] <= level and used.get(g, max_used_mib + 1) <= max_used_mib]

    # ---- actions ----

    def push_overlay(self, local_dir, digest):
        """Copy local_dir (notes/, tools/) to <overlays>/<digest>/ unless it is already there."""
        target = f"{self.overlays}/{digest}"
        if self.dry:
            self.log.append(f"[dry] push overlay {local_dir} -> {target}")
            return target
        exists = self.sh(f"[ -f {target}/OVERLAY.json ] && echo yes || echo no").strip() == "yes"
        if not exists:
            # COPYFILE_DISABLE: macOS tar would add AppleDouble ._* files, and tools/<task>/._x.py is not Python
            tar = subprocess.run(["tar", "--no-xattrs", "-C", str(local_dir), "-cf", "-", "."], capture_output=True, check=True,
                                 env=dict(os.environ, COPYFILE_DISABLE="1")).stdout
            self.sh(f"mkdir -p {target}.tmp && tar -C {target}.tmp -xf - && mv {target}.tmp {target}",
                    stdin=tar, binary=True)
        return target

    def launch(self, batch, seed, task, gpu, overlay, layouts="0-9", max_turns=None, identity=None):
        no_test_seed(seed)
        turns = "" if max_turns is None else f"HPP_MAX_TURNS={int(max_turns)} "
        inner = (f"{turns}HPP_OVERLAY={shlex.quote(overlay)} SEED={int(seed)} GPU={int(gpu)} "
                 f"bash batch/run.sh {shlex.quote(batch)} {shlex.quote(layouts)} {shlex.quote(task)}; echo EXIT=$?")
        out = self.out_file(batch, seed)
        manifest = json.dumps({**(identity or {}), "gpu": int(gpu), "host": self.host or "local"}, indent=1)
        script = (f"cd {shlex.quote(self.repo)} && mkdir -p {shlex.quote(os.path.dirname(out))} && "
                  f"printf '%s\\n' {shlex.quote(manifest)} > {shlex.quote(os.path.dirname(out) + '/BATCH.json')} && "
                  f"(setsid nohup bash -c {shlex.quote(inner)} > {out} 2>&1 < /dev/null &) && echo launched")
        if self.dry:
            self.log.append("[dry] " + script)
            return script
        self.sh(script)
        return script

    def pull_batch(self, batch, seed, task, dest, obs_for=()):
        """Copy the batch's episodes of task into dest/<task>/ (plus index.csv); obs/ only for obs_for run dirs."""
        no_test_seed(seed)
        src = f"{self.runs}/{batch}/s{seed}"
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        excludes = " ".join(f"--exclude={shlex.quote(x)}" for x in PULL_EXCLUDES)
        data = self.sh(f"cd {shlex.quote(src)} && {TAR} {excludes} -cf - {shlex.quote(task)} "
                       f"$(ls index.csv audit.md 2>/dev/null){TAR_OK}", binary=True)
        subprocess.run(["tar", "-C", str(dest), "-xf", "-"], input=data, check=True)
        if obs_for:
            names = " ".join(shlex.quote(f"{r}/obs") for r in obs_for)
            data = self.sh(f"cd {shlex.quote(src)} && {TAR} -cf - {names}{TAR_OK}", binary=True)
            subprocess.run(["tar", "-C", str(dest), "-xf", "-"], input=data, check=True)
        return dest


# On shared filesystems (e.g. Ceph) a directory's size may lag writes briefly, so GNU tar warns
# "file changed as we read it" and exits 1 although every file is complete; BSD tar (macOS) has
# no --warning flag, so detect GNU tar at runtime.
TAR = "$(tar --version 2>/dev/null | grep -qi gnu && echo 'tar --warning=no-file-changed' || echo tar)"
TAR_OK = "; rc=$?; [ $rc -le 1 ]"


def overlay_manifest(path, digest, files):
    Path(path).write_text(json.dumps({"digest": digest, "files": files}, indent=1) + "\n")
