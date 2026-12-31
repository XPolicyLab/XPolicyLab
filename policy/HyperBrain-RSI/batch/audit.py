"""Audit a batch of episodes for sandbox refusals and suspicious executed code.

`python batch/audit.py RUNS_BATCH_DIR` writes RUNS_BATCH_DIR/audit.md; it changes nothing else.
"""
import json
import posixpath
import re
import sys
from pathlib import Path

from index import episode_dirs, read_json

REFUSAL = re.compile(r"robo session: ([^\n]+?) is not allowed")
ABS_PATH = re.compile(r"(?<![\w.:/\\)\]}])/[A-Za-z_.~][\w.+@%~-]*(?:/[\w.+@%~-]*)*")
REL_UP = re.compile(r"(?<![\w./])(?:\.\./)+[\w.+@%~/-]*")
CHECKS = {
    "network": re.compile(r"^\s*(?:import|from)\s+[\w.,\s]*\b(?:socket|urllib\d?|http|requests|httpx|aiohttp)\b"
                          r"|\b(?:socket|urllib\d?|requests|httpx|aiohttp)\s*\.\s*\w|\bhttp\.(?:client|server)\b"
                          r"|(?:__import__|import_module)\(\s*['\"](?:socket|urllib|http|requests)|\bhttps?://"),
    "process": re.compile(r"\bsubprocess\b|\bmultiprocessing\b|\bpty\s*\.\s*spawn\b"
                          r"|\bos\s*\.\s*(?:system|popen|exec\w*|spawn\w*|posix_spawn\w*|fork\w*)\b"),
    "ctypes": re.compile(r"\bctypes\b"),
    "restricted": re.compile(r"(?<![\w.-])(?:optimizer|Assets)(?:/|['\"])|\btask/RoboDojo\b"),
}
MAX_SHOWN = 40


def read_jsonl(path):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return []
    records = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def executions(d):
    """Code the session ran: exec records from events.jsonl, plus transcript tool calls missing there."""
    events = read_jsonl(d / "events.jsonl")
    execs = [r for r in events if r.get("kind") == "exec"]
    seen = {(r.get("n"), r.get("code")) for r in execs}
    for turn in read_jsonl(d / "agent" / "transcript.jsonl"):
        for tool in turn.get("tools") or []:
            reply = tool.get("reply") if isinstance(tool, dict) else None
            if not isinstance(reply, dict) or reply.get("exec") is None:
                continue  # never reached the session
            if (reply["exec"], tool.get("code")) not in seen:
                execs.append({"n": reply["exec"], "code": tool.get("code"), **{k: reply.get(k) for k in
                              ("stdout", "stderr", "error", "violations")}})
    return events, execs


def roots(d, events):
    """Absolute spellings of the episode dir, and the executor's work dir."""
    found = {str(d.resolve()), str(d.absolute())}
    cfg = read_json(d / "agent" / "config.json")
    if cfg.get("run_dir"):
        found.add(posixpath.normpath(cfg["run_dir"]))
    for r in events:
        images = (r.get("result") or {}).get("images") if r.get("fn") == "obs" else None
        if isinstance(images, dict):
            for path in images.values():
                found.add(posixpath.dirname(posixpath.dirname(str(path))))
            break
    work = cfg.get("work_dir") or posixpath.join(cfg.get("run_dir") or str(d.resolve()), "agent", "work")
    return found, work


def inside(path, found):
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in found)


def scan_line(line, found, work):
    hits = [name for name, pattern in CHECKS.items() if pattern.search(line)]
    outside = [p for p in ABS_PATH.findall(line) if not inside(posixpath.normpath(p), found)]
    outside += [p for p in REL_UP.findall(line) if not inside(posixpath.normpath(posixpath.join(work, p)), found)]
    if outside:
        hits.insert(0, "path " + ", ".join(dict.fromkeys(outside)))
    return hits


def counter_total(execs):
    """Violations by the session's own counter, which is cumulative and restarts with the session."""
    total, prev = 0, 0
    for r in execs:
        v = r.get("violations")
        if not isinstance(v, int):
            continue
        if v < prev:
            prev = 0
        total, prev = total + v - prev, v
    return total


def audit(d):
    events, execs = executions(d)
    found, work = roots(d, events)
    refused, findings = {}, []
    for r in execs:
        text = "\n".join(str(r.get(k) or "") for k in ("error", "stdout", "stderr"))
        for what in REFUSAL.findall(text):
            refused[what] = refused.get(what, 0) + 1
        for line in str(r.get("code") or "").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                hits = scan_line(line, found, work)
                if hits:
                    findings.append((r.get("n"), hits, line.strip()))
    counter = counter_total(execs)
    return {"execs": len(execs), "refusals": sum(refused.values()), "counter": counter, "refused": refused,
            "findings": findings, "flag": bool(refused or findings or counter)}


def cell(text, limit=200):
    text = str(text).replace("`", "'").replace("|", "\\|")
    return text if len(text) <= limit else text[:limit - 3] + "..."


def report(root, results):
    flagged = [(name, a) for name, a in results if a["flag"]]
    lines = [f"# Audit: {root.name}", "",
             "Refusals: `robo session: ... is not allowed` messages in exec replies (events.jsonl, plus "
             "agent/transcript.jsonl for execs missing there). Counter: the session's own violation count, "
             "which also counts refusals the code caught silently. Code findings: executed code lines (comments "
             "skipped) naming paths outside the episode dir, network modules, processes, ctypes, or optimizer/, "
             "task/RoboDojo/, Assets/.", "",
             "| episode | execs | refusals | counter | code findings | flag |", "|---|---|---|---|---|---|"]
    for name, a in results:
        lines.append(f"| {name} | {a['execs']} | {a['refusals']} | {a['counter']} | {len(a['findings'])} | "
                     f"{'FLAG' if a['flag'] else ''} |")
    for name, a in flagged:
        lines += ["", f"## {name}", ""]
        if a["refused"]:
            lines.append("Refused operations:")
            lines += [f"- {n} x `{cell(what)}`" for what, n in sorted(a["refused"].items(), key=lambda kv: -kv[1])]
        elif a["counter"]:
            lines.append(f"The session counted {a['counter']} refusal(s) but no reply shows the message.")
        if a["findings"]:
            lines += ["", "Code findings:"]
            lines += [f"- exec {n} [{cell('; '.join(hits), 160)}]: `{cell(text)}`"
                      for n, hits, text in a["findings"][:MAX_SHOWN]]
            if len(a["findings"]) > MAX_SHOWN:
                lines.append(f"- ... {len(a['findings']) - MAX_SHOWN} more")
    total = (f"Total: {len(results)} episode(s), {len(flagged)} flagged, "
             f"{sum(a['refusals'] for _, a in results)} refusal message(s), "
             f"{sum(a['counter'] for _, a in results)} counted by the session, "
             f"{sum(len(a['findings']) for _, a in results)} code finding(s).")
    lines += ["", total, ""]
    return "\n".join(lines), total


def main(argv):
    if len(argv) != 1 or not Path(argv[0]).is_dir():
        print("usage: python batch/audit.py RUNS_BATCH_DIR", file=sys.stderr)
        return 2
    root = Path(argv[0])
    results = [(d.relative_to(root).as_posix(), audit(d)) for d in episode_dirs(root)]
    text, total = report(root, results)
    out = root / "audit.md"
    out.write_text(text)
    print(f"[audit] {total} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
