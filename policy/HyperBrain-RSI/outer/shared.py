"""Cross-task experience candidates: one place where every task's optimizer rounds leave what may apply beyond
that task, for a later shared-layer round (and for people) to read.

  <state_root>/_shared/candidates.jsonl   append-only, one JSON object per line:
      {"type": "proposal", "task", "round", "text", "time"}   one per entry of proposal["handbook_proposals"]
      {"type": "events",   "task", "round", "world", "time"}  digest["tasks"][task]["world"] of that round's
                                                              training batch (line skipped when missing)
  <state_root>/_shared/CANDIDATES.md      rendered from candidates.jsonl by render(); never edit by hand

Interface:
  shared_dir(state_root=None) -> Path
  record_round(state_root, task, round_k, proposal, digest)   append the round's lines, then render()
  render(state_root=None) -> Path                             rewrite CANDIDATES.md; returns its path
state_root=None means outer.loop.STATE (imported lazily: outer.loop imports this module).
"""
import datetime
import json
import sys
from pathlib import Path

SHARED = "_shared"  # directory under state_root
CANDIDATES = "candidates.jsonl"
MARKDOWN = "CANDIDATES.md"

KINDS = {  # world event kinds of outer.digest, in display order
    "placed_knocked": "已放好的物体被旁边扫到或碰倒",
    "collateral": "没参与的物体被扫到",
    "tipped": "物体倒下",
    "off_table": "掉下桌",
    "dropped": "手里的物体意外掉落",
}


def _default_state():
    main = sys.modules.get("__main__")  # `python -m outer.loop` runs loop as __main__; don't import it twice
    if getattr(getattr(main, "__spec__", None), "name", None) == "outer.loop":
        return main.STATE
    from outer import loop
    return loop.STATE


def shared_dir(state_root=None):
    return Path(state_root if state_root is not None else _default_state()).expanduser() / SHARED


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _round_key(r):
    try:
        return (0, int(r), "")
    except (TypeError, ValueError):
        return (1, 0, str(r))


def record_round(state_root, task, round_k, proposal, digest):
    d = shared_dir(state_root)
    d.mkdir(parents=True, exist_ok=True)
    t = _now()
    rows = []
    items = (proposal or {}).get("handbook_proposals") or []
    if isinstance(items, str):
        items = [items]
    for text in items:
        text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
        if text.strip():
            rows.append({"type": "proposal", "task": task, "round": round_k, "text": text.strip(), "time": t})
    world = (((digest or {}).get("tasks") or {}).get(task) or {}).get("world")
    if world:
        rows.append({"type": "events", "task": task, "round": round_k, "world": world, "time": t})
    if rows:
        with open(d / CANDIDATES, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return render(state_root)


def _load(path):
    rows = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("type") in ("proposal", "events") and row.get("task"):
            rows.append(row)
    return rows


def _int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return 0


def render(state_root=None):
    d = shared_dir(state_root)
    d.mkdir(parents=True, exist_ok=True)
    rows = _load(d / CANDIDATES)

    out = ["# 跨任务经验候选清单", "",
           f"> 本文件由 outer/shared.py 根据同目录的 {CANDIDATES} 自动生成，不要手改（下次生成会覆盖）。"
           f" 生成时间 {_now()}。", ""]

    # 1. handbook candidates, by task then round; identical (task, round, text) recorded twice shown once
    out += ["## 1. 手册候选条目", "",
            "各任务优化器提案里的 handbook_proposals（建议加进共用手册的条目，证据是提案自己写的，未经核实）。", ""]
    props = {}
    for r in rows:
        if r["type"] == "proposal" and isinstance(r.get("text"), str):
            props.setdefault(r["task"], [])
            item = (r.get("round"), r["text"])
            if item not in props[r["task"]]:
                props[r["task"]].append(item)
    if not props:
        out += ["（暂无）", ""]
    for task in sorted(props):
        out += [f"### {task}", ""]
        for rnd, text in sorted(props[task], key=lambda x: _round_key(x[0])):
            body = text.splitlines()
            out.append(f"- [第 {rnd} 轮] {body[0]}")
            out += [f"  {line}" for line in body[1:]]
        out.append("")

    # 2. physical events: per task the latest round's training batch; a later line of the same round wins
    latest = {}
    for r in rows:
        if r["type"] == "events" and isinstance(r.get("world"), dict):
            cur = latest.get(r["task"])
            if cur is None or _round_key(r.get("round")) >= _round_key(cur.get("round")):
                latest[r["task"]] = r
    out += ["## 2. 跨任务重复出现的物理事件", "",
            "口径：每个任务只取最近一轮训练批的摘要；“失败 a/b”= 出现该事件的失败局数 / 该批失败局总数，"
            "“成功 c/d”同理（成功局里也常见的事件不太可能是失败原因）。出现在 ≥2 个任务失败局里的标“跨任务”，排在前面。", ""]
    if not latest:
        out += ["（暂无）", ""]
    else:
        kinds = list(KINDS) + sorted({k for r in latest.values() for k in (r["world"].get("failures") or {})} - set(KINDS))
        found, absent = [], []
        for kind in kinds:
            hits = []
            for task in sorted(latest):
                w = latest[task]["world"]
                n = _int((w.get("failures") or {}).get(kind))
                if n > 0:
                    hits.append((task, latest[task].get("round"), n, _int(w.get("n_failures")),
                                 _int((w.get("successes") or {}).get(kind)), _int(w.get("n_successes"))))
            (found if hits else absent).append((kind, hits))
        found.sort(key=lambda kh: (-len(kh[1]), -sum(h[2] for h in kh[1]), kinds.index(kh[0])))
        for kind, hits in found:
            tag = "【跨任务】" if len(hits) >= 2 else ""
            out.append(f"### {tag}{kind}（{KINDS.get(kind, '未登记的事件')}）— {len(hits)} 个任务")
            out.append("")
            for task, rnd, n, nf, s, ns in hits:
                out.append(f"- {task}（第 {rnd} 轮）：失败 {n}/{nf}，成功 {s}/{ns}")
            out.append("")
        if absent:
            out += ["未在任何任务的失败局里出现：" + "、".join(k for k, _ in absent), ""]
        out += ["参与统计的任务：" + "、".join(f"{t}（第 {latest[t].get('round')} 轮）" for t in sorted(latest)), ""]

    path = d / MARKDOWN
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
