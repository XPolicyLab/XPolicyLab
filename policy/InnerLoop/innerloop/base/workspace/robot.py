"""Robot access from the Python workspace: execute action groups now, or dry-run one.

``execute(group)`` sends ONE action group (the fields of a group of ``submit_trajectory``: ``active_arms``, the
arm targets, ``grippers``, ``duration_s``, ``touch``) to the robot and returns when it has ended::

    {'ok': bool,                 # the group ran to its end (a guarded arm stopping at contact counts)
     'outcome': 'COMPLETE' | 'REPLAN' | 'REJECTED',
     'reason': str | None,       # why it was refused or interrupted
     'feedback': {...},          # arrival, gripper_events, contact, lost, grasp_missed, plan_step_cost,
                                 # reachable_instead (when a target was out of reach in its orientation)
     'observation_id': 'obs_NNNNN',  # taken when the motion ended
     'control_steps_remaining': int, ...}

``execute([g1, g2, ...])`` executes a chain: the groups one after another, each from where the one before ended,
and stops by itself after the first group that did not end as planned: refused, interrupted, a close that
missed (``grasp_missed``) or a held thing lost on the way (``lost``). It returns the result of the last group it
ran, with ``chain`` (per group: ok, outcome, reason, observation_id), ``executed`` (groups that moved) and
``stopped_at`` (index of the group the chain stopped after, or None when all ran as planned); ``ok`` is true only
when every group ran as planned.

After it returns, ``obs`` and ``geom`` default to the new observation, so the same code can measure the outcome
and decide the next motion. A refused or interrupted group is reported in the result, not raised.

``check(group)`` is the dry run of one group: feasibility and control-step cost from the current state; nothing
moves. Given a chain, it checks the first group (the others start where it would end).

Both talk to the planner process through files in ``robot/``; they work only while a ``run_python`` call runs.
"""
import json
import os
import time
from pathlib import Path

import geom as _geom
import observation_io as _obs

_DIR = Path.cwd() / "robot"


def _plain(value):
    """numpy scalars and arrays as plain JSON values."""
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _token():
    try:
        return json.loads((_DIR / "call.json").read_text())["token"]
    except (OSError, ValueError, KeyError):
        raise RuntimeError("robot access is not available here (it needs a running run_python call with motion "
                           "from code switched on)") from None


def _ask(kind, group, wait_s):
    if isinstance(group, dict) and "groups" in group:
        groups = group["groups"]
    elif isinstance(group, (list, tuple)):
        groups = list(group)
    else:
        groups = [group]
    token = _token()
    name = f"{time.time_ns():020d}"
    scratch = _DIR / f"tmp_{name}.json"
    scratch.write_text(json.dumps({"kind": kind, "groups": groups, "token": token}, default=_plain))
    os.replace(scratch, _DIR / f"req_{name}.json")
    answer = _DIR / f"ans_{name}.json"
    limit = time.monotonic() + float(wait_s)
    while time.monotonic() < limit:
        if answer.exists():
            return json.loads(answer.read_text())
        time.sleep(0.02)
    raise TimeoutError(f"no answer to robot.{kind} within {float(wait_s):g} s; the group may still be executing")


def _groups(group):
    if isinstance(group, dict) and "groups" in group:
        return list(group["groups"])
    if isinstance(group, (list, tuple)):
        return list(group)
    return [group]


def _execute_one(group, wait_s):
    result = _ask("execute", group, wait_s)
    new = result.get("observation_id")
    if new:
        _obs.configure(f"observations/{new}/manifest.json")
        _geom.configure(f"observations/{new}/observation.json")
    # A refused group never ran: it has no feedback and no new observation. Every documented field is still there,
    # so code that reads a result does not fail on the refusal itself.
    result.setdefault("ok", False)
    result.setdefault("outcome", "REJECTED")
    result.setdefault("reason", None)
    result.setdefault("feedback", {})
    if "observation_id" not in result or "control_steps_remaining" not in result:
        try:
            state = _obs.state()
        except Exception:  # no observation configured: leave the fields empty
            state = {}
        result.setdefault("observation_id", state.get("observation_id"))
        result.setdefault("control_steps_remaining", state.get("control_steps_remaining"))
    return result


def _not_as_planned(result):
    """Why a chain must stop after this result, or None when the group ran as planned."""
    if not result.get("ok"):
        return result.get("reason") or result.get("outcome") or "not ok"
    feedback = result.get("feedback") or {}
    if feedback.get("grasp_missed"):
        return "a close missed: " + " and ".join(map(str, feedback["grasp_missed"]))
    if feedback.get("lost"):
        return "a held thing was lost during the move"
    return None


def execute(group, wait_s=600.0):
    """Execute one action group, or a chain of groups (a list), now; see the module text. obs and geom then show
    the new observation."""
    groups = _groups(group)
    if len(groups) <= 1:
        return _execute_one(groups[0] if groups else group, wait_s)
    results, stop = [], None
    for item in groups:
        result = _execute_one(item, wait_s)
        results.append(result)
        stop = _not_as_planned(result)
        if stop:
            break
    out = dict(results[-1])
    out["chain"] = [{"index": i, "ok": r.get("ok"), "outcome": r.get("outcome"), "reason": r.get("reason"),
                     "observation_id": r.get("observation_id")} for i, r in enumerate(results)]
    out["executed"] = sum(1 for r in results if r.get("ok") or ((r.get("feedback") or {}).get("executed_steps") or 0) > 0)
    out["stopped_at"] = len(results) - 1 if stop else None
    out["ok"] = stop is None
    if stop and not out.get("reason"):
        out["reason"] = stop
    return out


def check(group, wait_s=60.0):
    """Dry run of one action group from the current state: {'ok', 'total_steps', ...} or {'ok': False, 'reason'}
    (with ``reachable_instead`` when the target is out of reach in its orientation). Given a chain, the first group."""
    groups = _groups(group)
    return _ask("check", groups[:1] if groups else group, wait_s)
