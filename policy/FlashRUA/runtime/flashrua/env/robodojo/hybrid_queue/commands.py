"""Incremental line-oriented streaming Robot DSL parser.

Parses terse, typed single-line robot commands directly out of SSE chunks:
    reach o<id>:<inc> <pregrasp|grasp|preplace|support|handle> [slow|normal]
    move <x> <y> <z> [slow|normal]
    delta <dx> <dy> <dz> [slow|normal]
    close [o<id>:<inc>] [gentle|firm]
    open [o<id>:<inc>]
    lift <dz> [slow|normal]
    yaw <deg> [slow|normal]
    press o<id>:<inc> [count]
    inspect o<id>:<inc>
    query "<noun phrase>"
    observe
    done ["summary"]
"""

from __future__ import annotations

import math
import re
import shlex
from dataclasses import dataclass, field
from typing import Any

REF_RE = re.compile(r"^o(\d+):(\d+)$")
AFFORDANCES = frozenset({"pregrasp", "grasp", "preplace", "support", "handle"})
PROFILES = frozenset({"slow", "normal"})
GRIP_PROFILES = frozenset({"gentle", "firm"})

MUTATING_VERBS = frozenset(
    {
        "reach",
        "move",
        "delta",
        "close",
        "open",
        "lift",
        "yaw",
        "press",
        "skill",
        "tilt",
        "pour",
        "push",
        "arm",
        "handover",
        "home",
        "park",
        "wait",
        "servo",
        "pick",
        "pick_rim",
        "pick_side",
        "place",
        "pose",
        "dual_move",
    }
)
IRREVERSIBLE_VERBS = frozenset({"open"})
READONLY_VERBS = frozenset({"inspect", "query", "observe", "zoom", "measure", "done"})
ALL_VERBS = MUTATING_VERBS | READONLY_VERBS


@dataclass(frozen=True)
class Command:
    verb: str
    args: dict[str, Any]
    raw: str
    index: int = 0

    @property
    def canonical(self) -> str:
        return " ".join(self.raw.strip().split())

    @property
    def mutating(self) -> bool:
        return self.verb in MUTATING_VERBS


@dataclass(frozen=True)
class Rejected:
    raw: str
    reason: str


def _parse_float(tok: str, name: str) -> float:
    try:
        val = float(tok)
    except ValueError as exc:
        raise ValueError(f"invalid float for {name}: {tok!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite {name}: {tok!r}")
    return val


def _parse_ref(tok: str) -> tuple[str, int, int]:
    m = REF_RE.match(tok)
    if not m:
        raise ValueError(f"invalid object ref {tok!r} (expected o<id>:<inc>)")
    return tok, int(m.group(1)), int(m.group(2))


def parse_line(raw_line: str, index: int = 0) -> Command | Rejected | None:
    """Parse one complete DSL line. Returns None for empty/comment/fence lines."""
    s = raw_line.strip()
    if not s:
        return None
    if s.startswith("#") or s.startswith("```") or s.startswith("//"):
        return None
    # Strip leading numbering like "1. " or "- " if a model slips
    s_clean = re.sub(r"^(?:\d+[.)]\s+|-\s+)", "", s)
    if len(s_clean) > 240:
        return Rejected(raw_line.strip(), "line too long (>240 chars)")

    try:
        tokens = shlex.split(s_clean)
    except ValueError as exc:
        return Rejected(s_clean, f"malformed quotes: {exc}")
    if not tokens:
        return None

    verb = tokens[0].lower()
    rest = tokens[1:]
    if verb not in ALL_VERBS and verb != "look":
        return Rejected(s_clean, f"unknown verb {verb!r}")

    try:
        if verb == "reach":
            if len(rest) not in (2, 3):
                return Rejected(s_clean, "reach requires: reach o<id>:<inc> <affordance> [slow|normal]")
            ref, oid, inc = _parse_ref(rest[0])
            aff = rest[1].lower()
            if aff not in AFFORDANCES:
                return Rejected(s_clean, f"invalid affordance {aff!r}")
            prof = rest[2].lower() if len(rest) == 3 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command(
                "reach",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "affordance": aff, "profile": prof},
                s_clean,
                index,
            )

        if verb == "move":
            if len(rest) not in (3, 4, 5):
                return Rejected(
                    s_clean,
                    "move requires: move <x> <y> <z> [slow|normal] or move <x> <y> <z> <yaw_deg> [open|close|keep]",
                )
            x = _parse_float(rest[0], "x")
            y = _parse_float(rest[1], "y")
            z = _parse_float(rest[2], "z")
            prof = "normal"
            yaw_deg: float | None = None
            gripper: str | None = None
            if len(rest) == 4:
                tok4 = rest[3].lower()
                if tok4 in PROFILES:
                    prof = tok4
                elif tok4 in ("open", "close", "keep"):
                    gripper = tok4
                else:
                    yaw_deg = _parse_float(rest[3], "yaw_deg")
            elif len(rest) == 5:
                yaw_deg = _parse_float(rest[3], "yaw_deg")
                tok5 = rest[4].lower()
                if tok5 in ("open", "close", "keep"):
                    gripper = tok5
                elif tok5 in PROFILES:
                    prof = tok5
                else:
                    return Rejected(s_clean, f"invalid move 5th arg {rest[4]!r} (expected open|close|keep|slow|normal)")
            payload: dict[str, Any] = {"x": x, "y": y, "z": z, "profile": prof}
            if yaw_deg is not None:
                payload["yaw_deg"] = yaw_deg
            if gripper is not None:
                payload["gripper"] = gripper
            return Command("move", payload, s_clean, index)

        if verb == "delta":
            if len(rest) not in (3, 4):
                return Rejected(s_clean, "delta requires: delta <x> <y> <z> [slow|normal]")
            x = _parse_float(rest[0], "x")
            y = _parse_float(rest[1], "y")
            z = _parse_float(rest[2], "z")
            prof = rest[3].lower() if len(rest) == 4 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command("delta", {"x": x, "y": y, "z": z, "profile": prof}, s_clean, index)

        if verb == "close":
            ref, oid, inc = None, None, None
            prof = "firm"
            for tok in rest:
                low = tok.lower()
                if low in GRIP_PROFILES:
                    prof = low
                elif REF_RE.match(tok):
                    ref, oid, inc = _parse_ref(tok)
                else:
                    return Rejected(s_clean, f"unexpected close arg {tok!r}")
            return Command(
                "close",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "grip_profile": prof},
                s_clean,
                index,
            )

        if verb == "open":
            if len(rest) > 1:
                return Rejected(s_clean, "open takes at most one optional target ref: open [o<id>:<inc>]")
            ref, oid, inc = (None, None, None)
            if len(rest) == 1:
                ref, oid, inc = _parse_ref(rest[0])
            return Command("open", {"ref": ref, "obj_id": oid, "incarnation": inc}, s_clean, index)

        if verb == "lift":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "lift requires: lift <dz_meters> [slow|normal]")
            dz = _parse_float(rest[0], "dz")
            prof = rest[1].lower() if len(rest) == 2 else "slow"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command("lift", {"dz": dz, "profile": prof}, s_clean, index)

        if verb == "yaw":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "yaw requires: yaw <deg> [slow|normal]")
            deg = _parse_float(rest[0], "deg")
            prof = rest[1].lower() if len(rest) == 2 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command("yaw", {"deg": deg, "profile": prof}, s_clean, index)

        if verb == "press":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "press requires: press o<id>:<inc> [count]")
            ref, oid, inc = _parse_ref(rest[0])
            count = 1
            if len(rest) == 2:
                if not re.match(r"^\d+$", rest[1]):
                    return Rejected(s_clean, f"invalid press count {rest[1]!r}")
                count = int(rest[1])
                if count < 1 or count > 9:
                    return Rejected(s_clean, f"press count {count} outside [1, 9]")
            return Command(
                "press",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "count": count},
                s_clean,
                index,
            )

        if verb == "tilt":
            if len(rest) not in (2, 3):
                return Rejected(s_clean, "tilt requires: tilt <pitch_deg> <roll_deg> [slow|normal]")
            pitch = _parse_float(rest[0], "pitch_deg")
            roll = _parse_float(rest[1], "roll_deg")
            if abs(pitch) > 135.0 or abs(roll) > 135.0:
                return Rejected(s_clean, f"tilt angles ({pitch}, {roll}) outside [-135, 135]")
            prof = rest[2].lower() if len(rest) == 3 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command("tilt", {"pitch_deg": pitch, "roll_deg": roll, "profile": prof}, s_clean, index)

        if verb == "pour":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "pour requires: pour o<id>:<inc> [deg]")
            ref, oid, inc = _parse_ref(rest[0])
            deg = 135.0
            if len(rest) == 2:
                deg = _parse_float(rest[1], "deg")
                if deg < 45.0 or deg > 145.0:
                    return Rejected(s_clean, f"pour deg {deg} outside [45, 145]")
            return Command(
                "pour",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "deg": deg},
                s_clean,
                index,
            )

        if verb == "push":
            if len(rest) not in (4, 5):
                return Rejected(s_clean, "push requires: push <x1> <y1> <x2> <y2> [z]")
            x1 = _parse_float(rest[0], "x1")
            y1 = _parse_float(rest[1], "y1")
            x2 = _parse_float(rest[2], "x2")
            y2 = _parse_float(rest[3], "y2")
            z = _parse_float(rest[4], "z") if len(rest) == 5 else None
            return Command("push", {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "z": z}, s_clean, index)

        if verb == "arm":
            if len(rest) != 1 or rest[0].lower() not in ("left", "right"):
                return Rejected(s_clean, "arm requires: arm <left|right>")
            return Command("arm", {"arm": rest[0].lower()}, s_clean, index)

        if verb == "handover":
            if rest:
                return Rejected(s_clean, "handover takes no arguments")
            return Command("handover", {}, s_clean, index)

        if verb == "home":
            which = "both"
            if len(rest) == 1:
                which = rest[0].lower()
                if which not in ("left", "right", "both"):
                    return Rejected(s_clean, f"invalid home target {rest[0]!r}")
            elif len(rest) > 1:
                return Rejected(s_clean, "home requires: home [left|right|both]")
            return Command("home", {"arm": which}, s_clean, index)

        if verb == "park":
            if len(rest) != 1 or rest[0].lower() not in ("left", "right"):
                return Rejected(s_clean, "park requires: park <left|right>")
            return Command("park", {"arm": rest[0].lower()}, s_clean, index)

        if verb == "look":
            if len(rest) != 1 or not REF_RE.match(rest[0]):
                return Rejected(s_clean, "look requires: look o<id>:<inc>")
            ref, oid, inc = _parse_ref(rest[0])
            return Command(
                "servo",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "query": None, "iters": 1, "mode": "look"},
                s_clean,
                index,
            )

        if verb == "servo":
            if not rest:
                return Rejected(s_clean, 'servo requires: servo o<id>:<inc> [iters] or servo "<query>" [x y z]')
            if REF_RE.match(rest[0]):
                if len(rest) > 2:
                    return Rejected(s_clean, "servo ref form takes at most: servo o<id>:<inc> [iters]")
                ref, oid, inc = _parse_ref(rest[0])
                iters = 2
                if len(rest) == 2:
                    if not re.match(r"^\d+$", rest[1]):
                        return Rejected(s_clean, f"invalid servo iters {rest[1]!r}")
                    iters = int(rest[1])
                    if iters < 1 or iters > 3:
                        return Rejected(s_clean, f"servo iters {iters} outside [1, 3]")
                return Command(
                    "servo",
                    {"ref": ref, "obj_id": oid, "incarnation": inc, "query": None, "iters": iters},
                    s_clean,
                    index,
                )
            query = rest[0].strip()
            if not query:
                return Rejected(s_clean, "servo query cannot be empty")
            if len(rest) == 1:
                return Command("servo", {"ref": None, "obj_id": None, "incarnation": None, "query": query, "iters": 2}, s_clean, index)
            if len(rest) == 4:
                x = _parse_float(rest[1], "x")
                y = _parse_float(rest[2], "y")
                z = _parse_float(rest[3], "z")
                return Command(
                    "servo",
                    {"ref": None, "obj_id": None, "incarnation": None, "query": query, "x": x, "y": y, "z": z, "iters": 2},
                    s_clean,
                    index,
                )
            return Rejected(s_clean, 'servo query form requires: servo "<query>" [x y z]')

        if verb == "pick":
            if len(rest) in (1, 2) and REF_RE.match(rest[0]):
                ref, oid, inc = _parse_ref(rest[0])
                do_servo = False
                yaw_deg_p: float | None = None
                if len(rest) == 2:
                    if rest[1].lower() == "servo":
                        do_servo = True
                    else:
                        yaw_deg_p = _parse_float(rest[1], "yaw_deg")
                args_p: dict[str, Any] = {"ref": ref, "obj_id": oid, "incarnation": inc, "servo": do_servo}
                if yaw_deg_p is not None:
                    args_p["yaw_deg"] = yaw_deg_p
                return Command("pick", args_p, s_clean, index)
            if len(rest) in (3, 4):
                x = _parse_float(rest[0], "x")
                y = _parse_float(rest[1], "y")
                z = _parse_float(rest[2], "z")
                args_p = {"ref": None, "obj_id": None, "incarnation": None, "x": x, "y": y, "z": z, "servo": False}
                if len(rest) == 4:
                    args_p["yaw_deg"] = _parse_float(rest[3], "yaw_deg")
                return Command("pick", args_p, s_clean, index)
            return Rejected(s_clean, "pick requires: pick o<id>:<inc> [servo|yaw_deg] or pick <x> <y> <z> [yaw_deg]")

        if verb == "pick_rim":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "pick_rim requires: pick_rim o<id>:<inc> [radius_m]")
            ref, oid, inc = _parse_ref(rest[0])
            radius_m = None
            if len(rest) == 2:
                radius_m = _parse_float(rest[1], "radius_m")
                if radius_m < 0.02 or radius_m > 0.12:
                    return Rejected(s_clean, f"pick_rim radius_m {radius_m} outside [0.02, 0.12]")
            return Command(
                "pick_rim",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "radius_m": radius_m},
                s_clean,
                index,
            )

        if verb == "pick_side":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "pick_side requires: pick_side o<id>:<inc> [pitch_deg]")
            ref, oid, inc = _parse_ref(rest[0])
            pitch_deg = None
            if len(rest) == 2:
                pitch_deg = _parse_float(rest[1], "pitch_deg")
                if pitch_deg < 35.0 or pitch_deg > 95.0:
                    return Rejected(s_clean, f"pick_side pitch_deg {pitch_deg} outside [35, 95]")
            return Command(
                "pick_side",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "pitch_deg": pitch_deg},
                s_clean,
                index,
            )

        if verb == "place":
            if len(rest) in (1, 2) and REF_RE.match(rest[0]):
                ref, oid, inc = _parse_ref(rest[0])
                args_pl: dict[str, Any] = {"ref": ref, "obj_id": oid, "incarnation": inc}
                if len(rest) == 2:
                    args_pl["yaw_deg"] = _parse_float(rest[1], "yaw_deg")
                return Command("place", args_pl, s_clean, index)
            if len(rest) in (3, 4):
                x = _parse_float(rest[0], "x")
                y = _parse_float(rest[1], "y")
                z = _parse_float(rest[2], "z")
                args_pl = {"ref": None, "obj_id": None, "incarnation": None, "x": x, "y": y, "z": z}
                if len(rest) == 4:
                    args_pl["yaw_deg"] = _parse_float(rest[3], "yaw_deg")
                return Command("place", args_pl, s_clean, index)
            return Rejected(s_clean, "place requires: place o<id>:<inc> [yaw_deg] or place <x> <y> <z> [yaw_deg]")

        if verb == "wait":
            steps = 20
            if len(rest) == 1:
                if not re.match(r"^\d+$", rest[0]):
                    return Rejected(s_clean, f"invalid wait steps {rest[0]!r}")
                steps = int(rest[0])
                if steps < 1 or steps > 120:
                    return Rejected(s_clean, f"wait steps {steps} outside [1, 120]")
            elif len(rest) > 1:
                return Rejected(s_clean, "wait requires: wait [steps]")
            return Command("wait", {"steps": steps}, s_clean, index)

        if verb == "pose":
            if len(rest) not in (6, 7):
                return Rejected(s_clean, "pose requires: pose <x> <y> <z> <roll_deg> <pitch_deg> <yaw_deg> [slow|normal]")
            x = _parse_float(rest[0], "x")
            y = _parse_float(rest[1], "y")
            z = _parse_float(rest[2], "z")
            roll = _parse_float(rest[3], "roll_deg")
            pitch = _parse_float(rest[4], "pitch_deg")
            yaw = _parse_float(rest[5], "yaw_deg")
            prof = rest[6].lower() if len(rest) == 7 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command(
                "pose",
                {"x": x, "y": y, "z": z, "roll_deg": roll, "pitch_deg": pitch, "yaw_deg": yaw, "profile": prof},
                s_clean,
                index,
            )

        if verb == "dual_move":
            if len(rest) not in (6, 7):
                return Rejected(s_clean, "dual_move requires: dual_move <lx> <ly> <lz> <rx> <ry> <rz> [slow|normal]")
            lx = _parse_float(rest[0], "lx")
            ly = _parse_float(rest[1], "ly")
            lz = _parse_float(rest[2], "lz")
            rx = _parse_float(rest[3], "rx")
            ry = _parse_float(rest[4], "ry")
            rz = _parse_float(rest[5], "rz")
            prof = rest[6].lower() if len(rest) == 7 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command(
                "dual_move",
                {"lx": lx, "ly": ly, "lz": lz, "rx": rx, "ry": ry, "rz": rz, "profile": prof},
                s_clean,
                index,
            )

        if verb == "zoom":
            if len(rest) != 5:
                return Rejected(s_clean, "zoom requires: zoom <head|left_wrist|right_wrist> <x1> <y1> <x2> <y2>")
            cam = rest[0].lower()
            if cam in ("cam_head", "head"):
                cam = "head"
            elif cam in ("cam_left_wrist", "left_wrist", "left"):
                cam = "left_wrist"
            elif cam in ("cam_right_wrist", "right_wrist", "right"):
                cam = "right_wrist"
            else:
                return Rejected(s_clean, f"invalid zoom camera {rest[0]!r}")
            x1 = _parse_float(rest[1], "x1")
            y1 = _parse_float(rest[2], "y1")
            x2 = _parse_float(rest[3], "x2")
            y2 = _parse_float(rest[4], "y2")
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            x1 = max(0.0, min(1000.0, x1))
            y1 = max(0.0, min(1000.0, y1))
            x2 = max(0.0, min(1000.0, x2))
            y2 = max(0.0, min(1000.0, y2))
            if (x2 - x1) < 10.0 or (y2 - y1) < 10.0:
                return Rejected(s_clean, "zoom box too small (need >= 10 normalized units per side)")
            return Command("zoom", {"camera": cam, "x1": x1, "y1": y1, "x2": x2, "y2": y2}, s_clean, index)

        if verb == "measure":
            if len(rest) != 2:
                return Rejected(s_clean, "measure requires: measure <u_norm> <v_norm>")
            u = _parse_float(rest[0], "u_norm")
            v_n = _parse_float(rest[1], "v_norm")
            if not (0.0 <= u <= 1000.0 and 0.0 <= v_n <= 1000.0):
                return Rejected(s_clean, "measure coords must be in [0, 1000]")
            return Command("measure", {"u_norm": u, "v_norm": v_n}, s_clean, index)

        if verb == "skill":
            if not rest:
                return Rejected(s_clean, 'skill requires: skill [o<id>:<inc>] "<subgoal>" [steps]')
            idx = 0
            ref, oid, inc = None, None, None
            if REF_RE.match(rest[0]):
                ref, oid, inc = _parse_ref(rest[0])
                idx = 1
            rem = rest[idx:]
            if not rem:
                return Rejected(s_clean, "skill missing subgoal")
            max_steps = 60
            if len(rem) >= 2 and re.match(r"^\d+$", rem[-1]):
                max_steps = int(rem[-1])
                rem = rem[:-1]
            subgoal = " ".join(rem).strip()
            if not subgoal or len(subgoal) > 160:
                return Rejected(s_clean, "skill subgoal empty or too long")
            if max_steps < 10 or max_steps > 180:
                return Rejected(s_clean, f"skill steps {max_steps} outside [10, 180]")
            return Command(
                "skill",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "subgoal": subgoal, "max_steps": max_steps},
                s_clean,
                index,
            )

        if verb == "inspect":
            if len(rest) != 1:
                return Rejected(s_clean, "inspect requires: inspect o<id>:<inc>")
            ref, oid, inc = _parse_ref(rest[0])
            return Command("inspect", {"ref": ref, "obj_id": oid, "incarnation": inc}, s_clean, index)

        if verb == "query":
            if not rest:
                return Rejected(s_clean, 'query requires: query "<noun phrase>"')
            phrase = " ".join(rest).strip()
            if not phrase or len(phrase) > 80:
                return Rejected(s_clean, "query phrase empty or too long")
            return Command("query", {"phrase": phrase}, s_clean, index)

        if verb == "observe":
            if rest:
                return Rejected(s_clean, "observe takes no arguments")
            return Command("observe", {}, s_clean, index)

        if verb == "done":
            summary = " ".join(rest).strip() if rest else "done"
            return Command("done", {"summary": summary}, s_clean, index)
    except ValueError as exc:
        return Rejected(s_clean, str(exc))

    return Rejected(s_clean, "unhandled command")


class LineParser:
    """Stateful incremental newline splitter for SSE text streams."""

    def __init__(self) -> None:
        self.buffer: str = ""
        self.count: int = 0
        self.prose: list[str] = []

    def feed(self, chunk: str) -> list[Command | Rejected]:
        self.buffer += chunk
        out: list[Command | Rejected] = []
        while "\n" in self.buffer:
            raw, self.buffer = self.buffer.split("\n", 1)
            item = self._parse_one(raw)
            if item is not None:
                out.append(item)
        return out

    def flush(self) -> list[Command | Rejected]:
        if not self.buffer.strip():
            self.buffer = ""
            return []
        raw, self.buffer = self.buffer, ""
        item = self._parse_one(raw)
        return [item] if item is not None else []

    def _parse_one(self, raw: str) -> Command | Rejected | None:
        parsed = parse_line(raw, index=self.count + 1)
        if isinstance(parsed, Command):
            self.count += 1
            return parsed
        if isinstance(parsed, Rejected):
            self.prose.append(parsed.raw)
            return parsed
        return None
