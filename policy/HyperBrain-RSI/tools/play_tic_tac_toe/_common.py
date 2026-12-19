import math

import numpy as np
from PIL import Image

from robo import calib
from robo import kinematics as kin
from robo import motion as mo

TABLE_Z = 0.765
LOW_Z = 0.775
LOOK = ("left", [-0.14, -0.26, 1.16], [55.0, 0.0, -10.0])
LOOKS = {"left": ([-0.14, -0.26, 1.16], [55.0, 0.0, -10.0]), "right": ([0.14, -0.26, 1.16], [55.0, 0.0, 10.0])}
EMPTY = 2.0
HELD = 1.0
DOWN = 1.0
ABOVE = 0.05
TIP = 0.0076
TIP_CLEAR = 0.0025
SLIP = 0.003
CARRY = 0.05
RELEASE = 0.002
UP = 0.04
EMPTY_GAP = 0.004
TILTS = (30.0, 45.0)
TURNS = (30.0, 0.0)
BOARD_TEXTS = ("black tic-tac-toe board", "tic-tac-toe board", "black board")
RING_TEXT = "gold ring"
CROSS_TEXT = "gold cross"
DIFF = 40
AWAY = 1500
CALM = 200
SETTLED = 40
NEW_PIECE = 12


def _res(x):
    return x["result"] if isinstance(x, dict) and isinstance(x.get("result"), dict) else x


def _code(reply):
    return (reply.get("error") or {}).get("code") if isinstance(reply, dict) else None


def _ended(reply):
    r = _res(reply) if isinstance(reply, dict) else {}
    return bool(isinstance(r, dict) and (r.get("episode_ended") or r.get("interrupted"))) or \
        _code(reply) == "episode_ended"


def _status(robo):
    st = robo.status()
    if not st.get("ok"):
        return None, st
    return (st.get("result") or {}).get("arms"), st


def _reply(ok, start_left, reply, code=None, message="", **result):
    left = reply.get("steps_left") if isinstance(reply, dict) else None
    if start_left is not None and left is not None:
        result["steps"] = start_left - left
    error = None if ok else {"code": code, "message": message}
    return {"ok": ok, "result": result, "error": error,
            "steps_used": (reply or {}).get("steps_used") if isinstance(reply, dict) else None, "steps_left": left}


def _rpy(tilt, turn, arm):
    yaw = -turn if arm == "left" else turn
    M = kin.rot_axis(0, np.radians(tilt)) @ kin.rot_axis(2, np.radians(yaw)) @ mo.R_NEUTRAL
    return [round(float(v), 2) for v in mo.matrix_rpy(M)]


def _plan(arm, q, q_other, xyz, rpy, speed, line=False, finger=kin.FINGER_MAX):
    p = mo.plan_move(arm, np.asarray(q, float), xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy],
                     finger=finger, q_other=np.asarray(q_other, float), speed=speed, line_only=line)
    if not p.get("ok"):
        return None
    return np.asarray(p["path"][-1], float), len(p["path"]) + 2


def _chain(arm, q, q_other, legs):
    steps = 0
    for xyz, rpy, speed, line, finger in legs:
        r = _plan(arm, q, q_other, xyz, rpy, speed, line, finger)
        if r is None:
            return None
        q, n = r
        steps += n
    return q, steps


def _head_pixel(x, y, z):
    uv, depth = calib.head_camera().project([[x, y, z]])
    u, v = float(uv[0][0]), float(uv[0][1])
    if depth[0] <= 0 or not (0 <= u < calib.WIDTH and 0 <= v < calib.HEIGHT):
        return None
    return [int(round(u)), int(round(v))]


def _board(loc):
    t = _res(loc)
    cx, cy = float(t["center_xyz"][0]), float(t["center_xyz"][1])
    side = 0.5 * (float(t.get("length_m") or 0.0) + float(t.get("width_m") or 0.0))
    a = math.radians(float(t.get("yaw_deg") or 0.0))
    a = (a + math.pi / 4) % (math.pi / 2) - math.pi / 4
    ux, uy = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    p = side / 3.0
    cells = [[round(cx + (c - 1) * p * ux[0] + (r - 1) * p * uy[0], 4),
              round(cy + (c - 1) * p * ux[1] + (r - 1) * p * uy[1], 4)] for r in range(3) for c in range(3)]
    return {"center": [round(cx, 4), round(cy, 4)], "top_z": round(float(t["top_z"]), 4), "side": round(side, 4),
            "yaw_deg": round(math.degrees(a), 2), "cells": cells}


def _ring(loc):
    t = _res(loc)
    top = float(t["top_z"])
    if t.get("bottom_z") is not None:
        bottom = float(t["bottom_z"])
    elif t.get("height_m") is not None:
        bottom = top - float(t["height_m"])
    else:
        bottom = TABLE_Z
    width = max(float(t.get("length_m") or 0.0), float(t.get("width_m") or 0.0))
    return {"xy": [round(float(t["center_xyz"][0]), 4), round(float(t["center_xyz"][1]), 4)],
            "top_z": round(top, 4), "bottom_z": round(min(bottom, top - 0.003), 4), "width": round(width, 4)}


def _on_board(xy, board, margin=0.0):
    a = math.radians(board["yaw_deg"])
    dx, dy = xy[0] - board["center"][0], xy[1] - board["center"][1]
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    h = 0.5 * board["side"] + margin
    return abs(u) <= h and abs(v) <= h


def _rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).astype(np.int16)


def _disk(cam, xy, r, z):
    a = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    uv, d = cam.project(np.c_[xy[0] + r * np.cos(a), xy[1] + r * np.sin(a), np.full(len(a), z)])
    if np.any(d <= 0):
        return np.zeros((calib.HEIGHT, calib.WIDTH), bool)
    from PIL import ImageDraw
    im = Image.new("L", (calib.WIDTH, calib.HEIGHT), 0)
    ImageDraw.Draw(im).polygon([(float(u), float(v)) for u, v in uv], fill=1)
    return np.asarray(im, bool)


def _watch_masks(board, crosses):
    cam = calib.head_camera()
    v, u = np.mgrid[0:calib.HEIGHT, 0:calib.WIDTH]
    o, d = cam.rays(np.c_[u.ravel(), v.ravel()])
    z = board["top_z"]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - o[:, 2]) / d[:, 2]
    x = (o[:, 0] + d[:, 0] * t).reshape(calib.HEIGHT, calib.WIDTH)
    y = (o[:, 1] + d[:, 1] * t).reshape(calib.HEIGHT, calib.WIDTH)
    cx, cy, side = board["center"][0], board["center"][1], board["side"]
    watch = (t.reshape(calib.HEIGHT, calib.WIDTH) > 0) & (np.abs(x - cx) < side) & (y > cy - 0.5 * side + 0.01)
    p = side / 3.0
    for c in board["cells"]:
        watch &= ~_disk(cam, c, 0.5 * p, z + 0.005)
    for c in crosses:
        for zz in (TABLE_Z, TABLE_Z + 0.02):
            watch &= ~_disk(cam, c, 0.05, zz)
    middles = [_disk(cam, c, 0.3 * p, z + 0.005) for c in board["cells"]]
    return watch, middles


def _changes(img, ref, watch, middles):
    d = np.abs(img - ref).max(axis=2)
    return int((d[watch] > DIFF).sum()), [float(d[m].mean()) if m.any() else 0.0 for m in middles]
