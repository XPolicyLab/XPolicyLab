import numpy as np

from robo import calib

_HEAD = calib.head_camera()
CLEAR = 0.08
LOWER_CLEAR = 0.065
PRESS = 0.005
GAP_HELD = 0.002


def _on_plane(uv, z):
    o, d = _HEAD.rays([uv])
    o, d = o[0], d[0]
    return o + d * ((float(z) - o[2]) / d[2])


def _pixel(xyz):
    uv, _ = _HEAD.project([xyz])
    return [float(uv[0][0]), float(uv[0][1])]


def _m_per_px(uv, z):
    return float(np.linalg.norm(_on_plane([uv[0] + 1.0, uv[1]], z) - _on_plane(uv, z)))


def _res(reply):
    r = reply.get("result") if isinstance(reply, dict) else None
    return r if isinstance(r, dict) else {}


def _code(reply):
    return ((reply or {}).get("error") or {}).get("code")


def _ended(reply):
    r = _res(reply)
    return bool(r.get("episode_ended") or r.get("interrupted")) or _code(reply) == "episode_ended"


def _candidates(reply):
    r = _res(reply)
    if r.get("camera") not in (None, "head"):
        return []
    out = []
    for c in r.get("candidates") or []:
        if c.get("uv") and c.get("box"):
            out.append(([float(v) for v in c["uv"]], [float(v) for v in c["box"]], float(c.get("score") or 0)))
    return out


def _fail(code, message, reply=None, **result):
    reply = reply or {}
    return {"ok": False, "result": result, "error": {"code": code, "message": message},
            "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}
