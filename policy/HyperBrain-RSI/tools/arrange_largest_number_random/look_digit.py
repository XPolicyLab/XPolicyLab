from robo import motion
from tools.arrange_largest_number_random._digit import (ARMS, EMPTY, HOVER, SETTLE, TABLE_Z, _again, _code, _ended,
                                                        _grip_z, _home_steps, _joints, _look_xy, _other, _res, _thing)


def look_digit(robo, digit, arm=None):
    """Bring a wrist camera straight over one digit with the wrist turned like the digit, take the images (robo.obs)
    and measure the digit again. In that wrist image the digit stands upright (top of the glyph at the top of the
    image) and near: there a 1 and a 7, or a 6 and a 9, can be told apart for sure. ~20-40 steps; the hand stays
    there (place_digit starts from anywhere, and from over this digit it goes straight down).

    digit: its robo.locate result (or reply) with the head pixel of the instance (hint=), e.g. locate("purple number",
    hint=[u, v]). arm: "left" or "right"; by default the hand on the digit's side, else the other.

    Returns a robo-style dict. result: arm, image (that wrist camera's image), images (all three), wrist_turn (deg: the
    wrist was turned this much; the digit stands upright in the image when this is its turn, and one that leans in the
    image is turned wrist_turn plus the lean, positive when its top leans left), turn (its turn measured again from
    above, deg, counter-clockwise; None when its outline cannot tell), center ([x, y] measured again), digit (the new
    locate result: pass it to place_digit), steps. ok False: error {code, message}: bad_args, no_route (no hand gets
    over it from here; nothing moved), short_steps (too few steps left with home() after it; nothing moved), refused,
    episode_ended.
    """
    d_res = _res(digit)
    if not d_res.get("ok"):
        d_res = _again(robo, d_res) or d_res
    d = _thing(d_res)
    if d is None or arm not in (None, *ARMS):
        return {"ok": False, "fn": "look_digit", "result": {}, "error": {"code": "bad_args", "message":
                "pass the digit's locate result (with its hint pixel); arm: None, 'left' or 'right'"}}
    st = robo.status()
    start = st.get("steps_used") or 0
    reply = st
    yaw = d["turn"] if d["turn"] is not None else 0.0
    out = {"arm": None, "image": None, "images": None, "wrist_turn": round(yaw, 1), "turn": None,
           "center": [round(float(v), 4) for v in d["xy"]], "digit": d_res, "steps": 0, "ended": False}

    def done(ok=True, code=None, message=""):
        out["steps"] = (reply.get("steps_used") or start) - start
        error = None if ok else {"code": code, "message": message}
        return {"ok": ok, "fn": "look_digit", "result": out, "error": error,
                "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}

    z = _grip_z(TABLE_Z, 0) + HOVER
    q = _joints(st)
    arms = (arm,) if arm else (("left", "right") if d["xy"][0] < 0 else ("right", "left"))
    plan = None
    for a in arms:
        xy = _look_xy(a, d["xy"], z, yaw, d["top"])
        p = motion.plan_move(a, q[a], xyz=[float(xy[0]), float(xy[1]), z], rpy=[0.0, 0.0, yaw], q_other=q[_other(a)],
                             speed=EMPTY)
        if p.get("ok"):
            plan = (a, [float(xy[0]), float(xy[1]), z], int(p["steps"]) + SETTLE, dict(q, **{a: p["path"][-1]}))
            break
    if plan is None:
        return done(False, "no_route", "no hand gets over the digit from here; nothing moved")
    a, xyz, steps, end = plan
    need = steps + _home_steps(end)
    left = st.get("steps_left")
    if left is not None and left < need:
        return done(False, "short_steps", f"{left} steps left, the look needs about {need} with home() after it; "
                    "nothing moved")
    out["arm"] = a
    reply = robo.move(a, xyz=xyz, rpy=[0.0, 0.0, yaw], speed=EMPTY)
    if _ended(reply):
        out["ended"] = True
        return done()
    if not reply.get("ok"):
        return done(False, _code(reply) or "refused", (reply.get("error") or {}).get("message", ""))
    images = _res(robo.obs()).get("images") or {}
    out.update(images=images, image=images.get(a))
    new = _again(robo, d_res)
    n = _thing(new) if new else None
    if n is not None:
        out.update(turn=None if n["turn"] is None else round(n["turn"], 1),
                   center=[round(float(v), 4) for v in n["xy"]], digit=new)
    return done()
