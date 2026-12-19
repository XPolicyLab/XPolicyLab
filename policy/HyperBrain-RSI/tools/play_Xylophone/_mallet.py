import math

import numpy as np

from robo import motion
from tools.play_Xylophone._xylo import (_HEAD, CLEAR, LOWER_CLEAR, PRESS, _candidates, _m_per_px, _on_plane, _pixel,
                                        _res)

Z_GRASP = 0.776
HOVER = 0.06
TEST_LIFT = 0.03
ALONG = 0.8
MAX_TURN = 60
DELTAS = (45, 40, 50, 35, 55, 30, 60)
CARRY = 0.5
HEAD_TEXTS = ("red mallet head", "mallet head", "red ball")
SAME = 0.015


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _round_blobs(reply):
    out = []
    for uv, (x0, y0, x1, y1), score in _candidates(reply):
        w, h = x1 - x0, y1 - y0
        if max(w, h) <= 40 and min(w, h) >= 0.5 * max(w, h):
            out.append((uv, 0.5 * min(w, h), score))
    return out


def _inside(uv, box, margin=6):
    return box[0] - margin <= uv[0] <= box[2] + margin and box[1] - margin <= uv[1] <= box[3] + margin


def _far_end(box, huv, rho):
    end = []
    for c, lo, hi in ((huv[0], box[0], box[2]), (huv[1], box[1], box[3])):
        far, d = (lo, c - lo) if c - lo >= hi - c else (hi, hi - c)
        end.append(float(far) if d > rho + 2 else float(c))
    return end


def _mallet_boxes(robo):
    boxes = []
    for text in ("mallet", "wooden mallet"):
        boxes = [b for _, b, _ in _candidates(robo.locate(text))]
        if boxes:
            break
    return boxes


def _measure(robo, head_uv=None):
    boxes = _mallet_boxes(robo)
    if not boxes:
        return {"error": ("not_found", "locate('mallet') found nothing in the head image")}
    head = None
    for text in HEAD_TEXTS:
        best = None
        for uv, rho, score in _round_blobs(robo.locate(text)):
            box = next((b for b in boxes if _inside(uv, b)), None)
            if box is None:
                continue
            d = 0.0 if head_uv is None else math.hypot(uv[0] - head_uv[0], uv[1] - head_uv[1])
            if head_uv is not None and d > 20:
                continue
            if best is None or (d, -score) < best[0]:
                best = ((d, -score), uv, rho, box)
        if best:
            head = best[1:]
            break
    if head is None and head_uv is not None:
        box = next((b for b in boxes if _inside(head_uv, b)), None)
        if box is not None:
            head = ([float(v) for v in head_uv], 0.0, box)
    if head is None:
        return {"error": ("head_not_found", "no mallet head found on the mallet in the head image: look at the "
                          "head image and pass head_uv, the head's pixel")}
    huv, rho, box = head
    euv = _far_end(box, huv, rho)
    H, E = _on_plane(huv, Z_GRASP), _on_plane(euv, Z_GRASP)
    if np.linalg.norm(E[:2] - H[:2]) < 4 * max(rho, 1.0) * _m_per_px(huv, Z_GRASP):
        return {"error": ("not_found", f"the mallet's box {box} hardly reaches beyond its head: the handle "
                          "is hidden; move the arms out of the head camera's view of the mallet and call again")}
    return {"head": H, "end": E, "head_uv": [round(float(v), 1) for v in huv], "end_uv": [round(v, 1) for v in euv],
            "box": [float(v) for v in box], "head_r": rho * _m_per_px(huv, Z_GRASP) if rho else None}


def _update(robo, m):
    m2 = _measure(robo, m["head_uv"])
    if "error" in m2:
        m2 = dict(m)
        box = next((b for b in _mallet_boxes(robo) if _inside(m["head_uv"], b, margin=10)), None)
        if box is not None:
            m2["end"] = _on_plane(_far_end(box, m["head_uv"], 0.0), Z_GRASP)
    H, H2 = m["head"][:2], m2["head"][:2]
    a, b = m["end"][:2] - H, m2["end"][:2] - H2
    cos = float(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
    if np.linalg.norm(H2 - H) < SAME and cos > math.cos(math.radians(10)) and np.linalg.norm(a) > np.linalg.norm(b):
        m2["end"] = m["end"] + (m2["head"] - m["head"])
    return m2


def _grasp(m):
    H, E = m["head"][:2], m["end"][:2]
    G = H + ALONG * (E - H)
    v = H - G
    return G, math.degrees(math.atan2(v[1], v[0])), float(np.linalg.norm(v))


def _go(arm, q, q_other, xyz, rpy, speed=1.0, line=True):
    for only in ((True, False) if line else (False,)):
        p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                             speed=speed, line_only=only)
        if p.get("ok"):
            return np.asarray(p["path"][-1], float), int(p["steps"]) + 2
    return None


def _hidden(joints, point):
    eye = np.asarray(_HEAD.T_world_cam, float)[:3, 3]
    uv, dist = np.asarray(_pixel(point)), float(np.linalg.norm(np.asarray(point) - eye))
    f = float(_HEAD.K[0][0])
    for arm, q in joints.items():
        for (a, b), cap in zip(motion.capsules(arm, q), motion.CAPSULES):
            for t in np.linspace(0.0, 1.0, 7):
                c = a + (b - a) * t
                dc = float(np.linalg.norm(c - eye))
                if dc < dist and np.linalg.norm(np.asarray(_pixel(c)) - uv) < cap[3] * f / dc:
                    return True
    return False


def _strike_steps(arm, q, q_other, P, off, rpy, head_r):
    top = float(P[:, 2].max())
    z_clear, rest = top + CLEAR, top + (head_r or 0.0) - PRESS
    r = _go(arm, q, q_other, [*(P[0, :2] - off), z_clear], rpy)
    if r is None:
        return None
    q, total = r
    for k in range(8):
        t = P[k, :2] - off
        r = _go(arm, q, q_other, [t[0], t[1], rest], rpy, speed=0.6)
        if r is None:
            return None
        q, total = r[0], total + r[1]
        other = "right" if arm == "left" else "left"
        if _hidden({arm: q, other: q_other}, [*P[k, :2], rest]):
            return None
        if k < 7:
            n = P[k + 1, :2] - off
            r = _go(arm, q, q_other, [n[0], n[1], z_clear], rpy) or _go(arm, q, q_other, [n[0], n[1], top + LOWER_CLEAR], rpy)
            if r is None:
                return None
            q, total = r[0], total + r[1]
    return total


def _turns(yaw_from, turn):
    n = max(1, math.ceil(abs(turn) / MAX_TURN - 1e-9))
    return [yaw_from + turn * (i + 1) / n for i in range(n)]


def _plan(joints, arms, m, P, head_r):
    G, phi_h, dist = _grasp(m)
    row = P[7, :2] - P[0, :2]
    row_deg = math.degrees(math.atan2(row[1], row[0]))
    top = float(P[:, 2].max())
    best = None
    for arm in arms:
        other = "right" if arm == "left" else "left"
        q0, qo = joints[arm], joints[other]
        for side in (-90, 90):
            yaw_g = _wrap(phi_h + side)
            legs = [([G[0], G[1], Z_GRASP + HOVER], 2.0, False), ([G[0], G[1], Z_GRASP], CARRY, True),
                    ([G[0], G[1], Z_GRASP + TEST_LIFT], CARRY, True), ([G[0], G[1], top + CLEAR], CARRY, True)]
            q, n_grasp = q0, 0
            for xyz, speed, line in legs:
                r = _go(arm, q, qo, xyz, [0, 0, yaw_g], speed, line)
                if r is None:
                    break
                q, n_grasp = r[0], n_grasp + r[1]
            else:
                for delta in DELTAS:
                    phi_s = row_deg + (delta if arm == "left" else 180 - delta)
                    turn = _wrap(phi_s - phi_h)
                    if abs(turn) > 2 * MAX_TURN:
                        continue
                    qt, n_turn = q, 0
                    for yaw in _turns(yaw_g, turn):
                        r = _go(arm, qt, qo, [G[0], G[1], top + CLEAR], [0, 0, yaw], CARRY)
                        if r is None:
                            break
                        qt, n_turn = r[0], n_turn + r[1]
                    else:
                        off = dist * np.array([math.cos(math.radians(phi_s)), math.sin(math.radians(phi_s))])
                        yaw_s = _wrap(yaw_g + turn)
                        n_strike = _strike_steps(arm, qt, qo, P, off, [0, 0, yaw_s], head_r)
                        if n_strike is None:
                            continue
                        rank = (abs(turn) > MAX_TURN, abs(delta - DELTAS[0]), n_grasp + n_turn + n_strike)
                        if best is None or rank < best["rank"]:
                            best = {"rank": rank, "arm": arm, "side": side, "turn": turn, "yaw_strike": yaw_s,
                                    "phi_strike": phi_s, "steps": [n_grasp, n_turn, n_strike]}
    return best


def _gap(robo, arm):
    return float(_res(robo.status()).get("arms", {}).get(arm, {}).get("gap") or 0.0)
