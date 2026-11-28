"""Policy-side IK for the RoboDojo ARX X5A arm (6 revolute joints, base_link -> link6), numpy only.

Why: the sim's cuRobo IK returns any of many equivalent solutions (joint limits are +-10 rad, so 2*pi-shifted
copies are valid) and ranks them by pose error only, so consecutive steps can jump a full turn or to the other
arm configuration and the arm visibly swings. Here every solve is seeded from the arm's current joints, every
converged solution is unwrapped to the 2*pi-equivalent nearest the current joints (inside the limits), and the
converged solution nearest the current joints wins. If nothing converges the caller holds the previous command,
which is what the sim does when cuRobo fails.

Frames: poses are [x, y, z, qw, qx, qy, qz] of link6 in the arm's base_link frame (cuRobo's base frame; the
sim's planner frame_bias is 0 for x5).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

TWO_PI = 2.0 * np.pi
# Joint-range box used by the range-limited solver.
RANGE_BOX = (np.array([-1.3732266902923584, -0.2139831896439195, -0.09439824606589974, -2.205222654342651,
                      -1.6980141878128052, -2.9846210956573485]),
            np.array([1.4385277509689331, 2.9088459491729735, 2.9629638749122593, 2.018492031097412,
                      1.6528064489364624, 3.0448020285366995]))
JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


def _rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat_to_mat(q):
    """q: (..., 4) wxyz -> (..., 3, 3)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_to_quat(R):
    """(3, 3) -> wxyz with w >= 0."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q if q[0] >= 0 else -q


def _rot_log(R):
    """(S, 3, 3) -> rotation vectors (S, 3)."""
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    s = np.sin(ang)
    small = s < 1e-6
    k = np.where(small, 0.5, ang / (2.0 * np.where(small, 1.0, s)))
    out = v * k[:, None]
    # near pi: recover the axis from the symmetric part
    nearpi = ang > np.pi - 1e-3
    if np.any(nearpi):
        for i in np.nonzero(nearpi)[0]:
            B = (R[i] + np.eye(3)) / 2.0
            ax = np.sqrt(np.clip(np.diag(B), 0, None))
            j = int(np.argmax(ax))
            ax = B[:, j] / max(np.sqrt(B[j, j]), 1e-9)
            out[i] = ax / np.linalg.norm(ax) * ang[i]
    return out


class X5Collision:
    """cuRobo-equivalent collision check for one X5 arm, from the same curobo.yml the sim's IK uses.
    Self-collision: spheres of every link pair not in self_collision_ignore (radius + self_collision_buffer[link]).
    World: the sim's IK scene is one table cuboid (3 x 3 x 0.05 m, centred on the arm base, top at table_top_z in
    the base frame); a sphere (radius + collision_sphere_buffer) collides when it reaches below the top surface."""

    LINKS = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6")

    def __init__(self, kin: "X5Kinematics", yml_path: str, urdf_path: str, table_top_z: float, table_half=1.5):
        import yaml

        k = yaml.safe_load(open(yml_path))["robot_cfg"]["kinematics"]
        root = ET.parse(urdf_path).getroot()
        js = {j.find("child").get("link"): j for j in root.findall("joint")}  # child link -> joint
        self.kin = kin
        # extra fixed links: name -> (parent link, 4x4 offset)
        self.fixed = {}
        for name in k["collision_link_names"]:
            if name in self.LINKS:
                continue
            j = js[name]
            o = j.find("origin")
            T = np.eye(4)
            T[:3, :3] = _rpy_to_mat(*[float(v) for v in (o.get("rpy") or "0 0 0").split()])
            T[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
            self.fixed[name] = (j.find("parent").get("link"), T)
        self.link_names = list(self.LINKS) + [n for n in k["collision_link_names"] if n not in self.LINKS]
        lidx = {n: i for i, n in enumerate(self.link_names)}
        sb = k.get("self_collision_buffer") or {}
        wb = float(k.get("collision_sphere_buffer") or 0.0)
        sph_link, sph_c, sph_rs, sph_rw = [], [], [], []
        for name in k["collision_link_names"]:
            for s in k["collision_spheres"].get(name, []):
                r = float(s["radius"])
                if r <= 0:
                    continue
                sph_link.append(lidx[name])
                sph_c.append([float(v) for v in s["center"]])
                sph_rs.append(r + float(sb.get(name, 0.0)))
                sph_rw.append(r + wb)
        self.sph_link = np.array(sph_link)
        self.sph_c = np.array(sph_c)
        self.sph_rs = np.array(sph_rs)
        self.sph_rw = np.array(sph_rw)
        ign = k.get("self_collision_ignore") or {}
        skip = {(a, b) for a, bs in ign.items() for b in (bs or [])}
        skip |= {(b, a) for a, b in skip}
        names = k["collision_link_names"]
        ok_pairs = {tuple(sorted((lidx[a], lidx[b]))) for ai, a in enumerate(names) for b in names[ai + 1:]
                    if (a, b) not in skip}
        ii, jj = np.triu_indices(len(sph_link), k=1)
        la, lb = self.sph_link[ii], self.sph_link[jj]
        keep = np.array([(min(x, y), max(x, y)) in ok_pairs for x, y in zip(la, lb)])
        self.pi, self.pj = ii[keep], jj[keep]
        self.rsum = self.sph_rs[self.pi] + self.sph_rs[self.pj]
        self.table_top_z = float(table_top_z)
        self.table_half = float(table_half)

    def sphere_centers(self, q):
        """q: (S, 6) -> sphere centres in the base frame (S, N, 3)."""
        F = self.kin.link_frames(q)  # (S, 7, 4, 4)
        frames = [F[:, i] for i in range(F.shape[1])]
        name_to = {n: i for i, n in enumerate(self.link_names)}
        for name in self.link_names[len(self.LINKS):]:
            parent, T = self.fixed[name]
            frames.append(frames[name_to[parent]] @ T)
        F = np.stack(frames, axis=1)  # (S, L, 4, 4)
        Fs = F[:, self.sph_link]  # (S, N, 4, 4)
        return np.einsum("snij,nj->sni", Fs[:, :, :3, :3], self.sph_c) + Fs[:, :, :3, 3]

    def collides(self, q):
        """q: (S, 6) -> bool (S,): self-collision or table collision."""
        c = self.sphere_centers(np.atleast_2d(q))
        d = np.linalg.norm(c[:, self.pi] - c[:, self.pj], axis=2)
        self_hit = (d < self.rsum[None]).any(axis=1)
        over = (np.abs(c[:, :, 0]) <= self.table_half + self.sph_rw) & (np.abs(c[:, :, 1]) <= self.table_half + self.sph_rw)
        table_hit = ((c[:, :, 2] - self.sph_rw[None] < self.table_top_z) & over).any(axis=1)
        return self_hit | table_hit

    def detail(self, q):
        """Diagnostics for one configuration: (self collision?, table collision?, min self clearance m, min table clearance m)."""
        c = self.sphere_centers(np.atleast_2d(q))[0]
        d = np.linalg.norm(c[self.pi] - c[self.pj], axis=1) - self.rsum
        t = c[:, 2] - self.sph_rw - self.table_top_z
        return bool((d < 0).any()), bool((t < 0).any()), float(d.min()), float(t.min())


class X5Kinematics:
    def __init__(self, urdf_path: str):
        root = ET.parse(urdf_path).getroot()
        js = {j.get("name"): j for j in root.findall("joint")}
        self.origins, self.axes, lo, hi = [], [], [], []
        for name in JOINTS:
            j = js[name]
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()])
            rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
            T = np.eye(4)
            T[:3, :3] = _rpy_to_mat(*rpy)
            T[:3, 3] = xyz
            self.origins.append(T)
            self.axes.append(np.array([float(v) for v in j.find("axis").get("xyz").split()]))
            lim = j.find("limit")
            lo.append(float(lim.get("lower")))
            hi.append(float(lim.get("upper")))
        self.lower, self.upper = np.array(lo), np.array(hi)

    def fk_frames(self, q):
        """q: (S, 6) -> (T_ee (S,4,4), joint axes in base (S,6,3), joint positions in base (S,6,3))."""
        q = np.atleast_2d(np.asarray(q, float))
        S = q.shape[0]
        T = np.tile(np.eye(4), (S, 1, 1))
        axes = np.zeros((S, 6, 3))
        pos = np.zeros((S, 6, 3))
        for i in range(6):
            T = T @ self.origins[i]
            a = self.axes[i]
            axes[:, i] = T[:, :3, :3] @ a
            pos[:, i] = T[:, :3, 3]
            # rotation about the local axis by q_i (Rodrigues)
            c, s = np.cos(q[:, i]), np.sin(q[:, i])
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            Rj = np.eye(3)[None] + s[:, None, None] * K[None] + (1 - c)[:, None, None] * (K @ K)[None]
            Tj = np.tile(np.eye(4), (S, 1, 1))
            Tj[:, :3, :3] = Rj
            T = T @ Tj
        return T, axes, pos

    def link_frames(self, q):
        """q: (S, 6) -> (S, 7, 4, 4): frames of base_link, link1..link6 in the base frame."""
        q = np.atleast_2d(np.asarray(q, float))
        S = q.shape[0]
        T = np.tile(np.eye(4), (S, 1, 1))
        out = [T.copy()]
        for i in range(6):
            T = T @ self.origins[i]
            a = self.axes[i]
            c, s = np.cos(q[:, i]), np.sin(q[:, i])
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            Rj = np.eye(3)[None] + s[:, None, None] * K[None] + (1 - c)[:, None, None] * (K @ K)[None]
            Tj = np.tile(np.eye(4), (S, 1, 1))
            Tj[:, :3, :3] = Rj
            T = T @ Tj
            out.append(T.copy())
        return np.stack(out, axis=1)

    def fk(self, q):
        """q: (6,) or (S, 6) -> pose(s) [x, y, z, qw, qx, qy, qz]."""
        T, _, _ = self.fk_frames(q)
        out = np.array([np.concatenate([t[:3, 3], mat_to_quat(t[:3, :3])]) for t in T])
        return out[0] if np.asarray(q).ndim == 1 else out

    def unwrap(self, q, ref):
        """Shift each joint by k*2pi to the value nearest ref, keeping it inside the limits."""
        q = np.asarray(q, float)
        u = ref + np.remainder(q - ref + np.pi, TWO_PI) - np.pi
        ok = (u >= self.lower) & (u <= self.upper)
        return np.where(ok, u, q)

    def solve(self, target_pose, q_cur, q_prev=None, pos_tol=1e-3, rot_tol=0.02, iters=60, n_random=6,
              rng=None, collision=None, n_random_collision=26, max_jump=None):
        """IK for one arm. Returns (q, info). q is None when no acceptable solution was found.
        Seeds: current joints, previous command, then current joints + random perturbations (only if needed).
        Acceptable = converged (pos_tol m, rot_tol rad) and, when `collision` (X5Collision) is given, free of
        self-collision and table collision. Among acceptable solutions (each unwrapped to the 2pi-equivalent nearest
        q_cur) the one nearest q_cur wins. max_jump (rad, 1119): solutions farther than this from q_cur (max abs joint
        difference) are not acceptable either; when nothing is left the solve fails with reason "jump" (caller holds)."""
        q_cur = np.asarray(q_cur, float)
        tp = np.asarray(target_pose, float)
        R_t = quat_to_mat(tp[3:7])
        p_t = tp[:3]
        seeds = [q_cur] + ([np.asarray(q_prev, float)] if q_prev is not None else [])

        def accept(qs, ep, er):
            conv = (ep < pos_tol) & (er < rot_tol)
            cand = np.stack([self.unwrap(qq, q_cur) for qq in qs])
            free = np.ones(len(qs), bool)
            if collision is not None and conv.any():
                free[conv] = ~collision.collides(cand[conv])
            if max_jump:
                free &= np.abs(cand - q_cur).max(axis=1) <= max_jump
            return cand, conv, conv & free

        q, err_p, err_r = self._lm(np.stack(seeds), p_t, R_t, iters)
        cand, conv, good = accept(q, err_p, err_r)
        tried = len(seeds)
        if not good.any() and n_random:
            rng = rng or np.random.default_rng(0)
            extra = q_cur[None] + rng.uniform(-np.pi, np.pi, size=(n_random, 6))
            extra = np.clip(extra, self.lower, self.upper)
            q2, ep2, er2 = self._lm(extra, p_t, R_t, iters)
            c2, cv2, g2 = accept(q2, ep2, er2)
            cand, conv, good = np.concatenate([cand, c2]), np.concatenate([conv, cv2]), np.concatenate([good, g2])
            err_p, err_r = np.concatenate([err_p, ep2]), np.concatenate([err_r, er2])
            tried += n_random
        if not good.any() and conv.any() and collision is not None and n_random_collision:
            # reachable but every solution found so far collides: search wider, like cuRobo's 32 seeds
            rng = rng or np.random.default_rng(0)
            extra = rng.uniform(self.lower, self.upper, size=(n_random_collision, 6))
            extra = np.clip(np.where(np.abs(extra) > np.pi, np.remainder(extra + np.pi, TWO_PI) - np.pi, extra),
                            self.lower, self.upper)
            q3, ep3, er3 = self._lm(extra, p_t, R_t, iters)
            c3, cv3, g3 = accept(q3, ep3, er3)
            cand, conv, good = np.concatenate([cand, c3]), np.concatenate([conv, cv3]), np.concatenate([good, g3])
            err_p, err_r = np.concatenate([err_p, ep3]), np.concatenate([err_r, er3])
            tried += n_random_collision
        info = {"seeds": tried, "n_ok": int(conv.sum()), "n_free": int(good.sum()),
                "err_p": float(err_p.min()), "err_r": float(err_r.min())}
        if not good.any():
            info["reason"] = ("jump" if max_jump else "collision") if conv.any() else "no_convergence"
            return None, info
        d = np.where(good, np.abs(cand - q_cur).max(axis=1), np.inf)
        best = int(np.argmin(d))
        info["d_cur"] = float(d[best])
        return cand[best], info

    def set_box(self, lower=None, upper=None):
        """Tighten the joint limits (default: RANGE_BOX). Every solve then stays inside the box."""
        lo, hi = RANGE_BOX if lower is None else (np.asarray(lower, float), np.asarray(upper, float))
        self.lower, self.upper = np.maximum(self.lower, lo), np.minimum(self.upper, hi)

    def solve_range(self, target_pose, q_ref, max_step=0.2, collision=None, pos_tol=1e-3, rot_tol=0.02, iters=60,
                   max_lift=0.06):
        """Range-limited IK; call set_box() first. Always returns a command (q, info):
        the unique in-box solution of the target (or the closest in-box pose), approached by at most max_step rad per
        call from q_ref; if that command collides, the target is lifted (base-frame +z, bisection up to max_lift) until
        it is clear, else the step is shortened along the joint segment; a command never goes deeper into collision
        than q_ref already is. info["status"]: ok (target reached) | step (rate-limited) | outbox (target has no
        in-box solution) | lift | backoff | hold."""
        tp = np.asarray(target_pose, float)
        R_t = quat_to_mat(tp[3:7] / np.linalg.norm(tp[3:7]))
        p_t = tp[:3].copy()
        c = np.clip(np.asarray(q_ref, float), self.lower, self.upper)
        centre = 0.5 * (self.lower + self.upper)

        def ik_box(p):
            sol, ep, er = self._lm(np.stack([c, centre]), p, R_t, iters)
            conv = (ep < pos_tol) & (er < rot_tol)
            if conv.any():
                i = int(np.argmin(np.where(conv, np.abs(sol - c).max(axis=1), np.inf)))
            else:
                i = int(np.argmin(ep + 0.2 * er))
            return sol[i], bool(conv[i])

        def step(q):
            d = q - c
            m = float(np.abs(d).max())
            return (q, False) if m <= max_step else (c + d * (max_step / m), True)

        def clearance(q):
            _, _, d_self, d_table = collision.detail(q)
            return min(d_self, d_table)

        q_star, reached = ik_box(p_t)
        q, limited = step(q_star)
        info = {"mode": "range", "status": "ok" if reached and not limited else ("step" if limited else "outbox"),
                "seeds": 2, "n_ok": int(reached), "n_free": int(reached), "lift": 0.0,
                "d_star": float(np.abs(q_star - c).max())}
        if collision is not None and clearance(q) < 0:
            floor = min(0.0, clearance(c))
            lo, hi, best = 0.0, float(max_lift), None
            for _ in range(6):
                m = 0.5 * (lo + hi)
                qm, _ = step(ik_box(p_t + np.array([0.0, 0.0, m]))[0])
                if clearance(qm) >= floor:
                    hi, best = m, qm
                else:
                    lo = m
            if best is not None:
                q = best
                info.update(status="lift", lift=round(hi, 4), n_free=0)
            else:
                a_lo, a_hi = 0.0, 1.0
                for _ in range(6):
                    m = 0.5 * (a_lo + a_hi)
                    if clearance(c + m * (q - c)) >= floor:
                        a_lo = m
                    else:
                        a_hi = m
                q = c + a_lo * (q - c)
                info.update(status="backoff" if a_lo > 0 else "hold", n_free=0)
        T, _, _ = self.fk_frames(q[None])
        info["err_p"] = float(np.linalg.norm(p_t - T[0, :3, 3]))
        info["err_r"] = float(np.linalg.norm(_rot_log((R_t @ T[0, :3, :3].T)[None])[0]))
        info["d_cur"] = float(np.abs(q - c).max())
        return q, info

    def _lm(self, q0, p_t, R_t, iters):
        """Damped least squares from each seed in q0 (S, 6). Returns (q, pos err m, rot err rad)."""
        q = np.array(q0, float)
        lam = np.full(q.shape[0], 1e-2)
        W = np.array([1, 1, 1, 0.2, 0.2, 0.2])  # 1 rad ~ 0.2 m
        for _ in range(iters):
            T, axes, pos = self.fk_frames(q)
            p = T[:, :3, 3]
            e_p = p_t[None] - p
            e_r = _rot_log(R_t[None] @ np.transpose(T[:, :3, :3], (0, 2, 1)))
            ep_n, er_n = np.linalg.norm(e_p, axis=1), np.linalg.norm(e_r, axis=1)
            if np.all((ep_n < 2e-4) & (er_n < 2e-3)):
                break
            Jv = np.cross(axes, p[:, None, :] - pos)  # (S, 6, 3)
            J = np.concatenate([Jv, axes], axis=2).transpose(0, 2, 1) * W[None, :, None]  # (S, 6x6)
            e = np.concatenate([e_p, e_r], axis=1) * W[None]
            JJt = J @ np.transpose(J, (0, 2, 1))
            x = np.linalg.solve(JJt + (lam ** 2)[:, None, None] * np.eye(6)[None], e[..., None])[..., 0]
            dq = np.einsum("sji,sj->si", J, x)
            step = np.abs(dq).max(axis=1, keepdims=True)
            dq = dq * np.minimum(1.0, 0.5 / np.maximum(step, 1e-12))  # cap 0.5 rad per iteration
            q = np.clip(q + dq, self.lower, self.upper)
        T, _, _ = self.fk_frames(q)
        e_p = np.linalg.norm(p_t[None] - T[:, :3, 3], axis=1)
        e_r = np.linalg.norm(_rot_log(R_t[None] @ np.transpose(T[:, :3, :3], (0, 2, 1))), axis=1)
        return q, e_p, e_r
