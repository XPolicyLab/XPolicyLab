"""Policy-side part of the estimated depth: keeps earlier wrist-camera frames (RGB + calibration only), chooses which of
them to pair with the current frame, and asks the stereo service for a depth image. numpy + stdlib only.

Enabled with SPARSE_DEPTH_SOURCE=stereo (service URL in SPARSE_STEREO_URL, default http://127.0.0.1:18810). In that mode the
simulator depth is never written to an observation."""
import io
import json
import os
import urllib.request

import numpy as np

WRIST = ('cam_left_wrist', 'cam_right_wrist')
GRASP_OFFSET_M = 0.145      # grasp point = gripper pose origin + this along its x axis
TABLE_Z = 0.765


def enabled():
    return os.environ.get('SPARSE_DEPTH_SOURCE', '').lower() == 'stereo'


def _arr(v):
    if hasattr(v, 'detach'):
        v = v.detach().cpu().numpy()
    return np.asarray(v)


class RobotMask:
    """World spheres covering both arms, from their joint states (the controller's URDF and collision spheres; no
    scene information). Used to keep the robot itself out of the scene memory."""
    def __init__(self):
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location('sparse_robot_collision', Path(__file__).resolve().parent.parent / 'controller' / 'collision.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.geo = mod.RobotGeometry()
        self.base = {}

    def spheres(self, observation):
        C, Rd = [], []
        for arm in ('left', 'right'):
            q = _arr(observation['state'][f'{arm}_arm_joint_state']).reshape(-1)[:6].astype(float)
            g = float(_arr(observation['state'][f'{arm}_ee_joint_state']).reshape(-1)[0])
            fr = self.geo.frames(q, 0.044 * g)
            if arm not in self.base:      # the arm base does not move: from the reported gripper pose, once
                Te, T6 = _quat_matrix(_arr(observation['state'][f'{arm}_ee_pose'])), fr['link6']
                Rb = Te[:3, :3] @ T6[:3, :3].T
                self.base[arm] = (Rb, Te[:3, 3] - Rb @ T6[:3, 3])
            Rb, ob = self.base[arm]
            for link, sph in self.geo.spheres.items():
                T = fr[link]
                for s_ in sph:
                    C.append(ob + Rb @ (T[:3, :3] @ np.asarray(s_['center'], float) + T[:3, 3]))
                    Rd.append(float(s_['radius']))
        return np.asarray(C), np.asarray(Rd)


def _sphere_discs(K, T, shape, C, Rd, margin):
    """Per pixel: depth of the front of the nearest robot sphere along the optical axis (+inf where none)."""
    H, W = shape
    front = np.full((H, W), np.inf)
    if not len(C):
        return front
    Pc = (np.c_[C, np.ones(len(C))] @ np.linalg.inv(T).T)[:, :3]
    for (x_, y_, z_), r_ in zip(Pc, np.asarray(Rd) + margin):
        zc = -z_
        if zc < 0.01:
            continue
        uc, vc, rp = K[0, 2] + K[0, 0] * x_ / zc, K[1, 2] - K[1, 1] * y_ / zc, K[0, 0] * r_ / zc
        u0, u1, v0, v1 = int(max(0, uc - rp)), int(min(W, uc + rp + 1)), int(max(0, vc - rp)), int(min(H, vc + rp + 1))
        if u0 >= u1 or v0 >= v1:
            continue
        vv, uu = np.mgrid[v0:v1, u0:u1]
        rho2 = ((uu + 0.5 - uc) ** 2 + (vv + 0.5 - vc) ** 2) * (zc / K[0, 0]) ** 2
        f = np.where(rho2 < r_ * r_, zc - np.sqrt(np.maximum(r_ * r_ - rho2, 0.0)), np.inf)
        front[v0:v1, u0:u1] = np.minimum(front[v0:v1, u0:u1], f)
    return front


def clean_wrist(d, cam, K, T, robot, grasp_point, closed, static_ok=None):
    """Remove from a wrist camera's estimated depth what is not the static scene: its own arm and fingers (rigid
    with the camera: their 'depth' is meaningless), a held part (what is nearer than just beyond the grasp point while
    the gripper is closed, unless `static_ok` says it behaves like the static scene) and the other arm (it moves on its own)."""
    if d is None:
        return None
    d = np.array(d, np.float32, copy=True)
    K, T = np.asarray(K, float), np.asarray(T, float)
    if robot is not None and len(robot[0]):
        C, Rd = robot
        n = len(C) // 2
        own = slice(0, n) if cam == 'cam_left_wrist' else slice(n, None)
        oth = slice(n, None) if cam == 'cam_left_wrist' else slice(0, n)
        own_px = np.isfinite(_sphere_discs(K, T, d.shape, C[own], Rd[own], 0.003))
        if static_ok is not None:      # the collision spheres are wider than the fingers: keep what is confirmed scene
            own_px &= ~static_ok
        d[own_px] = np.inf
        f = _sphere_discs(K, T, d.shape, C[oth], Rd[oth], 0.01)
        d[np.isfinite(f) & (d > f - 0.01)] = np.inf
    if closed:
        dist = float(-(np.linalg.inv(T) @ np.r_[np.asarray(grasp_point, float), 1.0])[2])
        near = d < dist + 0.05
        if static_ok is not None:      # a thing that stands still between closed fingers (a nut on its bolt) keeps its depth
            near &= ~static_ok
        d[near] = np.inf
    return d


class FrameHistory:
    """Key frames per wrist camera: a frame is kept when the camera moved >= 3 mm or turned >= 1 deg since the last kept
    one. A gripper command change of either arm marks a possible scene change: older frames are not used any more."""
    def __init__(self, max_frames=320, min_move=0.003, min_turn_deg=1.0):
        self.frames = {c: [] for c in WRIST}      # dicts: step, rgb, K, T
        self.max_frames, self.min_move, self.min_turn = max_frames, min_move, np.radians(min_turn_deg)
        self.step = -1
        self.cut = 0                               # frames with step < cut are stale
        self._grip = None
        self.use_cut = os.environ.get('SPARSE_STEREO_CUT_ON_GRIPPER', '0') == '1'
        self.held = HeldHistory()
        self.scene = None          # SceneMap, created on first use (defined below)
        self.memory = os.environ.get('SPARSE_STEREO_MEMORY', '1') == '1'
        self.extra = int(os.environ.get('SPARSE_STEREO_MEMORY_EXTRA', '2'))   # views passed on the way, measured per observation
        self._last_pub = -1
        self._rob = None
        try:
            self.robot = RobotMask() if self.memory else None
        except Exception:  # noqa: BLE001 - without the robot model the memory still works (colour tests only)
            self.robot = None
        self.memory_wrist = os.environ.get('SPARSE_STEREO_MEMORY_WRIST', '0') == '1'   # also complete wrist views from memory
        self.motion = os.environ.get('SPARSE_STEREO_MOTION', '1') == '1'   # things moving by themselves get no depth
        self.head_buf = []         # (step, half-size blurred head image, robot spheres, grasp points) of the last steps

    def grasp_point(self, observation, arm):
        T = _quat_matrix(_arr(observation['state'][f'{arm}_ee_pose']))
        return T[:3, 3] + GRASP_OFFSET_M * T[:3, 0]

    def add(self, observation):
        self.step += 1
        grip = np.array([float(_arr(observation['state'][f'{a}_ee_joint_state']).reshape(-1)[0]) for a in ('left', 'right')])
        if self._grip is not None and self.scene is not None:
            for k, a in enumerate(('left', 'right')):
                if self._grip[k] - grip[k] > 0.01:      # closing: what is taken or pushed there is no longer where it was
                    self.scene.forget(self.grasp_point(observation, a), 0.05, TABLE_Z + 0.003)
                elif grip[k] - self._grip[k] > 0.01:    # opening: something was put down here; what was there is covered
                    self.scene.forget(self.grasp_point(observation, a), 0.12, TABLE_Z + 0.003, reach=0.0)
        if self._grip is not None and self.use_cut and np.abs(grip - self._grip).max() > 0.02:
            self.cut = self.step
        self._grip = grip
        if self.robot is not None:
            try:
                self._rob = self.robot.spheres(observation)
            except Exception:  # noqa: BLE001
                self._rob = None
        self.held.add(observation, self.step)
        if self.motion:
            try:
                self.head_buf.append((self.step, _blur3(_arr(observation['vision']['cam_head']['color'])[::2, ::2, :3]), self._rob,
                                      np.stack([self.grasp_point(observation, a) for a in ('left', 'right')])))
                del self.head_buf[:-16]
            except Exception:  # noqa: BLE001
                self.head_buf = []
        for cam in WRIST:
            v = observation['vision'][cam]
            T = _arr(v['extrinsic_matrix']).astype(float)
            fr = self.frames[cam]
            if fr and fr[-1]['step'] >= self.cut:
                last = fr[-1]['T']
                move = np.linalg.norm(T[:3, 3] - last[:3, 3])
                turn = np.arccos(np.clip((np.trace(T[:3, :3].T @ last[:3, :3]) - 1) / 2, -1, 1))
                if move < self.min_move and turn < self.min_turn:
                    continue
            fr.append({'step': self.step, 'rgb': _arr(v['color'])[..., :3].astype(np.uint8).copy(),
                       'K': _arr(v['intrinsic_matrix']).astype(float).copy(), 'T': T.copy(), 'rob': self._rob,
                       'gp': self.grasp_point(observation, cam.split('_')[1]), 'closed': bool(grip[WRIST.index(cam)] < 0.95)})
            if len(fr) > self.max_frames:
                del fr[0]

    def select(self, cam, T_ref, max_pairs=8, nb=8, nbands=6, lo=0.006, hi=0.12):
        """Earlier frames to pair with the current one: for each baseline direction (8 bins around the optical axis)
        and each of six baseline-length bands (6 mm - 12 cm, log scale) the best frame (most sideways, least
        rotation); then up to max_pairs of them, cycling through the bands from long to short. Several lengths matter:
        a close object leaves the other image with a long baseline, a far one needs it for precision."""
        T_ref = np.asarray(T_ref, float)
        C0, R0 = T_ref[:3, 3], T_ref[:3, :3]
        ax, ay, az = R0[:, 0], -R0[:, 1], -R0[:, 2]      # image right, image down, optical axis (world)
        best = {}
        for idx, f in enumerate(self.frames[cam]):
            if f['step'] < self.cut:
                continue
            b = f['T'][:3, 3] - C0
            n = np.linalg.norm(b)
            if not lo <= n <= hi:
                continue
            zi = -f['T'][:3, 2]
            lat = min(np.sqrt(max(0, 1 - (b @ az / n) ** 2)), np.sqrt(max(0, 1 - (b @ zi / n) ** 2)))
            rot = np.degrees(np.arccos(np.clip(zi @ az, -1, 1)))
            if lat < np.sin(np.radians(25)) or rot > 30:
                continue
            band = min(nbands - 1, int(nbands * np.log(n / lo) / np.log(hi / lo)))
            k = (int(((np.arctan2(b @ ay, b @ ax) % (2 * np.pi) + np.pi / nb) % (2 * np.pi)) / (2 * np.pi / nb)), band)
            s = lat - 0.01 * rot
            if k not in best or s > best[k][1]:
                best[k] = (idx, s)
        out = []
        bands = sorted({k[1] for k in best}, reverse=True)
        while len(out) < max_pairs:
            added = False
            for bnd in bands:
                c = [v for k, v in best.items() if k[1] == bnd and v[0] not in out]
                if c and len(out) < max_pairs:
                    out.append(max(c, key=lambda v: v[1])[0])
                    added = True
            if not added:
                break
        return [self.frames[cam][i] for i in out]

    def depth(self, cam, vision, timeout_s=60.0):
        """(depth float32 with +inf = unknown, info dict) for the CURRENT image of `cam`; (None, info) when impossible."""
        rgb = _arr(vision[cam]['color'])[..., :3].astype(np.uint8)
        K, T = _arr(vision[cam]['intrinsic_matrix']).astype(float), _arr(vision[cam]['extrinsic_matrix']).astype(float)
        return self.depth_of(cam, rgb, K, T, timeout_s)

    def depth_of(self, cam, rgb, K, T, timeout_s=60.0):
        """The same for any image of `cam` with known pose (the present one or a kept earlier frame)."""
        srcs = self.select(cam, T)
        info = {'camera': cam, 'frames_kept': len(self.frames[cam]), 'pairs_requested': len(srcs),
                'source_steps': [f['step'] for f in srcs], 'current_step': self.step, 'stale_before_step': self.cut}
        if len(srcs) < 2:
            return None, dict(info, reason='fewer than two usable earlier views of this camera')
        buf = io.BytesIO()
        np.savez(buf, ref_rgb=rgb, ref_K=K, ref_T=T, src_rgb=np.stack([f['rgb'] for f in srcs]),
                 src_T=np.stack([f['T'] for f in srcs]), src_K=np.stack([f['K'] for f in srcs]))
        url = os.environ.get('SPARSE_STEREO_URL', 'http://127.0.0.1:18810').rstrip('/') + '/depth'
        try:
            req = urllib.request.Request(url, data=buf.getvalue(), headers={'Content-Type': 'application/octet-stream'})
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                z = np.load(io.BytesIO(r.read()), allow_pickle=False)
            info.update(json.loads(str(z['info'])))
            return z['depth'].astype(np.float32), info
        except Exception as exc:
            return None, dict(info, reason='stereo service failed: ' + repr(exc)[:200])


    def moving_head(self, observation):
        """Full-size bool mask of head-image pixels where something other than the robot moved during the last
        steps (changed against the image 4 and 12 steps ago); None when that cannot be told yet."""
        if not self.motion or len(self.head_buf) < 5:
            return None
        step, now, rob, gps = self.head_buf[-1]
        v = observation['vision']['cam_head']
        K, T = _arr(v['intrinsic_matrix']).astype(float).copy(), _arr(v['extrinsic_matrix']).astype(float)
        K[:2] *= 0.5
        H, W = now.shape[:2]
        M, used = np.ones((H, W), bool), 0
        for back in (4, 12):
            old = [b for b in self.head_buf if b[0] <= step - back]
            if not old:
                continue
            o, used = old[-1], used + 1
            diff = ~_same_colour(now, o[1], chroma=0.04, lo=0.75, hi=1.33)
            for rb, gp in ((rob, gps), (o[2], o[3])):
                if rb is not None and len(rb[0]):
                    diff &= ~np.isfinite(_sphere_discs(K, T, (H, W), rb[0], rb[1], 0.06))
                diff &= ~np.isfinite(_sphere_discs(K, T, (H, W), np.asarray(gp, float), np.full(len(gp), 0.12), 0.0))
            M &= diff
        if not used:
            return None
        q = np.pad(M, 1)
        M = np.all([q[i:i + H, j:j + W] for i in range(3) for j in range(3)], 0)       # drop single pixels
        q = np.pad(M, 3)
        M = np.any([q[i:i + H, j:j + W] for i in range(7) for j in range(7)], 0)       # and cover the thing's edge
        Hf, Wf = _arr(v['color']).shape[:2]
        return np.repeat(np.repeat(M, 2, 0), 2, 1)[:Hf, :Wf]

    @staticmethod
    def _rays_through(mov, Kh, Th, K, T, shape, step=4):
        """Pixels of camera (K, T) whose viewing ray, between 5 cm and 1 m, passes through the head-image area `mov`."""
        H, W = shape
        Hh, Wh = mov.shape
        q = np.pad(mov, 8)
        wide = np.any([q[i:i + Hh, j:j + Wh] for i in range(0, 17, 4) for j in range(0, 17, 4)], 0)
        vs, us = np.mgrid[0:H:step, 0:W:step]
        ray = np.stack([(us + .5 - K[0, 2]) / K[0, 0], -(vs + .5 - K[1, 2]) / K[1, 1], -np.ones(us.shape)], -1).reshape(-1, 3)
        hit = np.zeros(len(ray), bool)
        for z in np.geomspace(0.05, 1.0, 16):
            Pw = (np.c_[ray * z, np.ones(len(ray))] @ T.T)[:, :3]
            u, v, zz = SceneMap._project(Pw, Kh, Th)
            ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
            ins = (zz > 0.03) & (ui >= 0) & (ui < Wh) & (vi >= 0) & (vi < Hh)
            hit[ins] |= wide[vi[ins], ui[ins]]
        return np.repeat(np.repeat(hit.reshape(us.shape), step, 0), step, 1)[:H, :W]

    def static_check(self, cam, vision, depth, max_frames=6):
        """Per pixel: does the estimated depth behave like the static scene? True only where that can be told: the
        point predicted from the depth is found with the same colour in earlier frames of this camera AND it moved
        at least 6 px in the image between them (something fixed to the camera would not move). None if no frames."""
        if depth is None:
            return None
        cur = _blur3(_arr(vision[cam]['color']))
        K, T = _arr(vision[cam]['intrinsic_matrix']).astype(float), _arr(vision[cam]['extrinsic_matrix']).astype(float)
        H, W = cur.shape[:2]
        fr = [f for f in self.frames[cam][-120:] if f['step'] >= self.cut and np.linalg.norm(f['T'][:3, 3] - T[:3, 3]) > 0.02]
        if len(fr) < 2:
            return None
        fr.sort(key=lambda f: -np.linalg.norm(f['T'][:3, 3] - T[:3, 3]))
        pick = fr[::max(1, len(fr) // max_frames)][:max_frames]
        dd = np.where(np.isfinite(depth), depth, np.nan).astype(float)
        vs, us = np.mgrid[0:H, 0:W]
        Pw = (np.stack([(us + .5 - K[0, 2]) / K[0, 0] * dd, -(vs + .5 - K[1, 2]) / K[1, 1] * dd, -dd, np.ones_like(dd)], -1).reshape(-1, 4) @ T.T)[:, :3]
        good = np.zeros(H * W, np.int16)
        seen = np.zeros(H * W, np.int16)
        fin = np.isfinite(Pw[:, 0])
        for f in pick:
            fb = _blur3(f['rgb'])
            with np.errstate(invalid='ignore', divide='ignore'):
                u, v, zz = SceneMap._project(np.nan_to_num(Pw), f['K'], f['T'])
            ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
            ins = fin & (zz > 0.03) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            moved = np.hypot(u - (us.ravel() + .5), v - (vs.ravel() + .5)) >= 6.0
            idx = np.nonzero(ins & moved)[0]
            seen[idx] += 1
            ok = _same_colour(fb[vi[idx], ui[idx]], cur.reshape(-1, 3)[idx], chroma=0.05, lo=0.6, hi=1.7)
            # ... and the same pixel of that frame must NOT look the same unless the surroundings are uniform anyway
            good[idx[ok]] += 1
        return ((seen >= 2) & (good >= np.maximum(2, 0.7 * seen))).reshape(H, W)

    def held_mask(self, observation, arm, scene_depth=None, min_frames=2):
        """Pixels of `arm`'s own wrist camera showing the part in its gripper, without naming the part: the region
        that starts between the fingertips and is bounded by colour edges, the fingers (robot model) and whatever is
        confirmed static scene (its estimated depth explains the other frames of this hold). (bool mask or None, info)."""
        try:
            _fm, info = self._held_fixed(observation, arm, scene_depth, min_frames)
        except Exception as exc:  # noqa: BLE001
            info = {'reason': repr(exc)[:100]}
        sok = info.get('_static_ok')
        out = {'camera': f'cam_{arm}_wrist', 'method': 'grown from between the fingertips', 'static_test': sok is not None}
        if sok is not None:
            out['_static_ok'] = sok
        from scipy import ndimage as nd
        cam = f'cam_{arm}_wrist'
        v = observation['vision'][cam]
        img = _blur3(_arr(v['color']))
        K, T = _arr(v['intrinsic_matrix']).astype(float), _arr(v['extrinsic_matrix']).astype(float)
        H, W = img.shape[:2]
        gx = np.zeros((H, W), np.float32)
        gy = np.zeros((H, W), np.float32)
        gx[:, 1:-1] = np.abs(img[:, 2:] - img[:, :-2]).max(-1)
        gy[1:-1] = np.abs(img[2:] - img[:-2]).max(-1)
        edges = np.maximum(gx, gy) > float(os.environ.get('SPARSE_HELD_EDGE', '20'))
        fingers = np.zeros((H, W), bool)
        if self._rob is not None and len(self._rob[0]):
            C, Rd = self._rob
            n = len(C) // 2
            own = slice(0, n) if arm == 'left' else slice(n, None)
            fingers = np.isfinite(_sphere_discs(K, T, (H, W), C[own], Rd[own], 0.004))
        free = ~edges & ~fingers
        if sok is not None:
            free &= ~sok
        lab, n_ = nd.label(free)
        Te = _quat_matrix(_arr(observation['state'][f'{arm}_ee_pose']))
        gp = Te[:3, 3] + GRASP_OFFSET_M * Te[:3, 0]
        def px(X):
            Pc = np.linalg.inv(T) @ np.r_[X, 1.0]
            return np.array([K[0, 2] + K[0, 0] * Pc[0] / -Pc[2], K[1, 2] - K[1, 1] * Pc[1] / -Pc[2]])
        pg, p2 = px(gp), px(gp + 0.03 * Te[:3, 0])
        fd = (p2 - pg) / max(np.linalg.norm(p2 - pg), 1e-6)
        perp = np.array([-fd[1], fd[0]])
        votes = {}
        for k in range(-10, 46, 5):
            for lat in (-8, 0, 8):
                q = pg + k * fd + lat * perp
                ui, vi = int(q[0]), int(q[1])
                if 0 <= ui < W and 0 <= vi < H and lab[vi, ui] > 0:
                    votes[lab[vi, ui]] = votes.get(lab[vi, ui], 0) + 1
        if not votes:
            return None, dict(out, reason='nothing but fingers and scene between the fingertips')
        comp = lab == max(votes, key=votes.get)
        comp = nd.binary_fill_holes(nd.binary_dilation(comp, iterations=2) & ~fingers)
        if sok is not None:
            comp &= ~sok
        if comp.sum() < 150:
            return None, dict(out, reason='the region between the fingertips is too small: the gripper seems empty')
        if comp.mean() > 0.4:
            return None, dict(out, reason='the region between the fingertips runs into the background (same colour, no edge)')
        out['area_px'] = int(comp.sum())
        return comp, out

    def _held_fixed(self, observation, arm, scene_depth=None, min_frames=2):
        """Pixels of `arm`'s own wrist camera showing the part in its gripper, found without naming the part: the
        camera is fixed to the gripper, so the held part (and the fingers) keep their place and colour in the image
        while the arm moves and everything else changes. Uses the kept frames of this hold whose camera position
        differs from the present one; removes the fingers (robot model) and whatever has a measured scene depth.
        Returns (bool mask or None, info)."""
        cam = f'cam_{arm}_wrist'
        v = observation['vision'][cam]
        cur = _blur3(_arr(v['color']))
        K, T = _arr(v['intrinsic_matrix']).astype(float), _arr(v['extrinsic_matrix']).astype(float)
        since = self.held.since[arm]
        cands = [f for f in self.frames[cam] if f['step'] >= since + 3 and f.get('closed') and
                 (np.linalg.norm(f['T'][:3, 3] - T[:3, 3]) > 0.02 or
                  np.degrees(np.arccos(np.clip((np.trace(f['T'][:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))) > 6.0)]
        info = {'camera': cam, 'frames_compared': 0, 'hold_since_step': int(since)}
        if len(cands) < min_frames:
            return None, dict(info, reason='the arm has not moved enough since it closed on the part')
        cands.sort(key=lambda f: -np.linalg.norm(f['T'][:3, 3] - T[:3, 3]))
        pick = cands[:4] + cands[len(cands) // 3:len(cands) // 3 + 2] + cands[2 * len(cands) // 3:2 * len(cands) // 3 + 2] + cands[-2:]
        H, W = cur.shape[:2]
        seen, e_rigid, e_static = set(), [], []
        same_all = np.ones((H, W), bool)
        Pw = None
        if scene_depth is not None:      # where the estimated depth puts each pixel in the world (static-scene reading)
            dd = np.where(np.isfinite(scene_depth), scene_depth, np.nan).astype(float)
            vs, us = np.mgrid[0:H, 0:W]
            Pw = (np.stack([(us + .5 - K[0, 2]) / K[0, 0] * dd, -(vs + .5 - K[1, 2]) / K[1, 1] * dd, -dd, np.ones_like(dd)], -1).reshape(-1, 4) @ T.T)[:, :3]
        for f in pick:
            if f['step'] in seen:
                continue
            seen.add(f['step'])
            fb = _blur3(f['rgb'])
            e_rigid.append(np.abs(fb - cur).max(-1))
            same_all &= _same_colour(fb, cur, chroma=0.05, lo=0.55, hi=1.8)   # a glossy part changes its shading, not its colour
            if Pw is not None:
                with np.errstate(invalid='ignore', divide='ignore'):
                    u, v, zz = SceneMap._project(np.nan_to_num(Pw), f['K'], f['T'])
                ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
                ins = np.isfinite(Pw[:, 0]) & (zz > 0.03) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
                e = np.full(H * W, np.nan, np.float32)
                e[ins] = np.abs(fb[vi[ins], ui[ins]] - cur.reshape(-1, 3)[ins]).max(-1)
                e_static.append(e.reshape(H, W))
        info['frames_compared'] = len(seen)
        e_rigid = np.array(e_rigid)
        still = same_all if os.environ.get('SPARSE_HELD_MASK_RULE', 'colour') == 'colour' else e_rigid.max(0) < 16.0
        if e_static:      # a pixel whose depth explains the other frames at least as well as 'fixed to the camera' is scene
            with np.errstate(all='ignore'):
                es = np.nanmedian(np.array(e_static), 0)
            static_ok = np.isfinite(es) & (es <= np.median(e_rigid, 0) + 10.0)
            still &= ~static_ok
            info['_static_ok'] = static_ok
        if self._rob is not None and len(self._rob[0]):
            C, Rd = self._rob
            n = len(C) // 2
            own = slice(0, n) if arm == 'left' else slice(n, None)
            fingers = np.isfinite(_sphere_discs(K, T, still.shape, C[own], Rd[own], 0.003))
        else:
            fingers = np.zeros(still.shape, bool)
        still &= ~fingers
        try:
            from scipy import ndimage as nd
            lab, n_ = nd.label(nd.binary_opening(still, iterations=1))
            if n_ == 0:
                return None, dict(info, reason='nothing stays fixed in this camera: the gripper seems empty')
            gp = self.grasp_point(observation, arm)
            Pc = np.linalg.inv(T) @ np.r_[gp, 1.0]
            ug, vg = K[0, 2] + K[0, 0] * Pc[0] / -Pc[2], K[1, 2] - K[1, 1] * Pc[1] / -Pc[2]
            vv, uu = np.mgrid[0:still.shape[0], 0:still.shape[1]]
            near = np.hypot(uu - ug, vv - vg) < 60      # a held part starts between the fingertips
            keep = np.zeros(still.shape, bool)
            sizes = nd.sum(np.ones_like(lab), lab, index=np.arange(1, n_ + 1))
            for i in np.nonzero(sizes >= 150)[0] + 1:
                comp = lab == i
                if (comp & near).any():
                    keep |= comp
            keep = nd.binary_fill_holes(nd.binary_closing(keep, iterations=2))
        except Exception as exc:  # noqa: BLE001
            return None, dict(info, reason='mask failed: ' + repr(exc)[:120])
        if keep.sum() < 150:
            return None, dict(info, reason='nothing stays fixed at the fingers: the gripper seems empty')
        info['area_px'] = int(keep.sum())
        return keep, info

    def publish(self, observation, holding=None, estimates=None):
        """Depth of every camera for the present observation: what each wrist camera measures now, completed by what
        was measured earlier and is still there (SceneMap). Returns {camera: (depth float32 or None, info)}.
        holding: {'left': bool, 'right': bool}; estimates: optional {camera: (depth, info)} computed elsewhere."""
        vision = observation['vision']
        holding = holding or {}
        if self.scene is None:
            self.scene = SceneMap()
        cv = lambda c: (_arr(vision[c]['color'])[..., :3].astype(np.uint8), _arr(vision[c]['intrinsic_matrix']).astype(float),
                        _arr(vision[c]['extrinsic_matrix']).astype(float))
        head = cv('cam_head')
        try:
            mov = self.moving_head(observation)
        except Exception:  # noqa: BLE001
            mov = None
        moving = mov is not None and int(mov.sum()) >= 150
        est = {}
        held_masks = {}
        extra = {}
        if self.memory and self.extra > 0:      # views the camera passed since the last observation: measured as well
            for cam in WRIST:
                T_now = _arr(vision[cam]['extrinsic_matrix']).astype(float)
                cand = [f for f in self.frames[cam] if self._last_pub < f['step'] < self.step and f['step'] >= self.cut]
                chosen = []
                for _ in range(self.extra):
                    best = None
                    for f in cand:
                        if not self.scene.is_new_view(cam, f['T'], [T_now] + [c_['T'] for c_ in chosen]):
                            continue
                        dist = min([np.linalg.norm(f['T'][:3, 3] - q[:3, 3]) for q in [T_now] + [c_['T'] for c_ in chosen] + self.scene.refs[cam]])
                        if best is None or dist > best[0]:
                            best = (dist, f)
                    if best is None:
                        break
                    chosen.append(best[1])
                for f in sorted(chosen, key=lambda f_: f_['step']):
                    d, _info = self.depth_of(cam, f['rgb'], f['K'], f['T'])
                    d = clean_wrist(d, cam, f['K'], f['T'], f.get('rob'), f['gp'], f['closed'])
                    if d is not None:
                        self.scene.add(d, f['rgb'], f['K'], f['T'], f['step'], cam, robot=f.get('rob'))
                    else:
                        self.scene.refs[cam].append(f['T'].copy())
                extra[cam] = len(chosen)
        self._last_pub = self.step
        for cam in WRIST:
            d, info = estimates[cam] if estimates is not None else self.depth(cam, vision)
            d_raw = d
            arm_ = cam.split('_')[1]
            closed_ = bool(holding.get(arm_)) or (self._grip is not None and self._grip[WRIST.index(cam)] < 0.95)
            hm, hinfo = None, {}
            if closed_:      # what is fixed in this camera's image (held part) vs what behaves like the static scene
                try:
                    hm, hinfo = self.held_mask(observation, arm_, scene_depth=d_raw)
                except Exception as exc:  # noqa: BLE001
                    hm, hinfo = None, {'reason': repr(exc)[:120]}
            hinfo.pop('_static_ok', None)
            try:
                sok = self.static_check(cam, vision, d_raw)
            except Exception:  # noqa: BLE001
                sok = None
            d = clean_wrist(d, cam, _arr(vision[cam]['intrinsic_matrix']), _arr(vision[cam]['extrinsic_matrix']), self._rob,
                            self.grasp_point(observation, arm_), closed_, static_ok=sok)
            if holding.get(arm_):      # the held part itself: no depth there, and not part of the scene
                held_masks[cam] = (hm, hinfo)
                if hm is not None and d is not None:
                    d[hm] = np.inf
                if sok is not None and d is not None:      # while holding, keep only confirmed scene: a held part's
                    d[~sok] = np.inf                       # false depth cannot be told apart otherwise
            if moving and sok is not None and d is not None:      # something moves by itself: where this camera
                # looks through the moving area, a moving thing's depth is false; keep only confirmed static scene
                d[self._rays_through(mov, head[1], head[2], _arr(vision[cam]['intrinsic_matrix']).astype(float),
                                     _arr(vision[cam]['extrinsic_matrix']).astype(float), d.shape) & ~sok] = np.inf
                info = dict(info, moving_scene=True)
            est[cam] = (d, dict(info))
            if d is not None and self.memory:
                rgb, K, T = cv(cam)
                self.scene.add(d, rgb, K, T, self.step, cam, head=head, robot=self._rob)
        if not self.memory:
            return dict(est, cam_head=(None, {'camera': 'cam_head', 'reason': 'the head camera does not move'}))
        hands = {a: (self.grasp_point(observation, a), 0.10 if holding.get(a) else 0.05) for a in ('left', 'right')}
        out = {}
        r = self.scene.render(head[1], head[2], head[0].shape[:2], head[0], head=head, exclude=list(hands.values()), robot=self._rob)
        minfo = {}
        if moving:
            r[mov] = np.inf
            vs_, us_ = np.nonzero(mov)
            minfo = {'moving_fraction': round(float(mov.mean()), 4),
                     'moving_bbox': [int(us_.min()), int(vs_.min()), int(us_.max()) + 1, int(vs_.max()) + 1]}
        frac = float(np.isfinite(r).mean())
        out['cam_head'] = (r if frac > 0 else None, {'camera': 'cam_head', 'source': 'remembered wrist-camera measurements',
                                                     'remembered_fraction': round(frac, 3), 'map_points': int(len(self.scene.xyz)), **minfo})
        for cam in WRIST:
            d, info = est[cam]
            arm = cam.split('_')[1]
            other = 'right' if arm == 'left' else 'left'
            info['source'] = 'measured now by this camera'
            info['measured_fraction'] = round(float(np.isfinite(d).mean()), 3) if d is not None else 0.0
            info['remembered_fraction'] = 0.0
            info['views_added_on_the_way'] = extra.get(cam, 0)
            if self.memory_wrist and not holding.get(arm):      # (a held part fills this camera's view and was never measured)
                rgb, K, T = cv(cam)
                r = self.scene.render(K, T, rgb.shape[:2], rgb, head=head, exclude=[hands[other]], source=WRIST.index(cam), robot=self._rob)
                fill = np.isfinite(r) if d is None else (np.isfinite(r) & ~np.isfinite(d))
                if fill.any():
                    d = r if d is None else np.where(fill, r, d).astype(np.float32)
                    info['remembered_fraction'] = round(float(fill.mean()), 3)
            out[cam] = (d, info)
            if cam in held_masks:
                out[f'{cam}.held_mask'] = held_masks[cam]
        return out


# ----------------------------------------------------------------------------- held part
def _quat_matrix(pose):
    """7-vector (x, y, z, qw, qx, qy, qz) -> 4x4."""
    p = np.asarray(pose, float).reshape(-1)
    w, x, y, z = p[3:] / np.linalg.norm(p[3:])
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = p[:3]
    return T


HELD_CAMERAS = {'left': ('cam_head', 'cam_right_wrist'), 'right': ('cam_head', 'cam_left_wrist')}
HELD_BASELINE = {'cam_head': (0.03, 0.30), 'cam_left_wrist': (0.012, 0.20), 'cam_right_wrist': (0.012, 0.20)}


class HeldHistory:
    """Depth of a part held by an arm, from a camera that does NOT move with that gripper (head / other wrist).

    While the arm moves, the held part is fixed in the gripper frame; expressed in that frame the camera moves by the
    inverse gripper motion, which is known from the arm state. Frames are stored with this 'virtual' camera pose
    (gripper frame) since the arm's last gripper command change, and the usual two-frame stereo is applied to them.
    Only things rigidly attached to the gripper come out consistent; everything else disagrees between pairs."""
    def __init__(self, max_frames=120, min_move=0.005, min_turn_deg=1.0):
        self.frames = {a: {c: [] for c in HELD_CAMERAS[a]} for a in HELD_CAMERAS}
        self.max_frames, self.min_move, self.min_turn = max_frames, min_move, np.radians(min_turn_deg)
        self._grip = {a: None for a in HELD_CAMERAS}
        self.since = {a: 0 for a in HELD_CAMERAS}

    def virtual(self, observation, arm, cam):
        Tg = _quat_matrix(_arr(observation['state'][f'{arm}_ee_pose']))
        return np.linalg.inv(Tg) @ _arr(observation['vision'][cam]['extrinsic_matrix']).astype(float), Tg

    def add(self, observation, step):
        for arm in HELD_CAMERAS:
            g = float(_arr(observation['state'][f'{arm}_ee_joint_state']).reshape(-1)[0])
            if self._grip[arm] is not None and abs(g - self._grip[arm]) > 0.02:
                for c in self.frames[arm]:
                    self.frames[arm][c].clear()
                self.since[arm] = step
            self._grip[arm] = g
            for cam in HELD_CAMERAS[arm]:
                Tv, _ = self.virtual(observation, arm, cam)
                fr = self.frames[arm][cam]
                if fr:
                    last = fr[-1]['T']
                    move = np.linalg.norm(Tv[:3, 3] - last[:3, 3])
                    turn = np.arccos(np.clip((np.trace(Tv[:3, :3].T @ last[:3, :3]) - 1) / 2, -1, 1))
                    if move < self.min_move and turn < self.min_turn:
                        continue
                v = observation['vision'][cam]
                fr.append({'step': step, 'rgb': _arr(v['color'])[..., :3].astype(np.uint8).copy(),
                           'K': _arr(v['intrinsic_matrix']).astype(float).copy(), 'T': Tv})
                if len(fr) > self.max_frames:
                    del fr[len(fr) // 2]            # keep the oldest (largest baselines) and the newest

    def select(self, arm, cam, Tv_ref, max_pairs=6, nb=8, rot_max=40.0):
        lo, hi = HELD_BASELINE[cam]
        C0, R0 = Tv_ref[:3, 3], Tv_ref[:3, :3]
        ax, ay, az = R0[:, 0], -R0[:, 1], -R0[:, 2]
        best = {}
        for i, f in enumerate(self.frames[arm][cam]):
            b = f['T'][:3, 3] - C0
            n = np.linalg.norm(b)
            if not lo <= n <= hi:
                continue
            zi = -f['T'][:3, 2]
            lat = min(np.sqrt(max(0, 1 - (b @ az / n) ** 2)), np.sqrt(max(0, 1 - (b @ zi / n) ** 2)))
            rot = np.degrees(np.arccos(np.clip(zi @ az, -1, 1)))
            if lat < np.sin(np.radians(25)) or rot > rot_max:
                continue
            band = min(2, int(3 * np.log(n / lo) / np.log(hi / lo)))     # three baseline bands (log scale) per direction
            k = (int(((np.arctan2(b @ ay, b @ ax) % (2 * np.pi) + np.pi / nb) % (2 * np.pi)) / (2 * np.pi / nb)), band)
            sc = lat - 0.01 * rot + 0.1 * band
            if k not in best or sc > best[k][1]:
                best[k] = (i, sc)
        return [self.frames[arm][cam][v[0]] for v in sorted(best.values(), key=lambda v: -v[1])[:max_pairs]]

    def depth(self, arm, cam, observation, step, timeout_s=60.0, reach_m=0.25):
        """(depth float32 in `cam`, +inf = unknown, info). Valid only for things that move with `arm`'s gripper."""
        Tv, Tg = self.virtual(observation, arm, cam)
        v = observation['vision'][cam]
        rgb, K = _arr(v['color'])[..., :3].astype(np.uint8), _arr(v['intrinsic_matrix']).astype(float)
        srcs = self.select(arm, cam, Tv)
        info = {'arm': arm, 'camera': cam, 'frames_kept': len(self.frames[arm][cam]), 'pairs_requested': len(srcs),
                'since_step': self.since[arm], 'current_step': step}
        if len(srcs) < 2:
            return None, dict(info, reason='the gripper has not moved enough in front of this camera since it closed')
        buf = io.BytesIO()
        np.savez(buf, ref_rgb=rgb, ref_K=K, ref_T=Tv, src_rgb=np.stack([f['rgb'] for f in srcs]),
                 src_T=np.stack([f['T'] for f in srcs]), src_K=np.stack([f['K'] for f in srcs]),
                 sigma1=np.array(0.004), sigma2=np.array(0.006), loose_mm=np.array(5.0),
                 zoom=np.array(2.0 if cam == 'cam_head' else 1.0), focus=np.zeros(3))
        url = os.environ.get('SPARSE_STEREO_URL', 'http://127.0.0.1:18810').rstrip('/') + '/depth'
        try:
            req = urllib.request.Request(url, data=buf.getvalue(), headers={'Content-Type': 'application/octet-stream'})
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                z = np.load(io.BytesIO(r.read()), allow_pickle=False)
        except Exception as exc:
            return None, dict(info, reason='stereo service failed: ' + repr(exc)[:200])
        d = z['depth'].astype(np.float32)
        # keep only points near the gripper (in its own frame): the rest of the image is not rigid with it
        H, W = d.shape
        vs, us = np.mgrid[0:H, 0:W]
        dd = np.where(np.isfinite(d), d, 0.0).astype(float)
        P = np.stack([(us + .5 - K[0, 2]) / K[0, 0] * dd, -(vs + .5 - K[1, 2]) / K[1, 1] * dd, -dd, np.ones_like(dd)], -1).reshape(-1, 4) @ Tv.T
        far = (np.linalg.norm(P[:, :3], axis=1) > reach_m).reshape(H, W)
        d[far] = np.inf
        info.update(json.loads(str(z['info'])))
        info['known_fraction'] = float(np.isfinite(d).mean())
        return d, info


# ----------------------------------------------------------------------------- scene memory
def _blur3(rgb):
    a = np.asarray(rgb)[..., :3].astype(np.float32)
    q = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode='edge')
    return sum(q[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3)) / 9.0


def _same_colour(a, b, chroma=0.07, lo=0.45, hi=2.2):
    """Same surface colour, allowing for a shadow or a different viewing side: chromaticity close, brightness within
    a factor."""
    sa, sb = a.sum(-1) + 30.0, b.sum(-1) + 30.0
    ratio = sa / sb
    return (np.abs(a / sa[..., None] - b / sb[..., None]).max(-1) < chroma) & (ratio > lo) & (ratio < hi)


def _vkey(P, voxel):
    q = np.floor(P / voxel).astype(np.int64) + (1 << 19)
    return (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]


class SceneMap:
    """World points measured so far by the wrist cameras (2 mm voxels, each with the colour it had when measured).

    Depth exists only for a wrist camera that has just moved sideways; the head camera never moves and a wrist camera
    that stands still or moves straight ahead measures nothing. What was measured earlier is still there, though, as
    long as the thing has not moved: render() draws the remembered points into any camera. Safeguards against things
    that moved: (1) a point that a later measurement looks straight through is deleted; (2) the head camera is fixed,
    so each point remembers the head-image colour at its place when it was measured: if the head saw the point then
    and sees another colour there now, the point is not used; (3) a point is used in a camera only when that camera's
    present image has the point's colour at the place it projects to."""
    def __init__(self, voxel=0.002, max_points=1500000):
        self.voxel, self.max_points = voxel, max_points
        self.xyz = np.zeros((0, 3), np.float32)
        self.rgb = np.zeros((0, 3), np.float32)
        self.hrgb = np.zeros((0, 3), np.float32)     # head colour at the point's place when measured (nan: outside)
        self.step = np.zeros(0, np.int32)
        self.rng = np.zeros(0, np.float32)           # distance it was measured from (closer = more exact)
        self.src = np.zeros(0, np.int8)              # which wrist camera measured it (index in WRIST, -1 other)
        self.key = np.zeros(0, np.int64)
        self.refs = {c: [] for c in WRIST}           # camera poses whose view is already in the map

    @staticmethod
    def _project(P, K, T):
        Pc = (np.c_[P, np.ones(len(P))] @ np.linalg.inv(T).T)[:, :3]
        z = -Pc[:, 2]
        zz = np.where(z > 1e-6, z, 1.0)
        return K[0, 2] + K[0, 0] * Pc[:, 0] / zz, K[1, 2] - K[1, 1] * Pc[:, 1] / zz, z

    def _keep(self, keep):
        self.xyz, self.rgb, self.hrgb, self.step, self.key, self.src, self.rng = self.xyz[keep], self.rgb[keep], self.hrgb[keep], self.step[keep], self.key[keep], self.src[keep], self.rng[keep]

    @staticmethod
    def _sample(img, K, T, P):
        """Colour of image `img` (already blurred, float) where the points project; nan outside."""
        H, W = img.shape[:2]
        u, v, z = SceneMap._project(P, K, T)
        ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
        ins = (z > 0.03) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        out = np.full((len(P), 3), np.nan, np.float32)
        out[ins] = img[vi[ins], ui[ins]]
        return out

    def add(self, depth, rgb, K, T, step, cam=None, head=None, max_range=0.5, robot=None):
        """Add one estimated depth image of a wrist camera. head = (rgb, K, T) of the head camera at the same moment."""
        d = np.asarray(depth, np.float64)
        K, T = np.asarray(K, float), np.asarray(T, float)
        H, W = d.shape
        known = np.isfinite(d) & (d > 0.03)
        if len(self.xyz):      # carve: remembered points this view now sees through are gone
            u, v, z = self._project(self.xyz.astype(np.float64), K, T)
            ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
            ins = (z > 0.03) & (ui >= 1) & (ui < W - 1) & (vi >= 1) & (vi < H - 1)
            q = np.pad(np.where(known, d, -np.inf), 1, constant_values=-np.inf)
            near = np.min([q[i:i + H, j:j + W] for i in range(3) for j in range(3)], 0)   # nearest known surface around
            gone = np.zeros(len(z), bool)
            gone[ins] = z[ins] < near[vi[ins], ui[ins]] - 0.008
            gone &= self.step <= step               # a view from the past says nothing about what was measured later
            # the same surface measured twice (within 1 cm along the ray): the measurement from closer by is kept
            dpix = np.full(len(z), np.nan)
            dpix[ins] = np.where(known, d, np.nan)[vi[ins], ui[ins]]
            same = np.isfinite(dpix) & (np.abs(z - dpix) < 0.010)
            gone |= same & (self.rng > 1.5 * dpix)
            better = same & (self.rng < dpix / 1.5) & ~gone
            if better.any():
                bm = np.zeros((H, W), bool)
                bm[vi[better], ui[better]] = True
                q2 = np.pad(bm, 1)
                known = known & ~np.any([q2[i:i + H, j:j + W] for i in range(3) for j in range(3)], 0)
            if gone.any():
                self._keep(~gone)
        ok = known & (d < max_range)
        if not ok.any():
            return 0
        vs, us = np.nonzero(ok)
        dd = d[vs, us]
        Pc = np.stack([(us + .5 - K[0, 2]) / K[0, 0] * dd, -(vs + .5 - K[1, 2]) / K[1, 1] * dd, -dd, np.ones_like(dd)], -1)
        Pw = (Pc @ T.T)[:, :3]
        col = _blur3(rgb)[vs, us]
        key = _vkey(Pw, self.voxel)
        uq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        xyz = np.stack([np.bincount(inv, Pw[:, i], len(uq)) for i in range(3)], 1) / cnt[:, None]
        c = np.stack([np.bincount(inv, col[:, i], len(uq)) for i in range(3)], 1) / cnt[:, None]
        rg = (np.bincount(inv, dd, len(uq)) / cnt).astype(np.float32)
        if robot is not None and len(robot[0]):      # the robot itself is not part of the scene
            free = np.ones(len(uq), bool)
            for C_, r_ in zip(*robot):
                free &= np.linalg.norm(xyz - C_, axis=1) > r_ + 0.015
            uq, xyz, c, rg = uq[free], xyz[free], c[free], rg[free]
            if not len(uq):
                return 0
        hc = np.full((len(uq), 3), np.nan, np.float32)
        if head is not None:
            hc = self._sample(_blur3(head[0]), np.asarray(head[1], float), np.asarray(head[2], float), xyz)
        if len(self.key):                           # the newest measurement of a voxel wins
            newer = self.key[self.step > step]
            if len(newer):
                fresh = ~np.isin(uq, newer)
                uq, xyz, c, hc, rg = uq[fresh], xyz[fresh], c[fresh], hc[fresh], rg[fresh]
            self._keep(~np.isin(self.key, uq))
        self.xyz = np.concatenate([self.xyz, xyz.astype(np.float32)])
        self.rgb = np.concatenate([self.rgb, c.astype(np.float32)])
        self.hrgb = np.concatenate([self.hrgb, hc])
        self.step = np.concatenate([self.step, np.full(len(uq), step, np.int32)])
        self.key = np.concatenate([self.key, uq])
        self.rng = np.concatenate([self.rng, rg])
        self.src = np.concatenate([self.src, np.full(len(uq), WRIST.index(cam) if cam in WRIST else -1, np.int8)])
        if len(self.key) > self.max_points:
            self._keep(np.argsort(self.step)[len(self.key) - self.max_points:])
        if cam in self.refs:
            self.refs[cam].append(T.copy())
        return int(len(uq))

    def is_new_view(self, cam, T, others=(), move=0.06, turn_deg=15.0):
        for R_ in list(self.refs.get(cam, [])) + list(others):
            ang = np.degrees(np.arccos(np.clip((np.trace(R_[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
            if np.linalg.norm(R_[:3, 3] - T[:3, 3]) < move and ang < turn_deg:
                return False
        return True

    def forget(self, point, radius, min_z=None, reach=0.30, cell=0.006):
        """Drop remembered points near `point` and everything above `min_z` that is connected to them (a gripper
        closing there takes or shifts the whole part it closes on, however long it is; the table itself stays)."""
        if not len(self.xyz):
            return 0
        dist = np.linalg.norm(self.xyz - np.asarray(point, np.float32), axis=1)
        up = np.ones(len(dist), bool) if min_z is None else self.xyz[:, 2] > min_z
        gone = (dist < radius) & up
        cand = np.nonzero(up & (dist < reach))[0] if reach > 0 else np.zeros(0, int)
        if gone.any() and len(cand):
            q = np.floor(self.xyz[cand] / cell).astype(np.int64)
            q -= q.min(0)
            dims = q.max(0) + 3
            grid = np.zeros(dims, bool)
            seed = np.zeros(dims, bool)
            grid[q[:, 0] + 1, q[:, 1] + 1, q[:, 2] + 1] = True
            gs = gone[cand]
            seed[q[gs, 0] + 1, q[gs, 1] + 1, q[gs, 2] + 1] = True
            for _ in range(int(reach / cell) + 2):          # grow through occupied neighbouring cells
                g = seed.copy()
                for ax in range(3):
                    g |= np.roll(g, 1, ax) | np.roll(g, -1, ax)
                g &= grid
                if (g == seed).all():
                    break
                seed = g
            gone[cand] |= seed[q[:, 0] + 1, q[:, 1] + 1, q[:, 2] + 1]
        if gone.any():
            self._keep(~gone)
        return int(gone.sum())

    def render(self, K, T, shape, rgb=None, head=None, exclude=(), source=None, robot=None):
        """Depth image (float32, +inf = nothing remembered) of the remembered points seen from camera (K, T).
        rgb: that camera's present image; head = (rgb, K, T): the head camera's present image."""
        H, W = shape
        out = np.full((H, W), np.inf, np.float32)
        if not len(self.xyz):
            return out
        K, T = np.asarray(K, float), np.asarray(T, float)
        P, col, was = self.xyz.astype(np.float64), self.rgb, self.hrgb
        if source is not None:       # only what this camera itself measured
            m_ = self.src == source
            P, col, was = P[m_], col[m_], was[m_]
            if not len(P):
                return out
        if head is not None:       # seen by the head then, another colour there now: moved away or covered
            now = self._sample(_blur3(head[0]), np.asarray(head[1], float), np.asarray(head[2], float), P)
            seen_then = np.isfinite(was[:, 0]) & _same_colour(np.nan_to_num(was), col)
            changed = np.isfinite(now[:, 0]) & ~_same_colour(np.nan_to_num(now), np.nan_to_num(was), chroma=0.05, lo=0.4, hi=2.5)
            keep = ~(seen_then & changed)
            P, col = P[keep], col[keep]
            if not len(P):
                return out
        C = T[:3, 3]
        for S, rad in exclude:       # points whose line of sight passes through a hand (and what it holds) are hidden
            S = np.asarray(S, float)
            seg = P - C
            t = np.clip((seg @ (S - C)) / np.maximum((seg * seg).sum(1), 1e-12), 0.0, 1.0)
            close = C + t[:, None] * seg
            hid = (np.linalg.norm(close - S, axis=1) < rad) & (np.linalg.norm(P - close, axis=1) > 0.02)
            P, col = P[~hid], col[~hid]
        if not len(P):
            return out
        u, v, z = self._project(P, K, T)
        ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
        ins = (z > 0.03) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        if not ins.any():
            return out
        ui, vi, z, col = ui[ins], vi[ins], z[ins], col[ins]
        o = np.argsort(-z)                       # far first: the nearest point of a pixel is written last
        flat = vi[o] * W + ui[o]
        dep = np.full(H * W, np.inf)
        cc = np.zeros((H * W, 3), np.float32)
        dep[flat] = z[o]
        cc[flat] = col[o]
        dep, cc = dep.reshape(H, W), cc.reshape(H, W, 3)
        # a voxel covers several pixels of a close camera: spread each point over its footprint (nearest wins)
        r = int(np.clip(np.ceil(0.5 * self.voxel * K[0, 0] / max(float(np.median(z)), 0.05)), 0, 5))
        if r > 0:
            qd = np.pad(dep, r, constant_values=np.inf)
            qc = np.pad(cc, ((r, r), (r, r), (0, 0)))
            for i in range(2 * r + 1):
                for j in range(2 * r + 1):
                    cd = qd[i:i + H, j:j + W]
                    take = cd < dep - 0.004          # fill holes; a nearer surface covers what is behind it
                    dep = np.where(take, cd, dep)
                    cc = np.where(take[..., None], qc[i:i + H, j:j + W], cc)
        okc = np.isfinite(dep)
        if rgb is not None:
            okc &= _same_colour(_blur3(rgb), cc)
        if robot is not None and len(robot[0]):      # what lies behind (or inside) the robot is not what this camera sees
            Pc = (np.c_[robot[0], np.ones(len(robot[0]))] @ np.linalg.inv(T).T)[:, :3]
            for (x_, y_, z_), r_ in zip(Pc, robot[1] + 0.01):
                zc = -z_
                if zc < 0.03:
                    continue
                uc, vc, rp = K[0, 2] + K[0, 0] * x_ / zc, K[1, 2] - K[1, 1] * y_ / zc, K[0, 0] * r_ / zc
                u0, u1, v0, v1 = int(max(0, uc - rp)), int(min(W, uc + rp + 1)), int(max(0, vc - rp)), int(min(H, vc + rp + 1))
                if u0 >= u1 or v0 >= v1:
                    continue
                vv, uu = np.mgrid[v0:v1, u0:u1]
                rho2 = ((uu + 0.5 - uc) ** 2 + (vv + 0.5 - vc) ** 2) * (zc / K[0, 0]) ** 2
                front = zc - np.sqrt(np.maximum(r_ * r_ - rho2, 0.0))
                okc[v0:v1, u0:u1] &= ~((rho2 < r_ * r_) & (dep[v0:v1, u0:u1] > front - 0.005))
        dv = np.where(okc, dep, np.inf)             # speckles: keep a pixel only with 3+ neighbours at a similar depth
        qv = np.pad(dv, 1, constant_values=np.inf)
        nb = sum((np.abs(qv[i:i + H, j:j + W] - dv) < 0.006).astype(np.int8) for i in range(3) for j in range(3) if (i, j) != (1, 1))
        okc &= nb >= 3
        out[okc] = dep[okc]
        return out
